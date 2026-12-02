"""Prepare and evaluate the 300_1pt0 Slurm experiments."""

import argparse
import csv
import json
import re
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from matplotlib.patches import Ellipse

from train import Net, plt, mtri, route_segment, split, train, velocity_run_signature


DT = 0.0002
K = 4.0
AMPLITUDE = 0.25
PERIOD = 2 * np.pi / K
A, B = 0.5, 0.0625
PROBES = {"Trailing edge": (0.57, 0.0), "Near wake": (1.5, 0.0),
          "Downstream": (4.0, 0.0)}
MODELS = ("plain", "segmented")


def prepare(archive, output, reynolds):
    if not np.isfinite(reynolds) or reynolds <= 0:
        raise ValueError("Reynolds number must be positive and finite")
    with zipfile.ZipFile(archive) as z:
        pattern = re.compile(r"300_1pt0/Spatial_files/AllinOne(\d+)\.dat")
        members = sorted((int(pattern.fullmatch(name)[1]), name)
                         for name in z.namelist() if pattern.fullmatch(name))
        steps = np.array([i for i, _ in members])
        if not np.array_equal(steps, np.arange(181056, 212545, 123)):
            raise ValueError("Expected the complete 257-frame 300_1pt0 export")
        for j, (_, name) in enumerate(members):
            with z.open(name) as stream:
                header = stream.readline().decode("ascii")
                nx, ny = (int(re.search(rf"\b{axis}\s*=\s*(\d+)", header)[1])
                          for axis in ("I", "J"))
                data = np.loadtxt(stream, dtype=np.float32, usecols=(0, 1, 2, 3))
            if data.shape != (nx * ny, 4):
                raise ValueError(f"Unexpected grid size in {name}")
            if j == 0:
                original_xy = data[:, :2].copy()
                x, y = original_xy.T
                # Exclude the union of all body positions, with a small buffer.
                solid = ((x / (A + .02)) ** 2
                         + (np.maximum(abs(y) - AMPLITUDE, 0) / (B + .02)) ** 2 <= 1)
                keep = (x >= -1.5) & (x <= 6) & (abs(y) <= 1.5) & ~solid
                xy = original_xy[keep]
                fields = np.empty((len(steps), len(xy), 2), dtype=np.float32)
            elif not np.array_equal(original_xy, data[:, :2]):
                raise ValueError(f"Grid changed in {name}")
            fields[j] = data[keep, 2:4]
            if not np.isfinite(fields[j]).all():
                raise ValueError(f"Nonfinite velocity in {name}")
            if j % 32 == 0:
                print(f"Read {j + 1}/{len(steps)} snapshots", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, xy=xy, fields=fields, times=steps * DT, steps=steps,
                 re=np.array(reynolds))
    temp.replace(output)
    print(f"Prepared {fields.shape} in {output}", flush=True)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    expected = (len(data["times"]), len(data["xy"]), 2)
    if data["fields"].shape != expected:
        raise ValueError("Expected two velocity components in the prepared data")
    return data


def configs(path, smoke):
    common = json.loads(path.read_text(encoding="utf-8-sig"))
    budget = common.pop("total_steps")
    segments = common["segments"]
    if smoke:
        budget = segments
        common.update(batch=16, collocation=16, checkpoint_every=1)
    if segments < 2 or budget < segments or budget % segments:
        raise ValueError("Optimizer budget must divide evenly across segments")
    return {kind: dict(common, steps=budget if kind == "plain" else budget // segments)
            for kind in MODELS}


def model_frames(data, sensors, run, kind, ids, device, conf=None):
    checkpoint = run / kind / "checkpoint.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state["signature"] != velocity_run_signature(data, sensors):
        raise ValueError(f"Dataset or sensor mismatch in {checkpoint}")
    config = state["config"]
    if conf is not None and conf != config:
        raise ValueError(f"Configuration mismatch in {checkpoint}")
    nseg = config["segments"] if kind == "segmented" else 1
    if state["segment"] != nseg or len(state["completed"]) != nseg:
        raise ValueError(f"Incomplete checkpoint: {checkpoint}")
    model = Net(config["width"]).to(device).eval()
    times = data["times"]
    edges = np.linspace(times[0], times[-1], nseg + 1)
    xy = data["xy"][ids]
    coords = torch.empty((len(xy), 3), device=device, dtype=torch.float32)
    coords[:, :2] = torch.as_tensor(xy, device=device)
    previous = None
    for t in times:
        segment = route_segment(edges, t)
        if segment != previous:
            model.load_state_dict(state["completed"][segment])
            previous = segment
        coords[:, 2] = float(t)
        with torch.inference_mode():
            values = torch.cat([model(chunk)[:, :2] for chunk in coords.split(8192)])
        yield values.cpu().numpy()


def interpolation(data, sensors, ids):
    xy = data["xy"]
    points, target = xy[sensors], xy[ids]
    tri = mtri.Triangulation(*points.T)
    tid = tri.get_trifinder()(*target.T)
    inside = tid >= 0
    vertices = np.empty((len(ids), 3), dtype=int)
    weights = np.zeros((len(ids), 3), dtype=np.float64)
    vertices[inside] = tri.triangles[tid[inside]]
    p = points[vertices[inside]].astype(np.float64)
    a, b = p[:, 0] - p[:, 2], p[:, 1] - p[:, 2]
    c = target[inside] - p[:, 2]
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    weights[inside, 0] = (c[:, 0] * b[:, 1] - c[:, 1] * b[:, 0]) / det
    weights[inside, 1] = (a[:, 0] * c[:, 1] - a[:, 1] * c[:, 0]) / det
    weights[inside, 2] = 1 - weights[inside, :2].sum(axis=1)
    missing = np.flatnonzero(~inside)
    for start in range(0, len(missing), 4096):
        rows = missing[start:start + 4096]
        nearest = ((target[rows, None] - points) ** 2).sum(axis=2).argmin(axis=1)
        vertices[rows] = nearest[:, None]
        weights[rows, 0] = 1
    frames = (np.einsum("ij,ijk->ik", weights, frame[sensors[vertices]])
              for frame in data["fields"])
    return frames, inside


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def benchmark(data, sensors, run, device, conf, baseline_only):
    held = np.ones(len(data["xy"]), dtype=bool)
    held[sensors] = False
    ids = np.flatnonzero(held)
    baseline, inside = interpolation(data, sensors, ids)
    methods = {"interpolation": baseline}
    if not baseline_only:
        methods.update({kind: model_frames(data, sensors, run, kind, ids, device,
                                          conf[kind]) for kind in MODELS})
    rows = []
    groups = {"all": np.ones(len(ids), dtype=bool), "inside hull": inside,
              "outside hull": ~inside}
    for name, frames in methods.items():
        sse = np.zeros((len(groups), 2))
        ref = np.zeros_like(sse)
        for i, pred in enumerate(frames):
            if not np.isfinite(pred).all():
                raise ValueError(f"Nonfinite prediction: {name}, frame {i}")
            truth = data["fields"][i, ids].astype(np.float64)
            error_sq = (pred - truth) ** 2
            truth_sq = truth ** 2
            for j, mask in enumerate(groups.values()):
                sse[j] += error_sq[mask].sum(axis=0)
                ref[j] += truth_sq[mask].sum(axis=0)
        for j, (group, mask) in enumerate(groups.items()):
            n = int(mask.sum())
            if not n:
                continue
            for k, component in enumerate(("u", "v")):
                rows.append(dict(method=name, region=group, component=component,
                                 snapshots=len(data["times"]), points=n,
                                 sensors=len(sensors), reynolds=float(data["re"]),
                                 optimizer_steps=0 if name == "interpolation" else
                                 conf[name]["steps"] * (conf[name]["segments"]
                                                        if name == "segmented" else 1),
                                 rmse=np.sqrt(sse[j, k] / (n * len(data["times"]))),
                                 relative_l2_pct=100 * np.sqrt(sse[j, k] / ref[j, k])
                                 if ref[j, k] > 0 else np.nan))
    write_csv(run / ("baseline.csv" if baseline_only else "benchmark.csv"), rows)


def peak_lag(truth, pred, dt):
    """Positive lag means prediction trails truth. Search at most 1/4 cycle."""
    scores = []
    limit = min(int(PERIOD / (4 * dt)), len(truth) // 3)
    for lag in range(-limit, limit + 1):
        x = truth[max(0, -lag):len(truth) - max(0, lag)]
        y = pred[max(0, lag):len(pred) - max(0, -lag)]
        x, y = x - x.mean(), y - y.mean()
        scale = np.linalg.norm(x) * np.linalg.norm(y)
        if scale > 1e-12:
            scores.append((float(x @ y / scale), lag))
    if not scores:
        return np.nan, np.nan, False
    corr, lag = max(scores, key=lambda pair: (pair[0], -abs(pair[1])))
    return lag * dt, corr, abs(lag) == limit


def probes(data, sensors, run, device, baseline_only):
    xy, t = data["xy"], data["times"]
    points = xy[sensors]
    chosen = []
    for target in PROBES.values():
        distance = np.sum((xy - target) ** 2, axis=1)
        distance[sensors] = np.inf
        chosen.append(int(distance.argmin()))
    ids = np.array(chosen)
    if len(set(ids)) != len(PROBES) or np.max(np.linalg.norm(
            xy[ids] - list(PROBES.values()), axis=1)) > .05:
        raise ValueError("Probe targets must map to distinct nearby held-out grid nodes")
    baseline, inside = interpolation(data, sensors, ids)
    truth = data["fields"][:, ids, 1]
    series = {"CFD truth": truth, "Interpolation": np.array(list(baseline))[:, :, 1]}
    if not baseline_only:
        for kind in MODELS:
            frames = model_frames(data, sensors, run, kind, ids, device)
            series[kind.title()] = np.array(list(frames))[:, :, 1]
    prefix = "baseline_" if baseline_only else ""
    dist = np.linalg.norm(xy[ids, None, :] - points, axis=2)
    dt = float(np.median(np.diff(t)))
    cycles = np.arange(int(np.floor((t[-1] - t[0]) / PERIOD)))
    rows, values = [], []
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained")
    styles = ["k-", "C2:", "C0--", "C1-."]
    for j, (name, ax) in enumerate(zip(PROBES, axes)):
        x, y = xy[ids[j]]
        ax.set_title(f"{name} ({x:.3f}, {y:.3f}) | nearest sensor {dist[j].min():.3f} c",
                     loc="left")
        ax.set_ylabel("Vertical velocity v")
        for (method, v), style in zip(series.items(), styles):
            ax.plot(t, v[:, j], style, label=method, linewidth=1.5)
            values.extend(dict(probe=name, method=method, time=time, v=value)
                          for time, value in zip(t, v[:, j]))
            if method == "CFD truth":
                continue
            if not np.isfinite(v[:, j]).all():
                raise ValueError(f"Nonfinite probe predictions for {method}")
            windows = [("full", np.ones(len(t), dtype=bool))]
            windows += [(str(i + 1), (t >= t[0] + i * PERIOD)
                         & (t < t[0] + (i + 1) * PERIOD)) for i in cycles]
            for window, mask in windows:
                tt, obs, pred = t[mask], truth[mask, j], v[mask, j]
                obs_i, pred_i = np.argmax(abs(obs)), np.argmax(abs(pred))
                lag, corr, limit = peak_lag(obs, pred, dt)
                rows.append(dict(probe=name, x=x, y=y, method=method, window=window,
                                 inside_sensor_hull=bool(inside[j]),
                                 nearest_sensor_distance=dist[j].min(),
                                 mean_distance_3_nearest=np.sort(dist[j])[:3].mean(),
                                 truth_min=obs.min(), truth_max=obs.max(),
                                 pred_min=pred.min(), pred_max=pred.max(),
                                 truth_signed_abs_peak=obs[obs_i],
                                 pred_signed_abs_peak=pred[pred_i],
                                 prediction_at_truth_peak=pred[obs_i],
                                 peak_speed_ratio=abs(pred[pred_i] / obs[obs_i])
                                 if obs[obs_i] != 0 else np.nan,
                                 truth_abs_peak_time=tt[obs_i], pred_abs_peak_time=tt[pred_i],
                                 abs_peak_time_delta=tt[pred_i] - tt[obs_i],
                                 correlation_lag=lag, correlation_at_lag=corr,
                                 lag_at_search_limit=limit,
                                 rmse=np.sqrt(np.mean((pred - obs) ** 2))))
        ax.grid(alpha=.2)
    axes[0].legend(ncol=len(series), fontsize=9)
    axes[-1].set_xlabel("Simulation time")
    fig.savefig(run / f"{prefix}probe_v.png", dpi=180)
    plt.close(fig)
    write_csv(run / f"{prefix}probe_metrics.csv", rows)
    write_csv(run / f"{prefix}probe_series.csv", values)

    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    ax.scatter(*points.T, s=16, color="0.35", label="Velocity sensors")
    for center in (-AMPLITUDE, AMPLITUDE):
        ax.add_patch(Ellipse((0, center), 2 * A, 2 * B, facecolor="0.9",
                             edgecolor="0.35", linestyle="--"))
    ax.plot([0, 0], [-AMPLITUDE, AMPLITUDE], "k--", lw=.8, label="Plunge path")
    offsets = [(8, 30), (8, -25), (8, 20)]
    for i, (name, offset) in enumerate(zip(PROBES, offsets)):
        px, py = xy[ids[i]]
        nearest = points[dist[i].argmin()]
        ax.plot([px, nearest[0]], [py, nearest[1]], color=f"C{i}", alpha=.5)
        ax.scatter(px, py, marker="X", s=95, color=f"C{i}", zorder=5)
        ax.annotate(name, (px, py), xytext=offset, textcoords="offset points",
                    arrowprops=dict(arrowstyle="-", color=f"C{i}"))
    ax.set(xlabel="x/c", ylabel="y/c", xlim=(-1.6, 6.1), ylim=(-1.6, 1.6),
           aspect="equal", title="Fixed probes and velocity sensors")
    ax.legend(loc="upper right", framealpha=.95)
    fig.savefig(run / f"{prefix}sensor_map.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--re", type=float, required=True)
    for name in ("benchmark", "probes"):
        p = sub.add_parser(name)
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--run", type=Path, required=True)
        p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        p.add_argument("--baseline-only", action="store_true")
        if name == "benchmark":
            p.add_argument("--config", type=Path, default=Path(__file__).parent /
                           "configs/airfoil_matched.json")
            p.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.archive, args.output, args.re)
        return
    args.run.mkdir(parents=True, exist_ok=True)
    data = load(args.data)
    sensor_file = args.run / "sensors.npz"
    if args.command == "probes" and not args.baseline_only and not sensor_file.exists():
        raise FileNotFoundError("Run the benchmark first to freeze the sensor split")
    sensors = split(data, sensor_file)
    if args.command == "probes":
        probes(data, sensors, args.run, args.device, args.baseline_only)
        return
    conf = configs(args.config, args.smoke)
    if not args.baseline_only:
        trainer_args = SimpleNamespace(run_dir=args.run, device=args.device,
                                       resume=True, stop_after_segment=0)
        for kind in MODELS:
            train(trainer_args, data, sensors, conf[kind], kind, training_only=True)
    benchmark(data, sensors, args.run, args.device, conf, args.baseline_only)


if __name__ == "__main__":
    main()
