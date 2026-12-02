"""Map held-out airfoil residuals and evaluate a gated correction to the frozen encoder."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from airfoil import A, AMPLITUDE, K, PERIOD, PROBES, load, plt, split, write_csv
from airfoil_later_cycle import cycle_split


COMPONENTS = ("u", "v")
# x bounds and y half-width in chord units. Only the first window follows the body.
REGIONS = {
    "trailing_edge": (0.25, 0.80, 0.30),
    "near_wake": (0.80, 2.50, 0.60),
    "downstream_wake": (2.50, 6.00, 0.75),
}
RESIDUAL_RANK = 6
HIDDEN_WIDTH = 16
TAPER_WIDTHS = (.06, .12)
STEPS = 360
SEED = 42


class FrozenEncoder(nn.Module):
    def __init__(self, state, ids, node_count):
        super().__init__()
        rank = state["rank"]
        self.encoder = nn.Sequential(nn.Linear(len(state["observation_mean"]), 64),
                                     nn.Tanh(), nn.Linear(64, rank))
        self.encoder.load_state_dict(state["encoder"])
        for name in ("observation_mean", "observation_scale", "coefficient_scale"):
            self.register_buffer(name, state[name])
        self.register_buffer("modes", state["modes"].reshape(rank, node_count, 2)
                             [:, ids].reshape(rank, -1).contiguous())
        self.register_buffer("field_mean", state["field_mean"].reshape(node_count, 2)
                             [ids].flatten())
        self.requires_grad_(False).eval()

    def observations(self, sensors):
        return (sensors.flatten(1) - self.observation_mean) / self.observation_scale

    def forward(self, observations):
        coefficients = self.encoder(observations) * self.coefficient_scale
        return (coefficients @ self.modes + self.field_mean).reshape(len(observations), -1, 2)


def relative_y(region, xy, times):
    y = xy[None, :, 1]
    if region == "trailing_edge":
        return y - AMPLITUDE * np.sin(K * times[:, None])
    return np.broadcast_to(y, (len(times), len(xy)))


def region_masks(xy, times):
    x = xy[None, :, 0]
    for region, (left, right, height) in REGIONS.items():
        upper = x <= right if region == "downstream_wake" else x < right
        yield region, (x >= left) & upper & (abs(relative_y(region, xy, times)) <= height)


def square_sum(values):
    flat = values.reshape(-1, 2)
    return np.einsum("ij,ij->j", flat, flat, dtype=np.float64)


def ratio(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def region_rows(residual, truth, xy, times, method, extras=()):
    total = square_sum(residual)
    masks = [("full_field", None), *region_masks(xy, times), *extras]
    for region, mask in masks:
        selected, target = (residual, truth) if mask is None else (residual[mask], truth[mask])
        count = selected.size // 2
        sse = square_sum(selected)
        rmse = np.sqrt(sse / count) if count else np.full(2, np.nan)
        rel = 100 * np.sqrt(ratio(sse, square_sum(target)))
        share = 100 * ratio(sse, total)
        for j, component in enumerate(COMPONENTS):
            yield dict(method=method, region=region, component=component, samples=count,
                       rmse=rmse[j], relative_l2_pct=rel[j], sse=sse[j],
                       share_of_full_sse_pct=share[j])


def probe_rows(prediction, truth, xy, times, method):
    for name, target in PROBES.items():
        distances = np.linalg.norm(xy - target, axis=1)
        node = distances.argmin()
        if distances[node] > .05:
            raise ValueError(f"No held-out node close to {name}")
        for j, component in enumerate(COMPONENTS):
            actual = truth[:, node, j]
            predicted = prediction[:, node, j]
            for extremum, index in (("peak", np.argmax), ("trough", np.argmin)):
                a, p = index(actual), index(predicted)
                yield dict(method=method, probe=name, x=xy[node, 0], y=xy[node, 1],
                           component=component, extremum=extremum,
                           truth=actual[a], prediction=predicted[p],
                           amplitude_error=float(predicted[p]) - actual[a],
                           prediction_at_truth_time=predicted[a],
                           error_at_truth_time=float(predicted[a]) - actual[a],
                           truth_time=times[a], prediction_time=times[p],
                           time_error=times[p] - times[a])


def interpolate_phase(query, phase, values):
    order = np.argsort(phase)
    grid = np.r_[phase[order[-1]] - 1, phase[order], phase[order[0]] + 1]
    ordered_indices = np.r_[order[-1], order, order[0]]
    right = np.searchsorted(grid, query, side="right")
    blend = ((query - grid[right - 1]) / (grid[right] - grid[right - 1])).astype(values.dtype)
    blend = blend.reshape((-1,) + (1,) * (values.ndim - 1))
    return (values[ordered_indices[right - 1]] * (1 - blend)
            + values[ordered_indices[right]] * blend)


def phase_coherence(residual, previous, xy, times, previous_times, anchor):
    phase = (times - anchor) % PERIOD / PERIOD
    prev_phase = (previous_times - anchor) % PERIOD / PERIOD
    aligned = interpolate_phase(phase, prev_phase, previous)
    full_sse = square_sum(residual).sum()
    rows = []
    for region, mask in region_masks(xy, times):
        for quarter in range(5):
            use = mask if quarter == 4 else mask & ((phase * 4).astype(int) == quarter)[:, None]
            current, reference = residual[use], aligned[use]
            current_sse, ref_sse = square_sum(current), square_sum(reference)
            cross = np.einsum("ij,ij->j", current, reference, dtype=np.float64)
            cosine = ratio(cross, np.sqrt(current_sse * ref_sse))
            # Error energy explained by a positive rescaling of the earlier pattern.
            repeatable = ratio(np.maximum(cross, 0) ** 2, ref_sse)
            for j, component in enumerate(COMPONENTS):
                rows.append(dict(region=region, component=component,
                                 phase_quarter=quarter + 1 if quarter < 4 else "all",
                                 cosine=cosine[j], repeatable_sse=repeatable[j],
                                 repeatable_pct_of_full_uv_sse=100 * repeatable[j] / full_sse))
    return rows


def choose_region(coherence):
    scores = {}
    for region in REGIONS:
        rows = [row for row in coherence if row["region"] == region]
        # Require a recurring signed pattern for a component across the cycle and
        # a contribution of at least 1% of total u+v error energy.
        score = 0.0
        for row in rows:
            if row["phase_quarter"] != "all":
                continue
            positive = sum(other["cosine"] > .2 for other in rows
                           if other["component"] == row["component"]
                           and other["phase_quarter"] != "all")
            if row["cosine"] > .3 and positive >= 3:
                score += row["repeatable_pct_of_full_uv_sse"]
        scores[region] = score
    best = max(scores, key=scores.get)
    return (best if scores[best] >= 1 else None), scores


def write_map(path, xy, times, residual):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    for col, moving in enumerate((False, True)):
        x_range = (-1.5, 6) if not moving else (0.10, 1.05)
        y_range = (-1.5, 1.5) if not moving else (-.55, .55)
        ix = (xy[:, 0] >= x_range[0]) & (xy[:, 0] <= x_range[1])
        xx = xy[ix, 0]
        x_edges = np.linspace(*x_range, 175)
        y_edges = np.linspace(*y_range, 110)
        count = np.zeros((174, 109))
        sse = np.zeros((2, 174, 109))
        for k, time in enumerate(times):
            yy = xy[ix, 1] - (AMPLITUDE * np.sin(K * time) if moving else 0)
            bins = (x_edges, y_edges)
            count += np.histogram2d(xx, yy, bins=bins)[0]
            for j in range(2):
                sse[j] += np.histogram2d(xx, yy, bins=bins,
                                         weights=residual[k, ix, j] ** 2)[0]
        for j, component in enumerate(COMPONENTS):
            ax = axes[j, col]
            rmse = np.sqrt(ratio(sse[j], count))
            mesh = ax.pcolormesh(x_edges, y_edges, rmse.T, cmap="magma",
                                 vmin=0, vmax=np.nanpercentile(rmse, 99))
            ax.set(xlabel="x/c", ylabel="(y - plunge)/c" if moving else "y/c",
                   title=f"{component} RMSE, " + ("body frame" if moving else "lab frame"))
            if moving:
                ax.axvline(A, color="white", linestyle=":", linewidth=.8)
            fig.colorbar(mesh, ax=ax, extend="max")
    fig.suptitle("Cycle-three frozen encoder residuals")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def observations(base, data, frames, sensors):
    inputs = torch.from_numpy(data["fields"][np.ix_(frames, sensors)]).to(base.modes.device)
    return base.observations(inputs)


@torch.inference_mode()
def predict(base, obs):
    return torch.cat([base(batch).cpu() for batch in obs.split(8)]).numpy()


def analyze(data, groups, sensors, ids, base, out):
    dev = groups["validation"]
    train = groups["train"]
    previous = train[data["times"][train] >= data["times"][0] + PERIOD]
    xy = data["xy"][ids]
    times = data["times"][dev]
    truth = data["fields"][np.ix_(dev, ids)]
    prediction = predict(base, observations(base, data, dev, sensors))
    residual = truth - prediction
    rows = list(region_rows(residual, truth, xy, times, "base"))
    write_csv(out / "cycle3_regions.csv", rows)
    write_csv(out / "cycle3_probes.csv", list(probe_rows(prediction, truth, xy, times, "base")))
    previous_residual = (data["fields"][np.ix_(previous, ids)]
                         - predict(base, observations(base, data, previous, sensors)))
    coherence = phase_coherence(residual, previous_residual, xy, times, data["times"][previous],
                               data["times"][0])
    write_csv(out / "cycle3_coherence.csv", coherence)
    region, scores = choose_region(coherence)
    (out / "region_selection.json").write_text(json.dumps(
        dict(region=region, scores_pct_of_full_uv_sse=scores, windows=REGIONS), indent=2))
    print(f"Cycle three choice: {region}; repeatable error shares: {scores}", flush=True)
    write_map(out / "cycle3_error_map.png", xy, times, residual)
    return region


def gate_margin(region, xy, times):
    left, right, height = REGIONS[region]
    x = xy[None, :, 0]
    return np.minimum(np.minimum(x - left, right - x),
                      height - abs(relative_y(region, xy, times)))


def gate_weights(region, width, xy, times):
    def smooth(margin):
        z = np.clip((margin / width + 1) * .5, 0, 1)
        return z * z * z * (10 + z * (-15 + 6 * z))

    left, right, height = REGIONS[region]
    x = xy[None, :, 0]
    y = relative_y(region, xy, times)
    return (smooth(x - left) * smooth(right - x)
            * smooth(height - y) * smooth(height + y)).astype(np.float32)


def gate_support(region, xy):
    left, right, height = REGIONS[region]
    width = max(TAPER_WIDTHS)
    vertical = height + width + (AMPLITUDE if region == "trailing_edge" else 0)
    return np.flatnonzero((xy[:, 0] > left - width) & (xy[:, 0] < right + width)
                          & (abs(xy[:, 1]) < vertical))


class GatedResidual(nn.Module):
    def __init__(self, base, region, width, support, xy, modes, scale):
        super().__init__()
        self.base = base
        self.region = region
        self.width = width
        self.xy = xy[support]
        self.register_buffer("support", torch.as_tensor(support))
        self.register_buffer("modes", modes)
        self.register_buffer("scale", scale)
        self.head = nn.Sequential(nn.Linear(len(base.observation_mean), HIDDEN_WIDTH),
                                  nn.Tanh(), nn.Linear(HIDDEN_WIDTH, len(modes)))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def weights(self, times):
        return torch.from_numpy(gate_weights(self.region, self.width, self.xy, times))

    def apply_correction(self, prediction, correction, times):
        local = correction.reshape(len(prediction), -1, 2)
        prediction[:, self.support] += self.weights(times)[..., None] * local
        return prediction

    def forward(self, obs, times):
        prediction = self.base(obs)
        correction = (self.head(obs) * self.scale) @ self.modes
        return self.apply_correction(prediction, correction, times)


@torch.inference_mode()
def predict_corrected(model, obs, times):
    return torch.cat([model(obs[i:i + 8], times[i:i + 8])
                      for i in range(0, len(obs), 8)]).numpy()


def residual_basis(residual):
    flat = residual.flatten(1)
    values, vectors = torch.linalg.eigh(flat @ flat.T)
    if values[-RESIDUAL_RANK] <= 0:
        raise ValueError("Insufficient residual POD rank")
    modes = (vectors[:, -RESIDUAL_RANK:].T @ flat) / values[-RESIDUAL_RANK:].sqrt()[:, None]
    scale = (values[-RESIDUAL_RANK:].sum() / (len(flat) * RESIDUAL_RANK)).sqrt()
    return modes.contiguous(), scale


def field_quadratic(model, residual, times):
    # For each frame, ||W Phi c - r||² = c' G c - 2 b' c + ||r||².
    gram, cross = [], []
    for i in range(0, len(times), 8):
        weights = model.weights(times[i:i + 8]).repeat_interleave(2, dim=1)
        weighted_modes = weights[:, None, :] * model.modes[None, :, :]
        gram.append(weighted_modes @ weighted_modes.transpose(1, 2))
        cross.append((weighted_modes @ residual[i:i + 8].flatten(1)[..., None]).squeeze(-1))
    return torch.cat(gram), torch.cat(cross)


def sse_delta(coefficients, gram, cross):
    result = (gram @ coefficients[..., None]).squeeze(-1)
    return ((result - 2 * cross) * coefficients).sum(1).mean()


def support_residual(base, obs, data, frames, ids, support):
    result = []
    with torch.inference_mode():
        for i in range(0, len(frames), 8):
            truth = torch.from_numpy(data["fields"][np.ix_(frames[i:i + 8], ids[support])])
            result.append(truth - base(obs[i:i + 8])[:, support])
    return torch.cat(result)


def fit_specialist(data, groups, sensors, ids, base, region, fingerprints, out):
    start = perf_counter()
    xy = data["xy"][ids]
    support = gate_support(region, xy)
    train, dev = groups["train"], groups["validation"]
    train_time, dev_time = data["times"][train], data["times"][dev]
    train_obs, dev_obs = (observations(base, data, idx, sensors) for idx in (train, dev))
    train_res = support_residual(base, train_obs, data, train, ids, support)
    dev_res = support_residual(base, dev_obs, data, dev, ids, support)
    modes, scale = residual_basis(train_res)
    rows, winner = [], None
    for width in TAPER_WIDTHS:
        candidate_start = perf_counter()
        torch.manual_seed(SEED)
        model = GatedResidual(base, region, width, support, xy, modes, scale)
        with torch.inference_mode():
            max_init_delta = 0.0
            for i in range(0, len(dev), 8):
                obs = dev_obs[i:i + 8]
                reference = base(obs)
                initial = model(obs, dev_time[i:i + 8])
                if not torch.equal(reference, initial):
                    raise ValueError("Zero-initialized model changed the frozen base prediction")
                max_init_delta = max(max_init_delta, float((initial - reference).abs().max()))
        train_gram, train_cross = field_quadratic(model, train_res, train_time)
        dev_gram, dev_cross = field_quadratic(model, dev_res, dev_time)
        optimizer = torch.optim.AdamW(model.head.parameters(), lr=.003, weight_decay=.0001)
        best_delta, best_step, best_head = 0.0, 0, None
        for step in range(1, STEPS + 1):
            optimizer.zero_grad()
            coeff = model.head(train_obs) * scale
            loss = sse_delta(coeff, train_gram, train_cross) / (2 * len(support))
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                delta = float(sse_delta(model.head(dev_obs) * scale, dev_gram, dev_cross))
            if not np.isfinite(delta):
                raise ValueError("Nonfinite cycle-three loss")
            if delta < best_delta:
                best_delta, best_step = delta, step
                best_head = {k: v.detach().clone() for k, v in model.head.state_dict().items()}
        rows.append(dict(taper_width=width, best_step=best_step,
                         cycle3_uv_sse_delta=best_delta * len(dev),
                         zero_init_max_abs_delta=max_init_delta,
                         candidate_seconds=perf_counter() - candidate_start))
        if best_head is not None and (winner is None or best_delta < winner[0]):
            winner = best_delta, width, best_step, best_head
    write_csv(out / "cycle3_gate_search.csv", rows)
    cost = dict(training_wall_seconds=perf_counter() - start,
                hardware="CPU", threads=torch.get_num_threads(), candidates=len(TAPER_WIDTHS),
                optimizer_steps_per_candidate=STEPS, train_frames=len(train),
                parameters=sum(p.numel() for p in model.head.parameters()),
                residual_rank=RESIDUAL_RANK, support_nodes=len(support))
    (out / "training_cost.json").write_text(json.dumps(cost, indent=2))
    if winner is None:
        print("Neither correction reduced cycle-three squared error.", flush=True)
        return
    delta, width, step, head = winner
    selection = dict(region=region, width=width, step=step,
                     cycle3_uv_sse_delta=delta * len(dev), **fingerprints)
    pending = out / "frozen_specialist.tmp"
    torch.save(dict(selection=selection, support=torch.as_tensor(support),
                    modes=modes, scale=scale, head=head), pending)
    pending.replace(out / "frozen_specialist.pt")
    (out / "specialist_selection.json").write_text(json.dumps(selection, indent=2))
    print(f"Froze specialist: {selection}", flush=True)


def load_specialist(base, xy, checkpoint):
    selected = checkpoint["selection"]
    model = GatedResidual(base, selected["region"], selected["width"],
                          checkpoint["support"].numpy(), xy,
                          checkpoint["modes"], checkpoint["scale"])
    model.head.load_state_dict(checkpoint["head"])
    return model.requires_grad_(False).eval()


def evaluate(data, groups, sensors, ids, base, checkpoint, out):
    xy = data["xy"][ids]
    model = load_specialist(base, xy, checkpoint)
    rows, probes, edge_changes = [], [], []
    for label, name in (("cycle3", "validation"), ("cycle4", "test")):
        frames = groups[name]
        times = data["times"][frames]
        obs = observations(base, data, frames, sensors)
        margin = gate_margin(model.region, xy, times)
        width = model.width
        bands = [("gate_core", margin >= width),
                 ("gate_inner_taper", (margin >= 0) & (margin < width)),
                 ("gate_outer_taper", (margin < 0) & (margin > -width)),
                 ("gate_just_outside", (margin <= -width) & (margin > -2 * width))]
        del margin
        base_pred = predict(base, obs)
        corrected = predict_corrected(model, obs, times)
        with torch.inference_mode():
            for i in range(0, len(frames), 8):
                outside = gate_weights(model.region, width, xy, times[i:i + 8]) == 0
                if not np.array_equal(base_pred[i:i + 8][outside], corrected[i:i + 8][outside]):
                    raise ValueError("Predictions changed outside the gate")
        truth = data["fields"][np.ix_(frames, ids)]
        base_residual, corrected_residual = truth - base_pred, truth - corrected
        for band, mask in bands[1:]:
            change = np.abs(corrected_residual[mask]) - np.abs(base_residual[mask])
            for j, component in enumerate(COMPONENTS):
                delta = change[:, j]
                worse = delta[delta > 1e-6]
                edge_changes.append(dict(cycle=label, region=band, component=component,
                                         samples=len(delta),
                                         worsened_pct=100 * len(worse) / len(delta) if len(delta)
                                         else np.nan,
                                         max_absolute_error_increase=worse.max() if len(worse)
                                         else 0.0))
        for method, pred, residual in (("base", base_pred, base_residual),
                                       ("corrected", corrected, corrected_residual)):
            rows.extend(dict(cycle=label, **row) for row in
                        region_rows(residual, truth, xy, times, method, bands))
            probes.extend(dict(cycle=label, **row) for row in
                          probe_rows(pred, truth, xy, times, method))
        del base_pred, corrected, truth, bands, base_residual, corrected_residual, pred, residual
    write_csv(out / "comparison_regions.csv", rows)
    write_csv(out / "comparison_probes.csv", probes)
    write_csv(out / "gate_edge_changes.csv", edge_changes)

    # Paired, alternating order after two warm-up passes. Include gating,
    # decoding and tensor concatenation. Exclude loading and metric calculation.
    timings = {"base": [], "corrected": []}
    with torch.inference_mode():
        for i in range(9):
            order = ("base", "corrected") if i % 2 == 0 else ("corrected", "base")
            for method in order:
                start = perf_counter()
                if method == "base":
                    predict(base, obs)
                else:
                    predict_corrected(model, obs, times)
                if i >= 2:
                    timings[method].append((perf_counter() - start) * 1000 / len(frames))
    base_ms, corrected_ms = (float(np.median(timings[k])) for k in ("base", "corrected"))
    (out / "inference_cost.json").write_text(json.dumps(
        dict(base_ms_per_frame=base_ms, corrected_ms_per_frame=corrected_ms,
             added_ms_per_frame=corrected_ms - base_ms,
             added_percent=100 * (corrected_ms / base_ms - 1),
             per_run_ms_per_frame=timings, cpu=torch.get_num_threads(),
             batch_size=8, frames=len(frames), nodes=len(ids),
             checkpoint_bytes=(out / "frozen_specialist.pt").stat().st_size,
             zero_outside_gate_verified=True), indent=2))


def build_phase_templates(model, data, train, sensors, ids):
    anchor = data["times"][0]
    time = data["times"][train]
    phase = (time - anchor) % PERIOD / PERIOD
    cycle1 = time < anchor + PERIOD
    obs = observations(model.base, data, train, sensors)
    residual = support_residual(model.base, obs, data, train, ids, model.support.numpy())
    gram, cross = field_quadratic(model, residual, time)
    coefficients = torch.linalg.solve(gram.double(), cross.double()[..., None])
    coefficients = coefficients.squeeze(-1).float().numpy()
    # The mean of two piecewise-linear curves has knots at the union of their knots.
    knots = np.unique(phase)
    templates = dict(phase=knots, anchor=anchor)
    for name, values in (("nodewise_residual", residual.numpy()),
                         ("rank_matched_coefficients", coefficients)):
        first = interpolate_phase(knots, phase[cycle1], values[cycle1])
        second = interpolate_phase(knots, phase[~cycle1], values[~cycle1])
        templates[name] = (first + second) * .5
    return templates


@torch.inference_mode()
def predict_phase_template(model, obs, times, templates, rank_matched):
    phase = (times - templates["anchor"]) % PERIOD / PERIOD
    values = templates["rank_matched_coefficients" if rank_matched else "nodewise_residual"]
    batches = []
    for i in range(0, len(obs), 8):
        local = torch.from_numpy(interpolate_phase(phase[i:i + 8], templates["phase"], values))
        if rank_matched:
            local = local @ model.modes
        base = model.base(obs[i:i + 8])
        batches.append(model.apply_correction(base, local, times[i:i + 8]))
    return torch.cat(batches).numpy()


def compare_templates(data, groups, sensors, ids, base, checkpoint, out):
    xy = data["xy"][ids]
    model = load_specialist(base, xy, checkpoint)
    out.mkdir(parents=True, exist_ok=True)
    templates = build_phase_templates(model, data, groups["train"], sensors, ids)
    pending = out / "frozen_templates.tmp"
    with pending.open("wb") as stream:
        np.savez(stream, **templates, training_frames=groups["train"],
                 support=model.support.numpy(), region=model.region, width=model.width)
    pending.replace(out / "frozen_templates.npz")
    rows, probes = [], []
    for cycle, split_name in (("cycle3", "validation"), ("cycle4", "test")):
        frames = groups[split_name]
        times = data["times"][frames]
        truth = data["fields"][np.ix_(frames, ids)]
        obs = observations(base, data, frames, sensors)
        reference = predict(base, obs)
        for method in ("base", "learned", "phase_nodewise", "phase_rank_matched"):
            if method == "base":
                pred = reference
            elif method == "learned":
                pred = predict_corrected(model, obs, times)
            else:
                pred = predict_phase_template(model, obs, times, templates,
                                              rank_matched=method == "phase_rank_matched")
            if method != "base":
                for i in range(0, len(frames), 8):
                    outside = gate_weights(model.region, model.width, xy, times[i:i + 8]) == 0
                    if not np.array_equal(reference[i:i + 8][outside], pred[i:i + 8][outside]):
                        raise ValueError(f"{method} changed the base outside the gate")
            rows.extend(dict(cycle=cycle, **row) for row in
                        region_rows(truth - pred, truth, xy, times, method))
            probes.extend(dict(cycle=cycle, **row) for row in
                          probe_rows(pred, truth, xy, times, method))
            del pred
        del truth, reference
    write_csv(out / "comparison_regions.csv", rows)
    write_csv(out / "comparison_probes.csv", probes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--sensors", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--stage", choices=("analyze", "fit", "evaluate", "compare-template"),
                        default="analyze")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    data = load(args.data)
    if not args.sensors.is_file():
        raise FileNotFoundError(args.sensors)
    sensors = split(data, args.sensors)
    ids = np.flatnonzero(~np.isin(np.arange(len(data["xy"])), sensors))
    groups, _ = cycle_split(data["times"])
    protocol = json.loads(args.protocol.read_text())
    state = torch.load(args.base, map_location="cpu", weights_only=True)
    if (not np.array_equal(state["sensors"].numpy(), sensors)
            or not np.array_equal(protocol["sensors"], sensors)
            or state["selected_epoch"] != protocol["selected_epoch"]
            or any(not np.array_equal(ids, protocol["groups"][name]["indices"])
                   for name, ids in groups.items())):
        raise ValueError("Dataset, checkpoint and encoder protocol disagree")
    base = FrozenEncoder(state, ids, len(data["xy"]))
    args.out.mkdir(parents=True, exist_ok=True)
    fingerprints = {}
    for name, path in (("base_sha256", args.base), ("data_sha256", args.data)):
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                sha.update(block)
        fingerprints[name] = sha.hexdigest()
    region_path = args.out / "region_selection.json"
    checkpoint_path = args.out / "frozen_specialist.pt"
    if args.stage == "analyze":
        if checkpoint_path.exists():
            raise FileExistsError("Use a fresh output directory for a new development run")
        analyze(data, groups, sensors, ids, base, args.out)
        selection = json.loads(region_path.read_text())
        selection.update(fingerprints)
        region_path.write_text(json.dumps(selection, indent=2))
    elif args.stage == "fit":
        if checkpoint_path.exists():
            raise FileExistsError("The choice is already frozen in this run")
        selection = json.loads(region_path.read_text())
        if any(selection[k] != v for k, v in fingerprints.items()):
            raise ValueError("Cycle-three analysis used different inputs")
        if selection["region"] is not None:
            fit_specialist(data, groups, sensors, ids, base, selection["region"],
                           fingerprints, args.out)
    else:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if any(checkpoint["selection"][k] != v for k, v in fingerprints.items()):
            raise ValueError("The specialist was fitted with different inputs")
        if args.stage == "evaluate":
            evaluate(data, groups, sensors, ids, base, checkpoint, args.out)
        else:
            compare_templates(data, groups, sensors, ids, base, checkpoint,
                              args.out / "phase_template")


if __name__ == "__main__":
    main()
