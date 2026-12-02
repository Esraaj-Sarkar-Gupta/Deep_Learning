"""Reconstruct an unseen airfoil cycle from same-frame velocity sensors."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from airfoil import PERIOD, interpolation, load, split, write_csv


RANK = 16
EPOCHS = 600
SEED = 42


def cycle_split(times):
    # Anchor the period-length windows at the first available observation.
    edges = times[0] + np.arange(5) * PERIOD
    cycles = [np.flatnonzero((times >= a) & (times < b))
              for a, b in zip(edges[:-1], edges[1:])]
    if any(len(cycle) < 2 for cycle in cycles):
        raise ValueError("The export must cover four plunge cycles")
    groups = {"train": np.concatenate(cycles[:2]), "validation": cycles[2],
              "test": cycles[3]}
    return groups, edges


def fit(train_fields, validation_fields, sensors):
    torch.manual_seed(SEED)
    shape = train_fields.shape[1:]
    train_obs = train_fields[:, sensors].reshape(len(train_fields), -1)
    val_obs = validation_fields[:, sensors].reshape(len(validation_fields), -1)
    obs_mean = train_obs.mean(dim=0)
    obs_scale = train_obs.std(dim=0, unbiased=False).clamp_min(.01)

    train_flat = train_fields.flatten(start_dim=1)
    mean = train_flat.mean(dim=0)
    centered = train_flat - mean
    eigenvalues, eigenvectors = torch.linalg.eigh(centered @ centered.T)
    values = eigenvalues[-RANK:].flip(0)
    if values[-1] <= 0:
        raise ValueError("Training snapshots lack the requested POD rank")
    vectors = eigenvectors[:, -RANK:].flip(1)
    modes = (vectors.T @ centered) / values.sqrt()[:, None]
    train_coef = centered @ modes.T
    del centered
    val_centered = validation_fields.flatten(start_dim=1) - mean
    held = torch.ones(shape[0], dtype=torch.bool, device=train_fields.device)
    held[sensors] = False
    held_columns = held.repeat_interleave(shape[1])
    held_modes = modes[:, held_columns]
    held_val = val_centered[:, held_columns]
    # Expand squared field error to score every epoch without decoding fields.
    val_gram = held_modes @ held_modes.T
    val_cross = held_val @ held_modes.T
    val_observations = (val_obs - obs_mean) / obs_scale
    train_observations = (train_obs - obs_mean) / obs_scale
    coef_scale = train_coef.square().mean().sqrt()
    model = nn.Sequential(nn.Linear(len(obs_mean), 64), nn.Tanh(),
                          nn.Linear(64, RANK)).to(train_fields.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
    best = None
    for epoch in range(1, EPOCHS + 1):
        opt.zero_grad()
        loss = (model(train_observations) - train_coef / coef_scale).square().mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            val_coeff = model(val_observations) * coef_scale
            val_loss = float(((val_coeff @ val_gram - 2 * val_cross) * val_coeff)
                             .sum(dim=1).mean())
        if not np.isfinite(val_loss):
            raise ValueError("Nonfinite validation loss")
        if best is None or val_loss < best[0]:
            best = (val_loss, epoch, {k: v.detach().clone()
                                     for k, v in model.state_dict().items()})

    model.load_state_dict(best[2])
    model.eval().requires_grad_(False)
    with torch.inference_mode():
        val_pred = (model(val_observations) * coef_scale) @ held_modes
        val_diff = (val_pred - held_val).reshape(len(val_pred), -1, shape[1])
        val_rmse = val_diff.square().mean(dim=(0, 1)).sqrt().tolist()
    state = dict(encoder={k: v.cpu() for k, v in model.state_dict().items()},
                 modes=modes.cpu(), field_mean=mean.cpu(), observation_mean=obs_mean.cpu(),
                 observation_scale=obs_scale.cpu(), coefficient_scale=coef_scale.cpu(),
                 selected_epoch=best[1], validation_rmse=val_rmse)
    return model, state


def score(data, test, sensors, model, state, device, out):
    ids = np.flatnonzero(~np.isin(np.arange(len(data["xy"])), sensors))
    # Neither path receives nonsensor test velocities until scoring.
    sensor_frames = data["fields"][np.ix_(test, sensors)]
    baseline, inside = interpolation(
        {"xy": data["xy"][np.concatenate((sensors, ids))], "fields": sensor_frames},
        np.arange(len(sensors)), np.arange(len(sensors), len(sensors) + len(ids)))
    obs = torch.as_tensor(sensor_frames.reshape(len(test), -1), device=device)
    with torch.inference_mode():
        coef = model((obs - state["observation_mean"].to(device))
                     / state["observation_scale"].to(device))
        coeff = coef * state["coefficient_scale"].to(device)
        all_modes = state["modes"].reshape(RANK, len(data["xy"]), 2)
        modes = all_modes[:, ids].reshape(RANK, -1).to(device)
        mean = state["field_mean"].reshape(-1, 2)[ids].flatten().to(device)
        prediction = (coeff @ modes + mean).reshape(len(test), len(ids), 2).cpu().numpy()
    totals = {method: np.zeros(2) for method in ("sensor_encoder", "interpolation")}
    energy = np.zeros(2)
    rows = []
    for k, base in enumerate(baseline):
        true = data["fields"][test[k], ids].astype(np.float64)
        norm = (true ** 2).sum(axis=0)
        energy += norm
        for method, pred in (("sensor_encoder", prediction[k]), ("interpolation", base)):
            if not np.isfinite(pred).all():
                raise ValueError(f"Nonfinite {method} prediction")
            sse = ((pred - true) ** 2).sum(axis=0)
            totals[method] += sse
            for j, name in enumerate(("u", "v")):
                rows.append(dict(time=data["times"][test[k]], method=method,
                                 component=name, sse=sse[j], truth_energy=norm[j],
                                 rmse=np.sqrt(sse[j] / len(ids)),
                                 relative_l2_pct=100 * np.sqrt(sse[j] / norm[j])))
    write_csv(out / "test_frames.csv", rows)
    write_csv(out / "test_summary.csv", [
        dict(method=method, component=name, frames=len(test), nodes=len(ids),
             rmse=np.sqrt(totals[method][j] / (len(test) * len(ids))),
             relative_l2_pct=100 * np.sqrt(totals[method][j] / energy[j]))
        for method in totals for j, name in enumerate(("u", "v"))
    ])
    return float(inside.mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--sensors", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if not args.sensors.is_file():
        raise FileNotFoundError("Supply the existing benchmark sensor split")
    args.out.mkdir(parents=True, exist_ok=True)
    data = load(args.data)
    sensors = split(data, args.sensors)
    if len(sensors) != 64 or len(np.unique(sensors)) != 64:
        raise ValueError("Expected 64 distinct sensors from the benchmark")
    groups, edges = cycle_split(data["times"])
    for name, indices in groups.items():
        print(name, len(indices), data["times"][indices[[0, -1]]], flush=True)
    train_fields, validation_fields = [
        torch.as_tensor(data["fields"][groups[name]], device=args.device)
        for name in ("train", "validation")
    ]
    model, state = fit(train_fields, validation_fields, sensors)
    del train_fields, validation_fields
    # Save the selected frozen checkpoint before loading test observations.
    torch.save(dict(state, sensors=torch.as_tensor(sensors), seed=SEED, rank=RANK),
               args.out / "frozen_encoder.pt")
    print(f"Froze checkpoint from epoch {state['selected_epoch']}", flush=True)
    coverage = score(data, groups["test"], sensors, model, state, args.device, args.out)
    metadata = dict(period=PERIOD, window_edges=edges.tolist(), groups={
        name: dict(frames=len(ix), indices=ix.tolist(),
                   first_time=float(data["times"][ix[0]]),
                   last_time=float(data["times"][ix[-1]]))
        for name, ix in groups.items()}, unused_frames=len(data["times"]) -
        sum(map(len, groups.values())), sensors=sensors.tolist(), rank=RANK, seed=SEED,
        epochs=EPOCHS, selected_epoch=state["selected_epoch"],
        validation_rmse=state["validation_rmse"], test_inside_hull_fraction=coverage)
    (args.out / "protocol.json").write_text(json.dumps(metadata, indent=2))
    print((args.out / "test_summary.csv").read_text(), flush=True)


if __name__ == "__main__":
    main()
