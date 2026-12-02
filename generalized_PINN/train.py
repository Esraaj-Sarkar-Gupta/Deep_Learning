#!/usr/bin/env python3
"""Train velocity-only PINNs on the fixed cylinder and plunging-airfoil data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
try:
    import torch
    from torch import nn

    torch.set_num_threads(int(os.environ.get("PINN_THREADS", "4")))
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None
    nn = None

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # Training and metrics do not require plotting.
    plt = None


ROOT = Path(__file__).resolve().parents[1]
FILE_RE = re.compile(r"AllinOne(\d+)\.dat$")
META_SIZE = 14
FEATURE_SIZE = 11


@dataclass
class FlowCase:
    name: str
    xy: np.ndarray
    times: np.ndarray
    uv: np.ndarray
    reynolds: float
    axes: tuple[float, float]
    center_x: float
    center_y: float
    amplitude: float
    omega: float
    phase: float
    sensors: np.ndarray | None = None
    sensor_pairs: np.ndarray | None = None

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (
            float(self.xy[:, 0].min()),
            float(self.xy[:, 0].max()),
            float(self.xy[:, 1].min()),
            float(self.xy[:, 1].max()),
        )

    @property
    def metadata(self) -> np.ndarray:
        xmin, xmax, ymin, ymax = self.bounds
        return np.asarray(
            [
                self.reynolds,
                self.axes[0],
                self.axes[1],
                self.center_x,
                self.center_y,
                self.amplitude,
                self.omega,
                self.phase,
                xmin,
                xmax,
                ymin,
                ymax,
                float(self.times[0]),
                float(self.times[-1]),
            ],
            dtype=np.float32,
        )

    @property
    def signature(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.name.encode())
        digest.update(np.asarray(self.xy.shape, dtype=np.int64).tobytes())
        digest.update(np.ascontiguousarray(self.xy).tobytes())
        digest.update(np.ascontiguousarray(self.times).tobytes())
        digest.update(np.ascontiguousarray(self.uv[:: max(1, len(self.times) // 8), :: max(1, len(self.xy) // 1024)]).tobytes())
        digest.update(self.metadata.tobytes())
        return digest.hexdigest()


def read_cylinder(path: Path, radius: float, center: tuple[float, float]) -> FlowCase:
    if not path.is_file():
        raise FileNotFoundError(f"Cylinder data file not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        required = {"xy", "times", "fields", "re"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"{path} is missing arrays: {sorted(missing)}")
        xy = np.asarray(archive["xy"], dtype=np.float32)
        times = np.asarray(archive["times"], dtype=np.float64)
        fields = archive["fields"]
        if fields.ndim != 3 or fields.shape[:2] != (len(times), len(xy)) or fields.shape[2] < 2:
            raise ValueError(f"Unexpected cylinder fields shape: {fields.shape}")
        # Only u and v are exposed to training. Any pressure values in this file are ignored.
        uv = np.asarray(fields[:, :, :2], dtype=np.float32)
        reynolds = float(np.asarray(archive["re"]).item())
    if not np.isfinite(reynolds) or reynolds <= 0 or radius <= 0:
        raise ValueError("Cylinder Reynolds number and radius must be positive and finite")
    validate_flow_arrays(xy, times, uv, path)
    return FlowCase("cylinder", xy, times, uv, reynolds, (radius, radius), center[0], center[1], 0., 0., 0.)


def fit_sinusoidal_motion(times: np.ndarray, center_y: np.ndarray, omega: float) -> tuple[float, float, float]:
    if len(times) < 3 or omega == 0.0:
        return float(np.mean(center_y)), 0.0, 0.0
    design = np.column_stack((np.ones_like(times), np.sin(omega * times), np.cos(omega * times)))
    intercept, sine, cosine = np.linalg.lstsq(design, center_y, rcond=None)[0]
    amplitude = float(math.hypot(sine, cosine))
    phase = float(math.atan2(cosine, sine))
    return float(intercept), amplitude, phase


def locate_airfoil_files(path: Path) -> tuple[Path, bool]:
    if path.is_dir() and (path / "Spatial_files_with_body").is_dir():
        return path / "Spatial_files_with_body", True
    if path.is_dir() and path.name == "Spatial_files_with_body":
        return path, True
    if path.is_dir() and path.name == "Spatial_files":
        return path, False
    if path.is_dir():
        with_body = path / "Spatial_files_with_body"
        without_body = path / "Spatial_files"
        if with_body.is_dir():
            return with_body, True
        if without_body.is_dir():
            return without_body, False
    raise FileNotFoundError(
        f"Could not find Spatial_files or Spatial_files_with_body under {path}. "
        "The ZIP archive must first be extracted."
    )


def read_airfoil(
    path: Path,
    reynolds: float,
    dt: float,
    omega: float,
    amplitude: float,
    phase: float,
    center_x: float,
    axes: tuple[float, float],
    crop: tuple[float, float, float, float] | None,
) -> FlowCase:
    data_dir, has_body_columns = locate_airfoil_files(path)
    files = sorted(data_dir.glob("AllinOne*.dat"), key=lambda p: int(FILE_RE.fullmatch(p.name).group(1)))
    if not files:
        raise FileNotFoundError(f"No AllinOne*.dat snapshots in {data_dir}")
    times = np.asarray([int(FILE_RE.fullmatch(p.name).group(1)) * dt for p in files], dtype=np.float64)
    if np.any(np.diff(times) <= 0):
        raise ValueError("Airfoil snapshot times must be strictly increasing")

    xy: np.ndarray | None = None
    uv = None
    body_centers = []
    crop_mask = None
    for index, file_path in enumerate(files):
        cols = (0, 1, 2, 3, 4, 5) if has_body_columns else (0, 1, 2, 3)
        values = np.loadtxt(file_path, skiprows=1, usecols=cols, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != len(cols):
            raise ValueError(f"Unexpected columns in {file_path}: {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite coordinates or velocities in {file_path}")
        coords = values[:, :2]
        if xy is None:
            if crop is None:
                crop_mask = np.ones(len(coords), dtype=bool)
            else:
                crop_mask = (
                    (coords[:, 0] >= crop[0]) & (coords[:, 0] <= crop[1])
                    & (coords[:, 1] >= crop[2]) & (coords[:, 1] <= crop[3])
                )
            if not crop_mask.any():
                raise ValueError(f"Crop {crop} selects no airfoil grid nodes")
            xy = np.ascontiguousarray(coords[crop_mask], dtype=np.float32)
            uv = np.empty((len(files), len(xy), 2), dtype=np.float32)
        elif not np.array_equal(coords[crop_mask], xy):
            raise ValueError(f"Grid coordinates changed in {file_path}")
        uv[index] = values[crop_mask, 2:4]
        if has_body_columns:
            body_centers.append(np.median(values[crop_mask, 4:6], axis=0))
        if index == 0 or index == len(files) - 1 or (index + 1) % 25 == 0:
            print(f"Loaded airfoil snapshot {index + 1}/{len(files)}: {file_path.name}", flush=True)

    assert xy is not None and uv is not None
    if reynolds <= 0 or axes[0] <= 0 or axes[1] <= 0:
        raise ValueError("Airfoil Reynolds number and ellipse axes must be positive")
    validate_flow_arrays(xy, times, uv, data_dir)
    if has_body_columns:
        centers = np.asarray(body_centers, dtype=np.float64)
        center_x = float(np.median(centers[:, 0]))
        center_y, fitted_amplitude, fitted_phase = fit_sinusoidal_motion(times, centers[:, 1], omega)
        # The converted files are authoritative for the center and amplitude; an explicit
        # amplitude/phase remains the fallback for raw Spatial_files without body columns.
        amplitude = fitted_amplitude
        phase = fitted_phase
    else:
        center_y = 0.0
    return FlowCase("airfoil", xy, times, uv, reynolds, axes, center_x, center_y, amplitude, omega, phase)


def validate_flow_arrays(xy: np.ndarray, times: np.ndarray, uv: np.ndarray, source: Path) -> None:
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 16:
        raise ValueError(f"Invalid coordinates in {source}: {xy.shape}")
    if uv.shape != (len(times), len(xy), 2):
        raise ValueError(f"Invalid u,v shape in {source}: {uv.shape}")
    if not np.isfinite(xy).all() or not np.isfinite(times).all() or not np.isfinite(uv).all():
        raise ValueError(f"Non-finite coordinate, time or velocity values in {source}")
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError(f"Times must be strictly increasing in {source}")


def body_level(xy: np.ndarray, times: np.ndarray | float, case: FlowCase) -> np.ndarray:
    """Return the ellipse level ((x-cx)/a)^2+((y-cy)/b)^2."""
    x = xy[..., 0]
    y = xy[..., 1]
    t = np.asarray(times)
    cy = case.center_y + case.amplitude * np.sin(case.omega * t + case.phase)
    dx = x - case.center_x
    dy = y - cy
    return (dx / case.axes[0]) ** 2 + (dy / case.axes[1]) ** 2


def farthest_sensors(xy: np.ndarray, count: int) -> np.ndarray:
    count = min(count, len(xy))
    if count < 2:
        return np.arange(count, dtype=np.int64)
    span = np.maximum(np.ptp(xy, axis=0), 1e-8)
    scaled = (xy - xy.min(0)) / span
    ids = [int(np.argmin(np.sum((scaled - 0.5) ** 2, axis=1)))]
    distance = np.sum((scaled - scaled[ids[0]]) ** 2, axis=1)
    for _ in range(count - 1):
        ids.append(int(distance.argmax()))
        distance = np.minimum(distance, np.sum((scaled - scaled[ids[-1]]) ** 2, axis=1))
    return np.asarray(ids, dtype=np.int64)


def assign_sensors(case: FlowCase, run_dir: Path, count: int) -> None:
    sensor_dir = run_dir / "sensors"
    sensor_dir.mkdir(parents=True, exist_ok=True)
    path = sensor_dir / f"{case.name}.npz"
    coord_signature = hashlib.sha256(np.ascontiguousarray(case.xy).tobytes()).hexdigest()
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["signature"].item()) != coord_signature:
                raise ValueError(f"Saved sensor layout does not match {case.name} coordinates")
            sensors = np.asarray(archive["sensors"], dtype=np.int64)
        if len(sensors) != min(count, len(case.xy)):
            raise ValueError(f"Saved sensor count for {case.name} differs from config; use a new run directory")
    else:
        sensors = farthest_sensors(case.xy, count)
        np.savez(path, sensors=sensors, signature=np.asarray(coord_signature))
    valid = body_level(case.xy[sensors][None, :, :], case.times[:, None], case) >= 1.0 - 1e-5
    ti, si = np.nonzero(valid)
    if not len(ti):
        raise ValueError(f"No fluid-side sensor observations for {case.name}")
    case.sensors = sensors
    case.sensor_pairs = np.column_stack((ti, si)).astype(np.int64)


def meta_tensor(case: FlowCase, count: int, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(case.metadata, dtype=torch.float32, device=device).expand(count, -1)


def feature_map(query: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
    x, y, t = query[:, 0:1], query[:, 1:2], query[:, 2:3]
    re, a, b = meta[:, 0:1], meta[:, 1:2], meta[:, 2:3]
    cx0, cy0, amp, omega, phase = [meta[:, i:i + 1] for i in (3, 4, 5, 6, 7)]
    xmin, xmax, ymin, ymax, tmin, tmax = [meta[:, i:i + 1] for i in range(8, 14)]
    xmid, ymid, tmid = (xmin + xmax) / 2, (ymin + ymax) / 2, (tmin + tmax) / 2
    xscale = torch.clamp((xmax - xmin) / 2, min=1e-6)
    yscale = torch.clamp((ymax - ymin) / 2, min=1e-6)
    tscale = torch.clamp((tmax - tmin) / 2, min=1e-6)
    cy = cy0 + amp * torch.sin(omega * t + phase)
    body_vy = amp * omega * torch.cos(omega * t + phase)
    dx, dy = x - cx0, y - cy
    domain_scale = torch.clamp(torch.sqrt(xscale * yscale), min=1e-6)
    implicit = torch.sqrt((dx / a) ** 2 + (dy / b) ** 2 + 1e-12)
    signed_distance = (implicit - 1) * torch.minimum(a, b)
    return torch.cat(
        (
            (x - xmid) / xscale,
            (y - ymid) / yscale,
            (t - tmid) / tscale,
            torch.log10(torch.clamp(re, min=1.0)) / 3,
            a / domain_scale,
            b / domain_scale,
            (cx0 - xmid) / xscale,
            (cy - ymid) / yscale,
            torch.zeros_like(body_vy),
            body_vy,
            signed_distance / domain_scale,
        ),
        dim=1,
    )


class VelocityNet(nn.Module if torch is not None else object):
    """A shared (x,y,t,Re,geometry,motion) -> (u,v) PINN backbone."""

    def __init__(self, width: int, attention: bool = False):
        if torch is None:
            raise RuntimeError("PyTorch is required for training; install a PyTorch build for your machine.")
        super().__init__()
        self.attention = attention
        self.embed = nn.Linear(FEATURE_SIZE, width)
        if attention:
            self.q = nn.Linear(width, width)
            self.k = nn.Linear(width, width)
            self.v = nn.Linear(width, width)
        self.body = nn.Sequential(
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, 2),
        )

    def forward(self, query: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        if not self.attention:
            hidden = torch.tanh(self.embed(feature_map(query, meta)))
        else:
            tmin, tmax = meta[:, 12:13], meta[:, 13:14]
            delta = 0.1 * (tmax - tmin)
            offsets = query.new_tensor([-1.0, 0.0, 1.0])
            token_queries = query[:, None, :].expand(-1, 3, -1).clone()
            token_queries[:, :, 2] = torch.clamp(
                query[:, 2:3] + offsets[None, :] * delta,
                min=tmin,
                max=tmax,
            )
            token_meta = meta[:, None, :].expand(-1, 3, -1).reshape(-1, META_SIZE)
            tokens = feature_map(token_queries.reshape(-1, 3), token_meta).reshape(-1, 3, FEATURE_SIZE)
            hidden = torch.tanh(self.embed(tokens))
            q = self.q(hidden[:, 1:2])
            k = self.k(hidden)
            v = self.v(hidden)
            weights = torch.softmax((q * k).sum(-1, keepdim=True).transpose(1, 2) / math.sqrt(hidden.shape[-1]), dim=-1)
            hidden = (weights @ v).squeeze(1)
        return self.body(hidden)


def gradients(value: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(
        value,
        query,
        grad_outputs=torch.ones_like(value),
        create_graph=True,
        retain_graph=True,
    )[0]


def velocity_residuals(model: VelocityNet, query: torch.Tensor, meta: torch.Tensor, reynolds: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Continuity and pressure-eliminated 2-D vorticity-transport residuals."""
    query = query.detach().requires_grad_(True)
    uv = model(query, meta)
    u, v = uv[:, 0:1], uv[:, 1:2]
    gu, gv = gradients(u, query), gradients(v, query)
    vorticity = gv[:, 0:1] - gu[:, 1:2]
    gw = gradients(vorticity, query)
    gxx = gradients(gw[:, 0:1], query)[:, 0:1]
    gyy = gradients(gw[:, 1:2], query)[:, 1:2]
    continuity = gu[:, 0:1] + gv[:, 1:2]
    vorticity_transport = (
        gw[:, 2:3] + u * gw[:, 0:1] + v * gw[:, 1:2]
        - (gxx + gyy) / float(reynolds)
    )
    return continuity, vorticity_transport


def allocate_batch(total: int, cases: list[FlowCase]) -> list[int]:
    base, extra = divmod(total, len(cases))
    return [base + (i < extra) for i in range(len(cases))]


def time_bounds(case: FlowCase, tau_range: tuple[float, float], count: int, rng: np.random.Generator) -> np.ndarray:
    lo, hi = tau_range
    tau = rng.uniform(lo, hi, size=count)
    return case.times[0] + (tau + 1.0) * 0.5 * (case.times[-1] - case.times[0])


def sample_training(case: FlowCase, count: int, tau_range: tuple[float, float], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    assert case.sensors is not None and case.sensor_pairs is not None
    tau_all = 2 * (case.times - case.times[0]) / (case.times[-1] - case.times[0]) - 1
    eligible = case.sensor_pairs[(tau_all[case.sensor_pairs[:, 0]] >= tau_range[0]) & (tau_all[case.sensor_pairs[:, 0]] <= tau_range[1])]
    if not len(eligible):
        raise ValueError(f"No sensor samples in time segment {tau_range} for {case.name}")
    chosen = eligible[rng.integers(0, len(eligible), size=count)]
    ti, sensor_slot = chosen[:, 0], chosen[:, 1]
    node_ids = case.sensors[sensor_slot]
    query = np.column_stack((case.xy[node_ids], case.times[ti])).astype(np.float32)
    truth = case.uv[ti, node_ids].astype(np.float32, copy=False)
    return query, truth


def sample_collocation(case: FlowCase, count: int, tau_range: tuple[float, float], rng: np.random.Generator) -> np.ndarray:
    accepted = []
    remaining = count
    while remaining:
        draw = max(remaining * 2, 64)
        xmin, xmax, ymin, ymax = case.bounds
        coords = np.column_stack((rng.uniform(xmin, xmax, draw), rng.uniform(ymin, ymax, draw)))
        times = time_bounds(case, tau_range, draw, rng)
        keep = body_level(coords, times, case) > 1.0 + 1e-5
        points = np.column_stack((coords[keep], times[keep])).astype(np.float32)
        if len(points):
            accepted.append(points[:remaining])
            remaining -= min(remaining, len(points))
    return np.concatenate(accepted, axis=0)


def sample_boundary(case: FlowCase, count: int, tau_range: tuple[float, float], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    times = time_bounds(case, tau_range, count, rng)
    theta = rng.uniform(0, 2 * np.pi, size=count)
    a, b = case.axes
    cy = case.center_y + case.amplitude * np.sin(case.omega * times + case.phase)
    query = np.column_stack((case.center_x + a * np.cos(theta), cy + b * np.sin(theta), times)).astype(np.float32)
    target = np.column_stack((np.zeros(count), case.amplitude * case.omega * np.cos(case.omega * times + case.phase))).astype(np.float32)
    return query, target


def tensor_batch(query: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(query, dtype=torch.float32, device=device)


def clone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def checkpoint_state(
    path: Path,
    model: VelocityNet,
    optimizer: torch.optim.Optimizer,
    segment: int,
    step: int,
    completed: list[dict[str, torch.Tensor]],
    config: dict[str, Any],
    signature: str,
    rng: np.random.Generator,
    elapsed: float,
) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": clone_state(model),
            "optimizer": optimizer.state_dict(),
            "segment": segment,
            "step": step,
            "completed": completed,
            "config": config,
            "signature": signature,
            "rng": rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "elapsed": elapsed,
        },
        tmp,
    )
    tmp.replace(path)


def case_signature(cases: list[FlowCase]) -> str:
    h = hashlib.sha256()
    for case in cases:
        h.update(case.signature.encode())
    return h.hexdigest()


def train_model(args: argparse.Namespace, cases: list[FlowCase], config: dict[str, Any], kind: str) -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for training; install a PyTorch build for your machine.")
    out = Path(args.run_dir) / kind
    out.mkdir(parents=True, exist_ok=True)
    device_name = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    if int(config["batch"]) < len(cases):
        raise ValueError("batch must be at least the number of training cases to keep batches balanced")
    torch.manual_seed(int(config["seed"]))
    rng = np.random.default_rng(int(config["seed"]))
    model = VelocityNet(int(config["width"]), attention=(kind == "attention")).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["lr"]))
    n_segments = int(config["segments"]) if kind == "segmented" else 1
    completed: list[dict[str, torch.Tensor]] = []
    start_segment = 0
    start_step = 0
    elapsed_before = 0.0
    ckpt = out / "checkpoint.pt"
    signature = case_signature(cases)
    if args.resume and ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        if state["config"] != config or state["signature"] != signature:
            raise ValueError(f"Checkpoint mismatch in {ckpt}; data or config changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_segment, start_step = int(state["segment"]), int(state["step"])
        completed = state["completed"]
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"].cpu())
        elapsed_before = float(state["elapsed"])

    tic = time.perf_counter()
    total_steps = int(config["steps"])
    for segment in range(start_segment, n_segments):
        lo = -1.0 + 2.0 * segment / n_segments
        hi = -1.0 + 2.0 * (segment + 1) / n_segments
        tau_range = (lo, hi)
        step0 = start_step if segment == start_segment else 0
        for step in range(step0, total_steps):
            data_q, data_y, physics_q, boundary_q, boundary_y = [], [], [], [], []
            for case, n_data in zip(cases, allocate_batch(int(config["batch"]), cases)):
                n_col = max(1, int(round(int(config["collocation"]) / len(cases))))
                n_wall = max(1, int(round(int(config["boundary"]) / len(cases))))
                dq, dy = sample_training(case, n_data, tau_range, rng)
                pq = sample_collocation(case, n_col, tau_range, rng)
                bq, by = sample_boundary(case, n_wall, tau_range, rng)
                data_q.append(dq)
                data_y.append(dy)
                physics_q.append(pq)
                boundary_q.append(bq)
                boundary_y.append(by)
            dq = tensor_batch(np.concatenate(data_q), device)
            dy = tensor_batch(np.concatenate(data_y), device)
            bq = tensor_batch(np.concatenate(boundary_q), device)
            by = tensor_batch(np.concatenate(boundary_y), device)
            dmeta = torch.cat([meta_tensor(case, len(points), device) for case, points in zip(cases, data_q)])
            bmeta = torch.cat([meta_tensor(case, len(points), device) for case, points in zip(cases, boundary_q)])

            optimizer.zero_grad(set_to_none=True)
            data_loss = torch.mean((model(dq, dmeta) - dy) ** 2)
            boundary_loss = torch.mean((model(bq, bmeta) - by) ** 2)
            residual_terms = [velocity_residuals(model, tensor_batch(points, device), meta_tensor(case, len(points), device), case.reynolds) for case, points in zip(cases, physics_q)]
            continuity_loss = torch.stack([item[0].square().mean() for item in residual_terms]).mean()
            vorticity_loss = torch.stack([item[1].square().mean() for item in residual_terms]).mean()
            physics_loss = continuity_loss + vorticity_loss
            loss = (
                data_loss
                + float(config["boundary_weight"]) * boundary_loss
                + float(config["physics_weight"]) * physics_loss
            )
            loss.backward()
            if float(config.get("gradient_clip", 0)) > 0:
                nn.utils.clip_grad_norm_(model.parameters(), float(config["gradient_clip"]))
            optimizer.step()

            completed_steps = step + 1
            if completed_steps % int(config["checkpoint_every"]) == 0:
                checkpoint_state(ckpt, model, optimizer, segment, completed_steps, completed, config, signature, rng, elapsed_before + time.perf_counter() - tic)
            if completed_steps % int(config.get("log_every", 100)) == 0 or completed_steps == total_steps:
                print(
                    f"{kind} segment={segment + 1}/{n_segments} step={completed_steps}/{total_steps} "
                    f"loss={loss.item():.5g} data={data_loss.item():.5g} bc={boundary_loss.item():.5g} "
                    f"continuity={continuity_loss.item():.5g} vorticity={vorticity_loss.item():.5g}",
                    flush=True,
                )

        completed.append(clone_state(model))
        start_step = 0
        optimizer = torch.optim.Adam(model.parameters(), lr=float(config["lr"]))
        checkpoint_state(ckpt, model, optimizer, segment + 1, 0, completed, config, signature, rng, elapsed_before + time.perf_counter() - tic)
        if args.stop_after_segment and segment + 1 == args.stop_after_segment:
            print(f"Stopped after segment {segment + 1} as requested.", flush=True)
            return

    elapsed = elapsed_before + time.perf_counter() - tic
    results = {
        "experiment": kind,
        "label": config.get("label", "velocity-only generalized PINN"),
        "training_cases": [case.name for case in cases],
        "total_optimizer_steps": total_steps * n_segments,
        "elapsed_training_seconds": elapsed,
        "outputs": ["u", "v"],
        "physics": ["continuity", "pressure-eliminated vorticity transport"],
        "per_case": {},
    }
    for case in cases:
        case_result = evaluate_case(model, completed, n_segments, case, config, device, out / case.name)
        results["per_case"][case.name] = case_result
    (out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_results_csv(Path(args.run_dir) / "results.csv", kind, results)
    print(f"Saved {out / 'metrics.json'}", flush=True)


def predict_segmented(
    model: VelocityNet,
    states: list[dict[str, torch.Tensor]],
    n_segments: int,
    query: np.ndarray,
    case: FlowCase,
    device: torch.device,
) -> np.ndarray:
    tau = 2 * (query[:, 2] - case.times[0]) / (case.times[-1] - case.times[0]) - 1
    routes = np.minimum(((tau + 1) * 0.5 * n_segments).astype(int), n_segments - 1)
    result = np.empty((len(query), 2), dtype=np.float32)
    for segment in np.unique(routes):
        indices = np.flatnonzero(routes == segment)
        model.load_state_dict(states[int(segment)])
        with torch.no_grad():
            for start in range(0, len(indices), 4096):
                idx = indices[start:start + 4096]
                q = tensor_batch(query[idx], device)
                result[idx] = model(q, meta_tensor(case, len(idx), device)).cpu().numpy()
    return result


def evaluate_case(
    model: VelocityNet,
    states: list[dict[str, torch.Tensor]],
    n_segments: int,
    case: FlowCase,
    config: dict[str, Any],
    device: torch.device,
    out: Path,
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    assert case.sensors is not None
    held = np.ones(len(case.xy), dtype=bool)
    held[case.sensors] = False
    available = np.flatnonzero(held)
    rng = np.random.default_rng(int(config["seed"]) + (0 if case.name == "cylinder" else 1))
    n_nodes = min(int(config["eval_nodes"]), len(available))
    eval_nodes = np.sort(rng.choice(available, size=n_nodes, replace=False))
    n_times = min(int(config["eval_snapshots"]), len(case.times))
    eval_times = np.unique(np.linspace(0, len(case.times) - 1, n_times, dtype=int))
    predictions, truths = [], []
    for ti in eval_times:
        fluid = body_level(case.xy[eval_nodes], case.times[ti], case) >= 1.0 - 1e-5
        ids = eval_nodes[fluid]
        if not len(ids):
            continue
        q = np.column_stack((case.xy[ids], np.full(len(ids), case.times[ti]))).astype(np.float32)
        predictions.append(predict_segmented(model, states, n_segments, q, case, device))
        truths.append(case.uv[ti, ids])
    pred = np.concatenate(predictions)
    truth = np.concatenate(truths)
    error = pred - truth
    rmse = np.sqrt(np.mean(error ** 2, axis=0))
    ref = np.sqrt(np.mean(truth ** 2, axis=0))
    metrics = {
        "reynolds": case.reynolds,
        "body_axes": list(case.axes),
        "body_center_at_t0": [case.center_x, case.center_y + case.amplitude * math.sin(case.phase)],
        "body_motion": {"vertical_amplitude": case.amplitude, "angular_frequency": case.omega, "phase": case.phase},
        "evaluation_times": [float(case.times[i]) for i in eval_times],
        "held_out_nodes_per_time_at_most": int(n_nodes),
        "evaluation_point_count": int(len(truth)),
        "components": ["u", "v"],
        "rmse": rmse.tolist(),
        "relative_l2_percent": (100 * rmse / np.maximum(ref, 1e-12)).tolist(),
    }

    mid = len(case.times) // 2
    snapshot_ids = eval_nodes[body_level(case.xy[eval_nodes], case.times[mid], case) >= 1.0 - 1e-5]
    snapshot_q = np.column_stack((case.xy[snapshot_ids], np.full(len(snapshot_ids), case.times[mid]))).astype(np.float32)
    snapshot_pred = predict_segmented(model, states, n_segments, snapshot_q, case, device)
    snapshot_truth = case.uv[mid, snapshot_ids]
    save_snapshot(out / "snapshot.png", case, snapshot_ids, snapshot_truth, snapshot_pred, float(case.times[mid]))
    metrics["snapshot_time"] = float(case.times[mid])
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def save_snapshot(path: Path, case: FlowCase, ids: np.ndarray, truth: np.ndarray, pred: np.ndarray, snapshot_time: float) -> None:
    if plt is None:
        return
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    err = np.abs(pred - truth)
    for row, name in enumerate(("u", "v")):
        lo = min(float(truth[:, row].min()), float(pred[:, row].min()))
        hi = max(float(truth[:, row].max()), float(pred[:, row].max()))
        for col, (field, title) in enumerate(((truth[:, row], "reference"), (pred[:, row], "prediction"), (err[:, row], "absolute error"))):
            kwargs = {"vmin": lo, "vmax": hi} if col < 2 else {}
            image = axes[row, col].scatter(case.xy[ids, 0], case.xy[ids, 1], c=field, s=4, cmap="viridis", **kwargs)
            axes[row, col].set_title(f"{name}: {title}")
            axes[row, col].set_aspect("equal", adjustable="box")
            fig.colorbar(image, ax=axes[row, col])
    fig.suptitle(f"{case.name}, Re={case.reynolds:g}, t={snapshot_time:g}")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_results_csv(path: Path, experiment: str, results: dict[str, Any]) -> None:
    rows = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    for name, metrics in results["per_case"].items():
        row = {
            "experiment": experiment,
            "case": name,
            "reynolds": metrics["reynolds"],
            "evaluation_points": metrics["evaluation_point_count"],
            "u_rmse": metrics["rmse"][0],
            "v_rmse": metrics["rmse"][1],
            "u_relative_l2_percent": metrics["relative_l2_percent"][0],
            "v_relative_l2_percent": metrics["relative_l2_percent"][1],
        }
        rows = [item for item in rows if not (item["experiment"] == experiment and item["case"] == name)] + [row]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["experiment", "case", "reynolds", "evaluation_points", "u_rmse", "v_rmse", "u_relative_l2_percent", "v_relative_l2_percent"])
        writer.writeheader()
        writer.writerows(rows)


def load_cases(args: argparse.Namespace) -> list[FlowCase]:
    cases = []
    if args.dataset in ("both", "cylinder"):
        cases.append(read_cylinder(Path(args.cylinder_data), args.cylinder_radius, tuple(args.cylinder_center)))
    if args.dataset in ("both", "airfoil"):
        crop = tuple(args.airfoil_crop) if args.airfoil_crop else None
        cases.append(
            read_airfoil(
                Path(args.airfoil_data), args.airfoil_re, args.airfoil_dt,
                args.airfoil_omega, args.airfoil_amplitude, args.airfoil_phase,
                args.airfoil_body_x, (args.airfoil_a, args.airfoil_b), crop,
            )
        )
    return cases


def read_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    required = {"seed", "width", "lr", "batch", "collocation", "boundary", "boundary_weight", "physics_weight", "steps", "segments", "checkpoint_every", "sensor_count", "eval_nodes", "eval_snapshots"}
    missing = required.difference(config)
    if missing:
        raise ValueError(f"Config {path} is missing keys: {sorted(missing)}")
    if config["width"] < 4 or config["batch"] < 1 or config["collocation"] < 1 or config["boundary"] < 1 or config["steps"] < 1 or config["segments"] < 1:
        raise ValueError("width, batch, collocation, boundary, steps and segments must be positive")
    if config["checkpoint_every"] < 1 or config["sensor_count"] < 1 or config["eval_nodes"] < 1 or config["eval_snapshots"] < 1 or config["lr"] <= 0:
        raise ValueError("checkpoint cadence, sensor/evaluation counts and learning rate must be positive")
    return config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("verify", "train"):
        q = sub.add_parser(command)
        q.add_argument("--dataset", choices=("both", "cylinder", "airfoil"), default="both")
        q.add_argument("--cylinder-data", type=Path, default=ROOT / "Data/prepared/cylinder_crop.npz")
        q.add_argument("--airfoil-data", type=Path, default=ROOT / "proprietary_data/300_1pt0")
        q.add_argument("--run-dir", type=Path, default=Path(__file__).resolve().parent / "runs/both")
        q.add_argument("--cylinder-radius", type=float, default=0.5)
        q.add_argument("--cylinder-center", nargs=2, type=float, default=(0.0, 0.0), metavar=("X", "Y"))
        q.add_argument("--airfoil-re", type=float, default=300.0)
        q.add_argument("--airfoil-dt", type=float, default=0.0002)
        q.add_argument("--airfoil-omega", type=float, default=4.0)
        q.add_argument("--airfoil-amplitude", type=float, default=0.25)
        q.add_argument("--airfoil-phase", type=float, default=0.0)
        q.add_argument("--airfoil-body-x", type=float, default=0.0)
        q.add_argument("--airfoil-a", type=float, default=0.5)
        q.add_argument("--airfoil-b", type=float, default=0.0625)
        q.add_argument("--airfoil-crop", nargs=4, type=float, default=(-1.5, 6.0, -1.5, 1.5), metavar=("XMIN", "XMAX", "YMIN", "YMAX"))
        if command == "train":
            q.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "configs/default.json")
            q.add_argument("--experiment", choices=("all", "plain", "attention", "segmented"), default="all")
            q.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
            q.add_argument("--resume", action="store_true")
            q.add_argument("--stop-after-segment", type=int, default=0, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "train" and torch is None:
        raise RuntimeError("PyTorch is required for training; install a PyTorch build for your machine.")
    cases = load_cases(args)
    for case in cases:
        print(
            f"{case.name}: xy={case.xy.shape}, uv={case.uv.shape}, Re={case.reynolds:g}, "
            f"time=[{case.times[0]:g},{case.times[-1]:g}], axes={case.axes}, "
            f"motion amplitude={case.amplitude:g}, omega={case.omega:g}",
            flush=True,
        )
    if args.command == "verify":
        print("Data formats, finite u/v values and body metadata are valid.", flush=True)
        return

    config = read_config(args.config)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        assign_sensors(case, run_dir, int(config["sensor_count"]))
        print(f"{case.name}: using {len(case.sensors)} fixed spatial velocity sensors", flush=True)
    experiments = ("plain", "segmented", "attention") if args.experiment == "all" else (args.experiment,)
    for kind in experiments:
        train_model(args, cases, config, kind)


if __name__ == "__main__":
    main()
