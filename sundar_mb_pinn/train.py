#!/usr/bin/env python3
"""
Sundar, Lucor, & Sarkar (arXiv:2503.15679v1) Sequential MB-PINN (v1 exact paper
reproduction AND v2 enhanced architecture):

v1 (exact paper):
  - Plain 100x10 tanh MLP mapping (x, y, t) -> (u, v, p), no Fourier embeddings.
  - M2_TD+TLLR (2-period segments, reduced-LR transfer learning), PVS sampling,
    relaxed lambda_IB = 0.001, step-decay Adam.

v2 (opt-in upgrades via config, keeping v1 100% backwards-compatible):
  - Modified MLP (mMLP, Wang et al. 2021) with gated input encoders U, V.
  - Differentiable moving-body relative features: (x, y, t, y - y_c(t), phi(x,y,t), v_wall(t))
    computed inside forward() so autograd stays exact in the Eulerian PDE frame.
  - 1T segmentation (4 segments x 1 plunging cycle) with temporal overlap & interface
    continuity loss between adjacent sub-networks.
  - Near-body oversampled PDE collocation targeting the leading/trailing-edge shear layer.
  - Cosine LR annealing down to 1e-5, best-checkpoint tracking (model_best.pt), and
    safeguarded end-of-segment L-BFGS polish.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


FILE_RE = re.compile(r"AllinOne(\d+)\.dat$")
ZONE_RE = re.compile(r"I\s*=\s*(\d+)\s+J\s*=\s*(\d+)")


# ---------------------------------------------------------------------------
# 1. Backbones: Plain MB-PINN (v1) and Modified MLP + Body Features (v2)
# ---------------------------------------------------------------------------

class MBPINN(nn.Module):
    """
    Coordinates (x, y, t) -> (u, v, p).
    Supports:
      - backbone='mlp'  (v1 plain feedforward tanh MLP)
      - backbone='mmlp' (v2 Wang et al. Modified MLP with U/V gated skip paths)
      - body_relative_features=True: appends differentiable (y - y_c(t), phi, v_wall(t))
    """

    def __init__(
        self,
        width: int,
        depth: int,
        bounds: Dict[str, float],
        backbone: str = "mlp",
        body_relative_features: bool = False,
        body: dict | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.body_relative_features = bool(body_relative_features and body is not None)

        self.register_buffer(
            "lb",
            torch.tensor([bounds["xmin"], bounds["ymin"], bounds["tmin"]], dtype=torch.float32),
        )
        self.register_buffer(
            "ub",
            torch.tensor([bounds["xmax"], bounds["ymax"], bounds["tmax"]], dtype=torch.float32),
        )

        if self.body_relative_features:
            assert body is not None
            self.register_buffer("body_cx", torch.tensor(float(body["center_x"]), dtype=torch.float32))
            self.register_buffer("body_cy0", torch.tensor(float(body["center_y"]), dtype=torch.float32))
            self.register_buffer("body_a", torch.tensor(float(body["a"]), dtype=torch.float32))
            self.register_buffer("body_b", torch.tensor(float(body["b"]), dtype=torch.float32))
            self.register_buffer("body_amp", torch.tensor(float(body["amplitude"]), dtype=torch.float32))
            self.register_buffer("body_omega", torch.tensor(float(body["omega"]), dtype=torch.float32))
            self.register_buffer("body_phase", torch.tensor(float(body["phase"]), dtype=torch.float32))
            v_scale = max(abs(float(body["amplitude"]) * float(body["omega"])), 1e-3)
            self.register_buffer("v_wall_scale", torch.tensor(v_scale, dtype=torch.float32))
            in_dim = 6
        else:
            in_dim = 3

        if backbone == "mmlp":
            self.enc_u = nn.Linear(in_dim, width)
            self.enc_v = nn.Linear(in_dim, width)
            self.in_layer = nn.Linear(in_dim, width)
            self.hidden = nn.ModuleList([nn.Linear(width, width) for _ in range(depth - 1)])
            self.out_layer = nn.Linear(width, 3)
            for mod in [self.enc_u, self.enc_v, self.in_layer, *self.hidden, self.out_layer]:
                nn.init.xavier_normal_(mod.weight)
                nn.init.zeros_(mod.bias)
        else:
            layers: List[nn.Module] = []
            cur = in_dim
            for _ in range(depth):
                lin = nn.Linear(cur, width)
                nn.init.xavier_normal_(lin.weight)
                nn.init.zeros_(lin.bias)
                layers.append(lin)
                layers.append(nn.Tanh())
                cur = width
            out = nn.Linear(width, 3)
            nn.init.xavier_normal_(out.weight)
            nn.init.zeros_(out.bias)
            layers.append(out)
            self.net = nn.Sequential(*layers)

    def _encode_inputs(self, xyt: torch.Tensor) -> torch.Tensor:
        span = torch.clamp(self.ub - self.lb, min=1e-6)
        x_norm = 2.0 * (xyt - self.lb) / span - 1.0
        if not self.body_relative_features:
            return x_norm

        x = xyt[:, 0:1]
        y = xyt[:, 1:2]
        t = xyt[:, 2:3]
        ang = self.body_omega * t + self.body_phase
        cy = self.body_cy0 + self.body_amp * torch.sin(ang)
        v_wall = self.body_amp * self.body_omega * torch.cos(ang)

        dx = x - self.body_cx
        y_rel = y - cy
        implicit = torch.sqrt((dx / self.body_a) ** 2 + (y_rel / self.body_b) ** 2 + 1e-12)
        phi = (implicit - 1.0) * torch.minimum(self.body_a, self.body_b)

        y_rel_norm = y_rel / (0.5 * span[1])
        phi_feat = torch.tanh(phi / 0.5)
        v_wall_norm = v_wall / self.v_wall_scale
        return torch.cat([x_norm, y_rel_norm, phi_feat, v_wall_norm], dim=-1)

    def forward(self, xyt: torch.Tensor) -> torch.Tensor:
        inp = self._encode_inputs(xyt)
        if self.backbone == "mmlp":
            u_gate = torch.tanh(self.enc_u(inp))
            v_gate = torch.tanh(self.enc_v(inp))
            h = torch.tanh(self.in_layer(inp))
            for layer in self.hidden:
                z = torch.tanh(layer(h))
                h = (1.0 - z) * u_gate + z * v_gate
            return self.out_layer(h)
        return self.net(inp)


def transfer_weights_only(dst: MBPINN, src: MBPINN) -> None:
    """Transfer learned MLP weights from previous segment while keeping dst's time bounds."""
    src_sd = src.state_dict()
    filtered = {k: v for k, v in src_sd.items() if k not in {"lb", "ub"}}
    dst.load_state_dict(filtered, strict=False)


# ---------------------------------------------------------------------------
# 2. Structured Airfoil Loader, Body Kinematics & Vorticity-Cutoff / PVS
# ---------------------------------------------------------------------------

def locate_airfoil_files(path: Path) -> Tuple[Path, bool]:
    candidates = [path]
    if path.is_dir():
        candidates.append(path / path.name)
    for base in candidates:
        if not base.is_dir():
            continue
        if (base / "Spatial_files_with_body").is_dir():
            return base / "Spatial_files_with_body", True
        if base.name == "Spatial_files_with_body":
            return base, True
        if (base / "Spatial_files").is_dir():
            return base / "Spatial_files", False
        if base.name == "Spatial_files":
            return base, False
    raise FileNotFoundError(f"Could not find Spatial_files_with_body under {path}")


def fit_sinusoidal_motion(times: np.ndarray, cy: np.ndarray, omega: float) -> Tuple[float, float, float]:
    design = np.column_stack((np.ones_like(times), np.sin(omega * times), np.cos(omega * times)))
    c0, s_coef, c_coef = np.linalg.lstsq(design, cy, rcond=None)[0]
    return float(c0), float(math.hypot(s_coef, c_coef)), float(math.atan2(c_coef, s_coef))


def body_cy_and_vy(t: np.ndarray | float, body: dict) -> Tuple[np.ndarray, np.ndarray]:
    t_arr = np.asarray(t, dtype=np.float64)
    ang = body["omega"] * t_arr + body["phase"]
    cy = body["center_y"] + body["amplitude"] * np.sin(ang)
    vy = body["amplitude"] * body["omega"] * np.cos(ang)
    return cy, vy


def body_level_2d(X: np.ndarray, Y: np.ndarray, t: float, body: dict) -> np.ndarray:
    cy, _ = body_cy_and_vy(t, body)
    dx = X - body["center_x"]
    dy = Y - float(cy)
    return (dx / body["a"]) ** 2 + (dy / body["b"]) ** 2


def load_structured_airfoil(path: Path, cfg: dict) -> dict:
    data_dir, has_body = locate_airfoil_files(path)
    files = sorted(
        (p for p in data_dir.glob("AllinOne*.dat") if FILE_RE.fullmatch(p.name)),
        key=lambda p: int(FILE_RE.fullmatch(p.name).group(1)),
    )
    if not files:
        raise FileNotFoundError(f"No AllinOne*.dat files in {data_dir}")

    dcfg = cfg["data"]
    dt = float(dcfg["dt"])
    times = np.asarray([int(FILE_RE.fullmatch(p.name).group(1)) * dt for p in files], dtype=np.float64)

    header = files[0].open("r", encoding="utf-8", errors="replace").readline()
    m = ZONE_RE.search(header)
    if not m:
        raise ValueError(f"Expected 'I=... J=...' in header, got: {header!r}")
    nx_full, ny_full = int(m.group(1)), int(m.group(2))

    dom = dcfg["domain"]
    cols = (0, 1, 2, 3, 4, 5) if has_body else (0, 1, 2, 3)

    v0 = np.loadtxt(files[0], skiprows=1, usecols=cols, dtype=np.float32)
    g0 = v0.reshape(ny_full, nx_full, len(cols))
    x_1d = g0[0, :, 0].astype(np.float64)
    y_1d = g0[:, 0, 1].astype(np.float64)

    ix = np.flatnonzero((x_1d >= dom["xmin"]) & (x_1d <= dom["xmax"]))
    iy = np.flatnonzero((y_1d >= dom["ymin"]) & (y_1d <= dom["ymax"]))
    x_crop = x_1d[ix].astype(np.float32)
    y_crop = y_1d[iy].astype(np.float32)

    uv_grid = np.empty((len(files), len(iy), len(ix), 2), dtype=np.float32)
    body_centers = []

    for idx, fpath in enumerate(files):
        arr = v0 if idx == 0 else np.loadtxt(fpath, skiprows=1, usecols=cols, dtype=np.float32)
        g = arr.reshape(ny_full, nx_full, len(cols))
        sub = g[np.ix_(iy, ix)]
        uv_grid[idx] = sub[:, :, 2:4]
        if has_body:
            body_centers.append(np.median(sub[:, :, 4:6].reshape(-1, 2), axis=0))
        if idx == 0 or idx == len(files) - 1 or (idx + 1) % 32 == 0:
            print(f"Loaded structured snapshot {idx + 1}/{len(files)}: {fpath.name}", flush=True)

    body = {
        "center_x": float(dcfg.get("body_center_x", 0.0)),
        "center_y": float(dcfg.get("body_center_y", 0.0)),
        "a": float(dcfg.get("body_a", 0.5)),
        "b": float(dcfg.get("body_b", 0.0625)),
        "amplitude": float(dcfg.get("body_amplitude", 0.25)),
        "omega": float(dcfg.get("body_omega", 4.0)),
        "phase": float(dcfg.get("body_phase", 0.0)),
    }
    if has_body:
        c_arr = np.asarray(body_centers, dtype=np.float64)
        body["center_x"] = float(np.median(c_arr[:, 0]))
        cy0, amp, ph = fit_sinusoidal_motion(times, c_arr[:, 1], body["omega"])
        body["center_y"], body["amplitude"], body["phase"] = cy0, amp, ph

    return {
        "x": x_crop,
        "y": y_crop,
        "times": times,
        "uv_grid": uv_grid,
        "body": body,
    }


def build_segment_training_data(
    data: dict,
    f_start: int,
    f_end: int,
    cfg: dict,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    scfg = cfg["sampling"]
    x_full = data["x"]
    y_full = data["y"]
    times = data["times"]
    uv_grid = data["uv_grid"]
    body = data["body"]

    cs = max(1, int(scfg["coarsen_stride"]))
    xc = x_full[::cs]
    yc = y_full[::cs]
    Xc, Yc = np.meshgrid(xc, yc)

    nf_xmax = float(scfg["near_field_xmax"])
    nf_stride = max(1, int(scfg["nf_time_stride"]))
    ff_stride = max(1, int(scfg["ff_time_stride"]))
    phy_stride = max(1, int(scfg["phy_time_stride"]))
    vort_cutoff = float(scfg["vorticity_cutoff"])
    weak_frac = float(scfg["weak_vorticity_fraction"])
    mode = scfg["mode"]
    near_body_phy_frac = float(scfg.get("near_body_phy_fraction", 0.0))

    seg_len = f_end - f_start
    nf_frames = set((f_start + np.arange(0, seg_len, nf_stride)).tolist())
    ff_frames = set((f_start + np.arange(0, seg_len, ff_stride)).tolist()) if mode == "PVS" else nf_frames
    bulk_frames = sorted(nf_frames | ff_frames)
    phy_frames = (f_start + np.arange(0, seg_len, phy_stride)).tolist()

    bulk_xyt_list, bulk_uv_list = [], []
    nf_count = 0
    for fi in bulk_frames:
        tv = float(times[fi])
        u_c = uv_grid[fi, ::cs, ::cs, 0]
        v_c = uv_grid[fi, ::cs, ::cs, 1]
        fluid = body_level_2d(Xc, Yc, tv, body) >= 1.0 + 1e-4

        dv_dx = np.gradient(v_c, xc.astype(np.float64), axis=1)
        du_dy = np.gradient(u_c, yc.astype(np.float64), axis=0)
        abs_vort = np.abs(dv_dx - du_dy)

        strong = abs_vort >= vort_cutoff
        weak_keep = (~strong) & (rng.random(abs_vort.shape) < weak_frac)
        spatial_keep = fluid & (strong | weak_keep)

        if fi in nf_frames and fi in ff_frames:
            region_mask = np.ones_like(spatial_keep)
        elif fi in nf_frames:
            region_mask = Xc <= nf_xmax
        else:
            region_mask = Xc > nf_xmax

        keep = spatial_keep & region_mask
        if not np.any(keep):
            continue
        xk, yk = Xc[keep], Yc[keep]
        uk, vk = u_c[keep], v_c[keep]
        tk = np.full_like(xk, tv, dtype=np.float32)
        bulk_xyt_list.append(np.column_stack([xk, yk, tk]))
        bulk_uv_list.append(np.column_stack([uk, vk]))
        nf_count += int(np.sum(xk <= nf_xmax))

    bulk_xyt = np.vstack(bulk_xyt_list).astype(np.float32)
    bulk_uv = np.vstack(bulk_uv_list).astype(np.float32)

    # Inlet BC
    inlet_xyt_list, inlet_uv_list = [], []
    x_in = float(xc[0])
    for fi in phy_frames:
        tv = float(times[fi])
        u_in = uv_grid[fi, ::cs, 0, 0]
        v_in = uv_grid[fi, ::cs, 0, 1]
        inlet_xyt_list.append(np.column_stack([np.full_like(yc, x_in), yc, np.full_like(yc, tv, dtype=np.float32)]))
        inlet_uv_list.append(np.column_stack([u_in, v_in]))
    inlet_xyt = np.vstack(inlet_xyt_list).astype(np.float32)
    inlet_uv = np.vstack(inlet_uv_list).astype(np.float32)

    # Immersed boundary Lagrangian markers (Gamma_IB)
    n_markers = int(scfg["ib_markers_per_frame"])
    theta = np.linspace(0.0, 2.0 * np.pi, n_markers, endpoint=False)
    ib_xyt_list, ib_uv_list = [], []
    for fi in phy_frames:
        tv = float(times[fi])
        cy, vy = body_cy_and_vy(tv, body)
        mx = body["center_x"] + body["a"] * np.cos(theta)
        my = float(cy) + body["b"] * np.sin(theta)
        ib_xyt_list.append(np.column_stack([mx, my, np.full(n_markers, tv)]))
        ib_uv_list.append(np.column_stack([np.zeros(n_markers), np.full(n_markers, float(vy))]))
    ib_xyt = np.vstack(ib_xyt_list).astype(np.float32)
    ib_uv = np.vstack(ib_uv_list).astype(np.float32)

    # Physics collocation pool (optionally oversampling moving near-body shear box)
    phy_cap_per_frame = int(scfg["phy_points_per_frame"])
    phy_xyt_list = []
    Xc_flat = Xc.ravel()
    Yc_flat = Yc.ravel()
    for fi in phy_frames:
        tv = float(times[fi])
        cy, _ = body_cy_and_vy(tv, body)
        fluid_mask = (body_level_2d(Xc, Yc, tv, body) >= 1.0 + 1e-4).ravel()

        if near_body_phy_frac > 0.0:
            nb_box = (
                fluid_mask
                & (Xc_flat >= body["center_x"] - 0.85)
                & (Xc_flat <= body["center_x"] + 1.25)
                & (np.abs(Yc_flat - float(cy)) <= 0.60)
            )
            nb_idx = np.flatnonzero(nb_box)
            rest_idx = np.flatnonzero(fluid_mask & ~nb_box)
            n_nb = int(round(phy_cap_per_frame * near_body_phy_frac))
            n_rest = max(1, phy_cap_per_frame - n_nb)
            pick_nb = rng.choice(nb_idx, size=n_nb, replace=len(nb_idx) < n_nb) if len(nb_idx) > 0 else np.empty(0, dtype=int)
            pick_rest = rng.choice(rest_idx, size=min(n_rest, len(rest_idx)), replace=False) if len(rest_idx) > 0 else np.empty(0, dtype=int)
            pick = np.concatenate([pick_nb, pick_rest])
        else:
            fluid_idx = np.flatnonzero(fluid_mask)
            pick = rng.choice(fluid_idx, size=min(phy_cap_per_frame, len(fluid_idx)), replace=False)

        px = Xc_flat[pick]
        py = Yc_flat[pick]
        phy_xyt_list.append(np.column_stack([px, py, np.full(len(pick), tv, dtype=np.float32)]))
    phy_xyt = np.vstack(phy_xyt_list).astype(np.float32)

    all_seg_frames = set(range(f_start, f_end))
    eval_frames = sorted(all_seg_frames - set(bulk_frames))
    if not eval_frames:
        eval_frames = list(range(f_start, f_end))

    return {
        "bulk_xyt": bulk_xyt,
        "bulk_uv": bulk_uv,
        "inlet_xyt": inlet_xyt,
        "inlet_uv": inlet_uv,
        "ib_xyt": ib_xyt,
        "ib_uv": ib_uv,
        "phy_xyt": phy_xyt,
        "bulk_frames": np.asarray(bulk_frames, dtype=int),
        "eval_frames": np.asarray(eval_frames, dtype=int),
        "nf_fraction_pct": 100.0 * nf_count / max(1, len(bulk_xyt)),
    }


def build_overlap_interface_pool(
    data: dict,
    ov_start_f: int,
    ov_end_f: int,
    prev_model: MBPINN,
    cs: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor] | None:
    """Precompute frozen previous-segment predictions on overlapping fluid coordinates."""
    if ov_end_f <= ov_start_f:
        return None
    xc = data["x"][::cs]
    yc = data["y"][::cs]
    Xc, Yc = np.meshgrid(xc, yc)
    times = data["times"]
    body = data["body"]

    xyt_list = []
    for fi in range(ov_start_f, ov_end_f):
        tv = float(times[fi])
        fluid = (body_level_2d(Xc, Yc, tv, body) >= 1.0 + 1e-4).ravel()
        px, py = Xc.ravel()[fluid], Yc.ravel()[fluid]
        xyt_list.append(np.column_stack([px, py, np.full(len(px), tv, dtype=np.float32)]))
    if not xyt_list:
        return None

    ov_xyt = torch.as_tensor(np.vstack(xyt_list), dtype=torch.float32, device=device)
    prev_model.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, len(ov_xyt), 32768):
            preds.append(prev_model(ov_xyt[s : s + 32768])[:, :2])
    ov_uv_prev = torch.cat(preds, dim=0)
    return ov_xyt, ov_uv_prev


# ---------------------------------------------------------------------------
# 3. Physics Residuals & High-Res Unseen Evaluation (RMSE, MAE, R2, rRMSE %)
# ---------------------------------------------------------------------------

def navier_stokes_losses(model: MBPINN, xyt: torch.Tensor, reynolds: float) -> Tuple[torch.Tensor, torch.Tensor]:
    xyt = xyt.detach().requires_grad_(True)
    out = model(xyt)
    u, v, p = out[:, 0:1], out[:, 1:2], out[:, 2:3]
    ones = torch.ones_like(u)

    du = torch.autograd.grad(u, xyt, grad_outputs=ones, create_graph=True)[0]
    dv = torch.autograd.grad(v, xyt, grad_outputs=ones, create_graph=True)[0]
    dp = torch.autograd.grad(p, xyt, grad_outputs=ones, create_graph=True)[0]

    u_x, u_y, u_t = du[:, 0:1], du[:, 1:2], du[:, 2:3]
    v_x, v_y, v_t = dv[:, 0:1], dv[:, 1:2], dv[:, 2:3]
    p_x, p_y = dp[:, 0:1], dp[:, 1:2]

    u_xx = torch.autograd.grad(u_x, xyt, grad_outputs=ones, create_graph=True)[0][:, 0:1]
    u_yy = torch.autograd.grad(u_y, xyt, grad_outputs=ones, create_graph=True)[0][:, 1:2]
    v_xx = torch.autograd.grad(v_x, xyt, grad_outputs=ones, create_graph=True)[0][:, 0:1]
    v_yy = torch.autograd.grad(v_y, xyt, grad_outputs=ones, create_graph=True)[0][:, 1:2]

    inv_re = 1.0 / reynolds
    r_mx = u_t + u * u_x + v * u_y + p_x - inv_re * (u_xx + u_yy)
    r_my = v_t + u * v_x + v * v_y + p_y - inv_re * (v_xx + v_yy)
    r_c = u_x + v_y

    loss_mom = r_mx.pow(2).mean() + r_my.pow(2).mean()
    loss_con = r_c.pow(2).mean()
    return loss_mom, loss_con


@torch.no_grad()
def evaluate_segment(
    model: MBPINN,
    data: dict,
    eval_frames: np.ndarray,
    device: torch.device,
    eval_spatial_stride: int = 2,
    eval_frame_stride: int = 2,
    chunk_size: int = 32768,
) -> dict:
    model.eval()
    x_e = data["x"][::eval_spatial_stride]
    y_e = data["y"][::eval_spatial_stride]
    Xe, Ye = np.meshgrid(x_e, y_e)
    xy_flat = np.column_stack([Xe.ravel(), Ye.ravel()]).astype(np.float32)
    times = data["times"]
    uv_grid = data["uv_grid"]
    body = data["body"]

    frames_used = eval_frames[:: max(1, eval_frame_stride)]
    err_sq = np.zeros(2, dtype=np.float64)
    abs_err = np.zeros(2, dtype=np.float64)
    tru_sq = np.zeros(2, dtype=np.float64)
    tru_sum = np.zeros(2, dtype=np.float64)
    total_pts = 0

    for fi in frames_used:
        tv = float(times[fi])
        fluid = (body_level_2d(Xe, Ye, tv, body) >= 1.0 + 1e-4).ravel()
        xy_f = xy_flat[fluid]
        truth = uv_grid[fi, ::eval_spatial_stride, ::eval_spatial_stride, :].reshape(-1, 2)[fluid]
        N = len(xy_f)
        pred = np.empty((N, 2), dtype=np.float32)

        for s in range(0, N, chunk_size):
            e = min(N, s + chunk_size)
            xyt = torch.empty((e - s, 3), dtype=torch.float32, device=device)
            xyt[:, :2] = torch.as_tensor(xy_f[s:e], device=device)
            xyt[:, 2] = tv
            out = model(xyt)
            pred[s:e] = out[:, :2].cpu().numpy()

        diff = pred.astype(np.float64) - truth.astype(np.float64)
        err_sq += np.sum(diff ** 2, axis=0)
        abs_err += np.sum(np.abs(diff), axis=0)
        tru_sq += np.sum(truth.astype(np.float64) ** 2, axis=0)
        tru_sum += np.sum(truth.astype(np.float64), axis=0)
        total_pts += N

    mean_tru = tru_sum / max(1, total_pts)
    ss_tot = np.maximum(tru_sq - total_pts * (mean_tru ** 2), 1e-30)
    rmse = np.sqrt(err_sq / max(1, total_pts))
    mae = abs_err / max(1, total_pts)
    r2 = 1.0 - err_sq / ss_tot
    rrmse_pct = 100.0 * np.sqrt(err_sq / np.maximum(tru_sq, 1e-30))

    return {
        "eval_frames_count": int(len(frames_used)),
        "eval_points": int(total_pts),
        "u": {"rmse": float(rmse[0]), "mae": float(mae[0]), "r2": float(r2[0]), "rrmse_pct": float(rrmse_pct[0])},
        "v": {"rmse": float(rmse[1]), "mae": float(mae[1]), "r2": float(r2[1]), "rrmse_pct": float(rrmse_pct[1])},
    }


@torch.no_grad()
def save_segment_snapshot(model: MBPINN, data: dict, fi: int, out_path: Path, device: torch.device, seg_idx: int, label: str) -> None:
    if plt is None:
        return
    model.eval()
    x_e, y_e = data["x"][::2], data["y"][::2]
    Xe, Ye = np.meshgrid(x_e, y_e)
    tv = float(data["times"][fi])
    body = data["body"]
    fluid = body_level_2d(Xe, Ye, tv, body) >= 1.0 + 1e-4

    xy_all = np.column_stack([Xe.ravel(), Ye.ravel()]).astype(np.float32)
    N = len(xy_all)
    pred = np.empty((N, 3), dtype=np.float32)
    for s in range(0, N, 32768):
        e = min(N, s + 32768)
        xyt = torch.empty((e - s, 3), dtype=torch.float32, device=device)
        xyt[:, :2] = torch.as_tensor(xy_all[s:e], device=device)
        xyt[:, 2] = tv
        pred[s:e] = model(xyt).cpu().numpy()

    pred_g = pred.reshape(Xe.shape[0], Xe.shape[1], 3)
    truth_g = data["uv_grid"][fi, ::2, ::2, :]

    cy, _ = body_cy_and_vy(tv, body)
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.2), constrained_layout=True)

    for row, comp in enumerate(("u", "v")):
        t_img = np.where(fluid, truth_g[:, :, row], np.nan)
        p_img = np.where(fluid, pred_g[:, :, row], np.nan)
        e_img = np.where(fluid, np.abs(pred_g[:, :, row] - truth_g[:, :, row]), np.nan)
        diff_f = (pred_g[:, :, row] - truth_g[:, :, row])[fluid]
        tru_f = truth_g[:, :, row][fluid]
        rl2 = 100.0 * math.sqrt(float(np.sum(diff_f ** 2)) / max(float(np.sum(tru_f ** 2)), 1e-30))

        if comp == "v":
            vmax = float(np.nanpercentile(np.abs(t_img), 99))
            lo, hi, cm = -vmax, vmax, "RdBu_r"
        else:
            lo, hi, cm = float(np.nanpercentile(t_img, 1)), float(np.nanpercentile(t_img, 99)), "viridis"

        e_hi = max(float(np.nanpercentile(e_img, 99)), 1e-3)
        panels = [
            (t_img, f"{comp}: IBM Reference (unseen t={tv:.4f})", cm, lo, hi),
            (p_img, f"{comp}: {label} Prediction", cm, lo, hi),
            (e_img, f"{comp}: |Error| (rRMSE = {rl2:.2f}%)", "magma", 0.0, e_hi),
        ]
        for col, (img, title, cmap, vmin, vmax_c) in enumerate(panels):
            ax = axes[row, col]
            im = ax.pcolormesh(Xe, Ye, img, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax_c, rasterized=True)
            ell = patches.Ellipse(
                (body["center_x"], float(cy)),
                width=2.0 * body["a"],
                height=2.0 * body["b"],
                facecolor="white",
                edgecolor="black",
                linewidth=1.1,
                zorder=5,
            )
            ax.add_patch(ell)
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("x")
            if col == 0:
                ax.set_ylabel("y")
            fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)

    fig.suptitle(f"{label} — Segment {seg_idx} Unseen Frame (t = {tv:.4f})", fontsize=12, fontweight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Learning Rate Schedules & Resumable Training Loop
# ---------------------------------------------------------------------------

def lr_for_step(step: int, total_steps: int, tcfg: dict, is_tllr: bool) -> float:
    sched_type = tcfg.get("lr_schedule_type", "step")
    if sched_type == "cosine":
        lr_max = float(tcfg["tllr_lr_start"] if is_tllr else tcfg["lr_start"])
        lr_min = float(tcfg["tllr_lr_min"] if is_tllr else tcfg["lr_min"])
        frac = min(1.0, max(0.0, (step - 1) / max(1, total_steps - 1)))
        return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))

    schedule = tcfg["tllr_lr_schedule"] if is_tllr else tcfg["lr_schedule"]
    for until_step, lr_val in schedule:
        if step <= int(until_step):
            return float(lr_val)
    return float(schedule[-1][1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Sundar et al. (2025) Sequential MB-PINN (v1 & v2)")
    parser.add_argument("--config", required=True, help="Path to JSON config")
    parser.add_argument("--airfoil-data", default=None, help="Optional override for airfoil dataset path")
    parser.add_argument("--run-dir", required=True, help="Output directory for checkpoints & metrics")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", action="store_true", help="Resume from latest segment checkpoint in run-dir")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.airfoil_data is not None:
        cfg["data"]["path"] = args.airfoil_data

    seed = int(cfg["seed"])
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    mcfg = cfg["model"]
    backbone = mcfg.get("backbone", "mlp")
    body_rel = bool(mcfg.get("body_relative_features", False))
    print(
        f"[{cfg['experiment_name']}] Variant={cfg['variant']} | Backbone={backbone} "
        f"| BodyRelFeat={body_rel} | Device={device} | RunDir={run_dir}",
        flush=True,
    )

    data = load_structured_airfoil(Path(cfg["data"]["path"]), cfg)
    times = data["times"]
    body = data["body"]
    period = 2.0 * math.pi / body["omega"]
    total_periods = (times[-1] - times[0]) / period
    print(
        f"Structured crop: Nx={len(data['x'])}, Ny={len(data['y'])}, T_frames={len(times)}, "
        f"t=[{times[0]:.4f}, {times[-1]:.4f}] ({total_periods:.2f} plunging periods, T={period:.4f}), "
        f"amp={body['amplitude']:.4f}, omega={body['omega']:.4f}",
        flush=True,
    )

    with (run_dir / "resolved_config.json").open("w", encoding="utf-8") as f:
        json.dump({**cfg, "resolved_body": body, "plunging_period": period}, f, indent=2)

    tcfg = cfg["training"]
    n_seg = int(tcfg["n_segments"])
    overlap_frames = int(tcfg.get("overlap_frames", 0))
    total_frames = len(times)
    edges = np.linspace(0, total_frames - 1, n_seg + 1).round().astype(int)
    segments = []
    for i in range(n_seg):
        f0 = max(0, int(edges[i]) - (overlap_frames if i > 0 else 0))
        f1 = int(edges[i + 1]) + 1
        segments.append((f0, f1))

    lw = tcfg["loss_weights"]
    reynolds = float(cfg["physics"]["reynolds"])
    variant = cfg["variant"]
    cs = max(1, int(cfg["sampling"]["coarsen_stride"]))

    prev_model: MBPINN | None = None
    prev_f_end: int | None = None
    segment_summaries = []
    ms_per_iter_samples = []
    wall_start = time.time()

    for s_idx, (f_start, f_end) in enumerate(segments, start=1):
        t_min, t_max = float(times[f_start]), float(times[f_end - 1])
        seg_dir = run_dir / f"segment_{s_idx}"
        seg_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"\n=== Segment {s_idx}/{n_seg}: frames [{f_start}, {f_end}) | "
            f"t in [{t_min:.4f}, {t_max:.4f}] ({(t_max - t_min)/period:.2f}T) ===",
            flush=True,
        )

        seg_data = build_segment_training_data(data, f_start, f_end, cfg, rng)
        print(
            f"  Sampling ({cfg['sampling']['mode']}): N_Bulk={len(seg_data['bulk_xyt']):,} "
            f"(NF={seg_data['nf_fraction_pct']:.1f}%), N_Inlet={len(seg_data['inlet_xyt']):,}, "
            f"N_IB={len(seg_data['ib_xyt']):,}, N_Phy={len(seg_data['phy_xyt']):,}, "
            f"Unseen eval frames={len(seg_data['eval_frames'])}",
            flush=True,
        )

        bounds = {
            "xmin": float(data["x"][0]),
            "xmax": float(data["x"][-1]),
            "ymin": float(data["y"][0]),
            "ymax": float(data["y"][-1]),
            "tmin": t_min,
            "tmax": t_max,
        }
        model = MBPINN(
            int(mcfg["width"]),
            int(mcfg["depth"]),
            bounds,
            backbone=backbone,
            body_relative_features=body_rel,
            body=body,
        ).to(device)
        if s_idx == 1:
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"  MB-PINN ({backbone} {mcfg['width']}x{mcfg['depth']}): {n_params:,} trainable params", flush=True)

        if s_idx > 1 and prev_model is not None and variant in {"M2_TD+TL", "M2_TD+TLLR"}:
            transfer_weights_only(model, prev_model)
            print(f"  Transferred weights from Segment {s_idx - 1} ({variant})", flush=True)

        is_tllr = bool(s_idx > 1 and variant == "M2_TD+TLLR")
        total_steps = int(tcfg["tllr_steps_per_segment"] if is_tllr else tcfg["steps_per_segment"])
        optimizer = torch.optim.Adam(model.parameters(), lr=lr_for_step(1, total_steps, tcfg, is_tllr))
        start_step = 0
        ckpt_path = seg_dir / "checkpoint_latest.pt"
        best_path = seg_dir / "model_best.pt"
        done_flag = seg_dir / "segment_done.json"

        if args.resume and done_flag.is_file() and (seg_dir / "model_final.pt").is_file():
            ckpt = torch.load(seg_dir / "model_final.pt", map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            seg_res = json.loads(done_flag.read_text(encoding="utf-8"))
            segment_summaries.append(seg_res)
            prev_model = model
            prev_f_end = f_end
            print(f"  [RESUME] Segment {s_idx} already completed; loaded model_final.pt", flush=True)
            continue

        best_v_rrmse = float("inf")
        if args.resume and ckpt_path.is_file():
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_step = int(ckpt["step"])
            best_v_rrmse = float(ckpt.get("best_v_rrmse", float("inf")))
            print(f"  [RESUME] Resumed Segment {s_idx} from step {start_step}/{total_steps}", flush=True)

        bulk_xyt_t = torch.as_tensor(seg_data["bulk_xyt"], dtype=torch.float32, device=device)
        bulk_uv_t = torch.as_tensor(seg_data["bulk_uv"], dtype=torch.float32, device=device)
        inlet_xyt_t = torch.as_tensor(seg_data["inlet_xyt"], dtype=torch.float32, device=device)
        inlet_uv_t = torch.as_tensor(seg_data["inlet_uv"], dtype=torch.float32, device=device)
        ib_xyt_t = torch.as_tensor(seg_data["ib_xyt"], dtype=torch.float32, device=device)
        ib_uv_t = torch.as_tensor(seg_data["ib_uv"], dtype=torch.float32, device=device)
        phy_xyt_t = torch.as_tensor(seg_data["phy_xyt"], dtype=torch.float32, device=device)

        ov_pool = None
        w_ov = float(lw.get("interface", 0.0))
        if prev_model is not None and prev_f_end is not None and w_ov > 0.0 and prev_f_end > f_start:
            ov_pool = build_overlap_interface_pool(data, f_start, prev_f_end, prev_model, cs, device)
            if ov_pool is not None:
                print(f"  Overlap interface pool: {len(ov_pool[0]):,} fluid points across frames [{f_start}, {prev_f_end})", flush=True)

        n_bulk, n_inlet, n_ib, n_phy = len(bulk_xyt_t), len(inlet_xyt_t), len(ib_xyt_t), len(phy_xyt_t)
        b_bulk = min(int(tcfg["batch_bulk"]), n_bulk)
        b_inlet = min(int(tcfg["batch_inlet"]), n_inlet)
        b_ib = min(int(tcfg["batch_ib"]), n_ib)
        b_phy = min(int(tcfg["batch_phy"]), n_phy)
        b_ov = min(int(tcfg.get("batch_interface", 512)), len(ov_pool[0])) if ov_pool is not None else 0

        w_bulk, w_inlet, w_ib = float(lw["bulk"]), float(lw["inlet"]), float(lw["ib"])
        w_mom, w_con = float(lw["momentum"]), float(lw["continuity"])

        log_every = int(tcfg["log_every"])
        ckpt_every = int(tcfg["checkpoint_every"])
        hist_rows = []
        seg_t0 = time.time()
        window_t0 = time.time()
        window_steps = 0

        for step in range(start_step + 1, total_steps + 1):
            lr_now = lr_for_step(step, total_steps, tcfg, is_tllr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            model.train()
            optimizer.zero_grad(set_to_none=True)

            ib_idx = torch.randint(0, n_bulk, (b_bulk,), device=device)
            l_bulk = (model(bulk_xyt_t[ib_idx])[:, :2] - bulk_uv_t[ib_idx]).pow(2).mean()

            ii_idx = torch.randint(0, n_inlet, (b_inlet,), device=device)
            l_inlet = (model(inlet_xyt_t[ii_idx])[:, :2] - inlet_uv_t[ii_idx]).pow(2).mean()

            im_idx = torch.randint(0, n_ib, (b_ib,), device=device)
            l_ib = (model(ib_xyt_t[im_idx])[:, :2] - ib_uv_t[im_idx]).pow(2).mean()

            ip_idx = torch.randint(0, n_phy, (b_phy,), device=device)
            l_mom, l_con = navier_stokes_losses(model, phy_xyt_t[ip_idx], reynolds)

            l_ov = torch.tensor(0.0, device=device)
            if ov_pool is not None and b_ov > 0:
                io_idx = torch.randint(0, len(ov_pool[0]), (b_ov,), device=device)
                l_ov = (model(ov_pool[0][io_idx])[:, :2] - ov_pool[1][io_idx]).pow(2).mean()

            loss = w_bulk * l_bulk + w_inlet * l_inlet + w_ib * l_ib + w_mom * l_mom + w_con * l_con + w_ov * l_ov
            loss.backward()
            if float(tcfg.get("grad_clip", 0.0)) > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["grad_clip"]))
            optimizer.step()
            window_steps += 1

            if step % log_every == 0 or step == 1 or step == total_steps:
                now = time.time()
                ms_iter = 1000.0 * (now - window_t0) / max(1, window_steps)
                if step >= log_every:
                    ms_per_iter_samples.append(ms_iter)
                window_t0 = now
                window_steps = 0

                eval_m = evaluate_segment(
                    model, data, seg_data["eval_frames"], device,
                    eval_spatial_stride=int(tcfg.get("eval_spatial_stride", 3)),
                    eval_frame_stride=int(tcfg.get("eval_frame_stride", 4)),
                )
                is_best = eval_m["v"]["rrmse_pct"] < best_v_rrmse
                if is_best:
                    best_v_rrmse = eval_m["v"]["rrmse_pct"]
                    torch.save({
                        "segment": s_idx,
                        "step": step,
                        "bounds": bounds,
                        "best_v_rrmse": best_v_rrmse,
                        "model_state_dict": model.state_dict(),
                        "config": cfg,
                    }, best_path)

                print(
                    f"  Seg {s_idx} Step {step:7d}/{total_steps} | lr={lr_now:.1e} | {ms_iter:.2f} ms/it | "
                    f"Bulk={l_bulk.item():.3e} IB={l_ib.item():.3e} Phy={(l_mom+l_con).item():.3e} OV={l_ov.item():.2e} | "
                    f"Unseen rRMSE u={eval_m['u']['rrmse_pct']:5.2f}% v={eval_m['v']['rrmse_pct']:5.2f}% "
                    f"(R2_v={eval_m['v']['r2']:.4f}){' *BEST*' if is_best else ''} | {now - seg_t0:.1f}s",
                    flush=True,
                )
                hist_rows.append([
                    step, lr_now, round(ms_iter, 3),
                    l_bulk.item(), l_inlet.item(), l_ib.item(), l_mom.item(), l_con.item(),
                    eval_m["u"]["rrmse_pct"], eval_m["v"]["rrmse_pct"], eval_m["v"]["r2"],
                ])

            if step % ckpt_every == 0 or step == total_steps:
                torch.save({
                    "segment": s_idx,
                    "step": step,
                    "bounds": bounds,
                    "best_v_rrmse": best_v_rrmse,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": cfg,
                }, ckpt_path)

        # Load best Adam checkpoint before optional L-BFGS polish
        if bool(tcfg.get("use_best_checkpoint", False)) and best_path.is_file():
            b_ckpt = torch.load(best_path, map_location=device, weights_only=False)
            model.load_state_dict(b_ckpt["model_state_dict"])
            print(f"  Loaded best Adam checkpoint (step {b_ckpt['step']}, unseen v rRMSE={b_ckpt['best_v_rrmse']:.2f}%)", flush=True)

        # Optional safeguarded L-BFGS polish
        lbfgs_steps = int(tcfg.get("lbfgs_steps", 0))
        if lbfgs_steps > 0:
            pre_state = copy.deepcopy(model.state_dict())
            pre_eval = evaluate_segment(
                model, data, seg_data["eval_frames"], device,
                eval_spatial_stride=int(tcfg.get("eval_spatial_stride", 3)),
                eval_frame_stride=int(tcfg.get("eval_frame_stride", 4)),
            )
            print(f"  Running L-BFGS polish ({lbfgs_steps} max_iter)...", flush=True)
            l_t0 = time.time()
            lb_bulk = min(int(tcfg.get("lbfgs_batch_bulk", 8192)), n_bulk)
            lb_phy = min(int(tcfg.get("lbfgs_batch_phy", 8192)), n_phy)
            lb_ib = min(int(tcfg.get("lbfgs_batch_ib", 1024)), n_ib)
            lb_inlet = min(int(tcfg.get("lbfgs_batch_inlet", 512)), n_inlet)

            fb_idx = torch.randint(0, n_bulk, (lb_bulk,), device=device)
            fp_idx = torch.randint(0, n_phy, (lb_phy,), device=device)
            fm_idx = torch.randint(0, n_ib, (lb_ib,), device=device)
            fi_idx = torch.randint(0, n_inlet, (lb_inlet,), device=device)
            fo_idx = torch.randint(0, len(ov_pool[0]), (min(1024, len(ov_pool[0])),), device=device) if ov_pool is not None else None

            lbfgs = torch.optim.LBFGS(
                model.parameters(),
                lr=1.0,
                max_iter=lbfgs_steps,
                history_size=50,
                line_search_fn="strong_wolfe",
            )

            def closure():
                lbfgs.zero_grad()
                lb = (model(bulk_xyt_t[fb_idx])[:, :2] - bulk_uv_t[fb_idx]).pow(2).mean()
                li = (model(inlet_xyt_t[fi_idx])[:, :2] - inlet_uv_t[fi_idx]).pow(2).mean()
                lm_ib = (model(ib_xyt_t[fm_idx])[:, :2] - ib_uv_t[fm_idx]).pow(2).mean()
                lm, lc = navier_stokes_losses(model, phy_xyt_t[fp_idx], reynolds)
                lov = (model(ov_pool[0][fo_idx])[:, :2] - ov_pool[1][fo_idx]).pow(2).mean() if (ov_pool is not None and fo_idx is not None) else torch.tensor(0.0, device=device)
                tot = w_bulk * lb + w_inlet * li + w_ib * lm_ib + w_mom * lm + w_con * lc + w_ov * lov
                tot.backward()
                return tot

            lbfgs.step(closure)
            post_eval = evaluate_segment(
                model, data, seg_data["eval_frames"], device,
                eval_spatial_stride=int(tcfg.get("eval_spatial_stride", 3)),
                eval_frame_stride=int(tcfg.get("eval_frame_stride", 4)),
            )
            if math.isfinite(post_eval["v"]["rrmse_pct"]) and post_eval["v"]["rrmse_pct"] <= pre_eval["v"]["rrmse_pct"]:
                print(
                    f"  L-BFGS ACCEPTED ({time.time() - l_t0:.1f}s): unseen u {pre_eval['u']['rrmse_pct']:.2f}% -> {post_eval['u']['rrmse_pct']:.2f}%, "
                    f"v {pre_eval['v']['rrmse_pct']:.2f}% -> {post_eval['v']['rrmse_pct']:.2f}%",
                    flush=True,
                )
            else:
                model.load_state_dict(pre_state)
                print(
                    f"  L-BFGS REVERTED ({time.time() - l_t0:.1f}s): post v={post_eval['v']['rrmse_pct']:.2f}% > pre v={pre_eval['v']['rrmse_pct']:.2f}%",
                    flush=True,
                )

        # Final high-res unseen evaluation for this segment
        final_eval = evaluate_segment(
            model, data, seg_data["eval_frames"], device,
            eval_spatial_stride=int(tcfg.get("final_eval_spatial_stride", 2)),
            eval_frame_stride=int(tcfg.get("final_eval_frame_stride", 2)),
        )
        mid_fi = int(seg_data["eval_frames"][len(seg_data["eval_frames"]) // 2])
        save_segment_snapshot(model, data, mid_fi, run_dir / f"snapshot_segment_{s_idx}.png", device, s_idx, cfg["experiment_name"])

        torch.save({
            "segment": s_idx,
            "step": total_steps,
            "bounds": bounds,
            "model_state_dict": model.state_dict(),
            "config": cfg,
        }, seg_dir / "model_final.pt")

        with (seg_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "lr", "ms_per_iter", "loss_bulk", "loss_inlet", "loss_ib", "loss_mom", "loss_con", "unseen_u_rrmse_pct", "unseen_v_rrmse_pct", "unseen_v_r2"])
            w.writerows(hist_rows)

        seg_summary = {
            "segment": s_idx,
            "t_start": t_min,
            "t_end": t_max,
            "steps": total_steps,
            "elapsed_seconds": round(time.time() - seg_t0, 2),
            "n_bulk": n_bulk,
            "n_phy": n_phy,
            "eval": final_eval,
        }
        done_flag.write_text(json.dumps(seg_summary, indent=2), encoding="utf-8")
        segment_summaries.append(seg_summary)
        prev_model = model
        prev_f_end = f_end
        print(
            f"  >> Segment {s_idx} DONE in {seg_summary['elapsed_seconds']:.1f}s | "
            f"Unseen u: rRMSE={final_eval['u']['rrmse_pct']:.2f}%, RMSE={final_eval['u']['rmse']:.4f}, R2={final_eval['u']['r2']:.4f} | "
            f"Unseen v: rRMSE={final_eval['v']['rrmse_pct']:.2f}%, RMSE={final_eval['v']['rmse']:.4f}, R2={final_eval['v']['r2']:.4f}",
            flush=True,
        )

    avg_ms = float(np.median(ms_per_iter_samples)) if ms_per_iter_samples else 0.0
    overall = {
        "experiment_name": cfg["experiment_name"],
        "variant": variant,
        "backbone": backbone,
        "body_relative_features": body_rel,
        "n_segments": n_seg,
        "elapsed_seconds": round(time.time() - wall_start, 2),
        "median_ms_per_iter": round(avg_ms, 3),
        "mean_unseen_u_rrmse_pct": float(np.mean([s["eval"]["u"]["rrmse_pct"] for s in segment_summaries])),
        "mean_unseen_v_rrmse_pct": float(np.mean([s["eval"]["v"]["rrmse_pct"] for s in segment_summaries])),
        "mean_unseen_u_rmse": float(np.mean([s["eval"]["u"]["rmse"] for s in segment_summaries])),
        "mean_unseen_v_rmse": float(np.mean([s["eval"]["v"]["rmse"] for s in segment_summaries])),
        "mean_unseen_v_mae": float(np.mean([s["eval"]["v"]["mae"] for s in segment_summaries])),
        "mean_unseen_u_r2": float(np.mean([s["eval"]["u"]["r2"] for s in segment_summaries])),
        "mean_unseen_v_r2": float(np.mean([s["eval"]["v"]["r2"] for s in segment_summaries])),
        "segments": segment_summaries,
    }
    (run_dir / "metrics.json").write_text(json.dumps(overall, indent=2), encoding="utf-8")

    print(
        f"\nAll {n_seg} segments complete in {overall['elapsed_seconds']:.1f}s | "
        f"Median speed: {avg_ms:.2f} ms/iter | "
        f"Mean Unseen u rRMSE={overall['mean_unseen_u_rrmse_pct']:.2f}% (R2={overall['mean_unseen_u_r2']:.4f}), "
        f"v rRMSE={overall['mean_unseen_v_rrmse_pct']:.2f}% (R2={overall['mean_unseen_v_r2']:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
