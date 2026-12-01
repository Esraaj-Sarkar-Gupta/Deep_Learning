#!/usr/bin/env python3
"""
SOTA Physics-Informed Neural Network (PhysicsFormer-SDF) for Unsteady Plunging-Airfoil
(or Stationary Cylinder) CFD Reconstruction from Spatio-Temporally Sparse Velocity Data.

Adapted for Plaksha HPC (pure NumPy + PyTorch, no SciPy required) and the proprietary
plunging-airfoil dataset (`300_1pt0/Spatial_files_with_body/AllinOne*.dat`):
  1. PhysicsFormer (arXiv:2601.03613) & PINNsFormer (ICLR 2024):
     Spatio-temporal pseudo-sequence Transformer with WaveAct (sin + cos) activations
     and explicit matmul multi-head attention (safe for 2nd-order autograd on CUDA).
  2. Differentiable Moving-Body Hard Boundary Constraint / SDF-PINN:
     Computes analytical time-dependent wall distance phi(x, y, t) inside forward()
     so autograd differentiates through phi(x, y, t) and enforces exact moving-wall
     no-slip u = 0, v = v_wall(t) identically on phi = 0.
  3. Sequential Learning with Overlap Continuity (Sundar et al., arXiv:2503.15679):
     Splits long unsteady horizons into overlapping temporal windows with parameter
     transfer (preserving each window's time normalization) and interface consistency loss.
  4. Causal PDE Weighting & Re Curriculum (Wang et al., 2022; Krishnapriyan et al., 2021):
     Respects forward temporal causality and anneals viscosity from Re_start to Re_target.

Usage:
  python sota_airfoil_pinn/train.py --config sota_airfoil_pinn/configs/fast_debug.json --verify-only
  python sota_airfoil_pinn/train.py --config sota_airfoil_pinn/configs/fast_debug.json --run-dir sota_airfoil_pinn/runs/debug
  python sota_airfoil_pinn/train.py --config sota_airfoil_pinn/configs/sota_airfoil.json --run-dir sota_airfoil_pinn/runs/sota_airfoil
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


FILE_RE = re.compile(r"AllinOne(\d+)\.dat$")


# ---------------------------------------------------------------------------
# 1. Activation & Geometry Modules (PhysicsFormer + Moving-Body SDF)
# ---------------------------------------------------------------------------

class WaveAct(nn.Module):
    """Learnable sinusoidal-cosine activation from PINNsFormer / PhysicsFormer."""

    def __init__(self) -> None:
        super().__init__()
        self.w1 = nn.Parameter(torch.ones(1))
        self.w2 = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w1 * torch.sin(x) + self.w2 * torch.cos(x)


class FourierFeatureEncoding(nn.Module):
    """Multi-scale random Fourier feature embedding to overcome spectral bias."""

    def __init__(self, in_dim: int, num_features: int, scale: float = 2.0) -> None:
        super().__init__()
        if num_features <= 0:
            self.register_buffer("B", torch.empty(0))
            self.out_dim = in_dim
        else:
            B = torch.randn(in_dim, num_features) * scale
            self.register_buffer("B", B)
            self.out_dim = in_dim + 2 * num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.B.numel() == 0:
            return x
        proj = 2.0 * math.pi * (x @ self.B)
        return torch.cat([x, torch.sin(proj), torch.cos(proj)], dim=-1)


class ExplicitMultiheadSelfAttention(nn.Module):
    """
    Explicit scaled dot-product multi-head self-attention using standard matmul + softmax.
    Avoids PyTorch 2.x Flash/Memory-Efficient SDPA kernels that do not support 2nd-order
    autograd (create_graph=True) required for Navier-Stokes Laplacian terms on CUDA.
    """

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        qkv = self.qkv(x).reshape(B, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # [B, S, H, Dh]
        q = q.transpose(1, 2)  # [B, H, S, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, S, S]
        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, v)  # [B, H, S, Dh]
        out = out.transpose(1, 2).reshape(B, S, D)
        return self.out_proj(out)


class PhysicsFormerBlock(nn.Module):
    """Streamlined Pre-Norm Transformer encoder block for pseudo-time sequences."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = ExplicitMultiheadSelfAttention(d_model=d_model, n_heads=n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            WaveAct(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h)
        x = x + self.ffn(self.norm2(x))
        return x


class AirfoilPhysicsFormerSDF(nn.Module):
    """
    Generalized geometry-aware PINN for plunging airfoil or stationary cylinder flow.
    Inputs: (x, y, t). Computes exact differentiable wall distance phi(x, y, t) and
    wall velocity (0, v_wall(t)) internally so autograd includes d(phi)/dx, d(phi)/dy,
    and d(phi)/dt in Navier-Stokes residuals.
    Outputs: (u, v, p) with hard moving-wall no-slip enforcement on phi = 0.
    """

    def __init__(self, cfg: dict, norm_stats: dict, body_meta: dict) -> None:
        super().__init__()
        mcfg = cfg["model"]
        pcfg = cfg["physics"]

        self.arch = mcfg["architecture"]
        self.d_model = int(mcfg["d_model"])
        self.seq_len = int(mcfg["seq_len"])
        self.seq_dt = float(mcfg["seq_dt"])
        self.hard_noslip = bool(mcfg["hard_noslip"])
        self.delta = float(pcfg["boundary_layer_delta"])

        # Normalization buffers
        self.register_buffer("xy_mean", torch.tensor(norm_stats["xy_mean"], dtype=torch.float32))
        self.register_buffer("xy_std", torch.tensor(norm_stats["xy_std"], dtype=torch.float32))
        self.register_buffer("t_center", torch.tensor(norm_stats["t_center"], dtype=torch.float32))
        self.register_buffer("t_scale", torch.tensor(norm_stats["t_scale"], dtype=torch.float32))
        self.register_buffer("phi_scale", torch.tensor(norm_stats["phi_scale"], dtype=torch.float32))

        # Analytical ellipse / plunging airfoil body metadata buffers
        self.register_buffer("body_cx", torch.tensor(float(body_meta["center_x"]), dtype=torch.float32))
        self.register_buffer("body_cy0", torch.tensor(float(body_meta["center_y"]), dtype=torch.float32))
        self.register_buffer("body_a", torch.tensor(float(body_meta["a"]), dtype=torch.float32))
        self.register_buffer("body_b", torch.tensor(float(body_meta["b"]), dtype=torch.float32))
        self.register_buffer("body_amp", torch.tensor(float(body_meta["amplitude"]), dtype=torch.float32))
        self.register_buffer("body_omega", torch.tensor(float(body_meta["omega"]), dtype=torch.float32))
        self.register_buffer("body_phase", torch.tensor(float(body_meta["phase"]), dtype=torch.float32))

        if self.seq_len > 1:
            offsets = torch.linspace(
                -0.5 * (self.seq_len - 1) * self.seq_dt,
                0.5 * (self.seq_len - 1) * self.seq_dt,
                self.seq_len,
            )
        else:
            offsets = torch.zeros(1)
        self.register_buffer("time_offsets", offsets)

        # 5 normalized inputs: (x_norm, y_norm, t_norm, phi_norm, v_wall_seq)
        self.fourier = FourierFeatureEncoding(
            in_dim=5,
            num_features=int(mcfg["fourier_features"]),
            scale=float(mcfg["fourier_scale"]),
        )
        self.in_proj = nn.Sequential(
            nn.Linear(self.fourier.out_dim, self.d_model),
            WaveAct(),
        )

        if self.arch == "physicsformer_sdf" and self.seq_len > 1:
            self.blocks = nn.ModuleList(
                [
                    PhysicsFormerBlock(
                        d_model=self.d_model,
                        n_heads=int(mcfg["n_heads"]),
                        d_ff=int(mcfg["d_ff"]),
                    )
                    for _ in range(int(mcfg["n_layers"]))
                ]
            )
        else:
            layers = []
            for _ in range(int(mcfg["n_layers"])):
                layers.extend([nn.Linear(self.d_model, self.d_model), WaveAct()])
            self.blocks = nn.Sequential(*layers)

        self.head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            WaveAct(),
            nn.Linear(self.d_model, 3),  # raw (u_tilde, v_tilde, p)
        )

    def body_sdf_and_vy(
        self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable signed distance approximation to moving ellipse and its vertical velocity."""
        cy = self.body_cy0 + self.body_amp * torch.sin(self.body_omega * t + self.body_phase)
        v_wall = self.body_amp * self.body_omega * torch.cos(self.body_omega * t + self.body_phase)
        dx = x - self.body_cx
        dy = y - cy
        implicit = torch.sqrt((dx / self.body_a) ** 2 + (dy / self.body_b) ** 2 + 1e-12)
        phi = (implicit - 1.0) * torch.minimum(self.body_a, self.body_b)
        return phi, v_wall

    def forward(
        self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Build pseudo-sequence [B, S] around query time t
        t_seq = t + self.time_offsets.view(1, -1)  # [B, S]
        S = t_seq.shape[1]

        x_seq = x.expand(-1, S)
        y_seq = y.expand(-1, S)
        phi_seq, v_wall_seq = self.body_sdf_and_vy(x_seq, y_seq, t_seq)

        x_norm = (x_seq - self.xy_mean[0]) / self.xy_std[0]
        y_norm = (y_seq - self.xy_mean[1]) / self.xy_std[1]
        t_norm = (t_seq - self.t_center) / self.t_scale
        phi_norm = phi_seq / self.phi_scale

        inp = torch.stack([x_norm, y_norm, t_norm, phi_norm, v_wall_seq], dim=-1)  # [B, S, 5]
        h = self.in_proj(self.fourier(inp))

        if isinstance(self.blocks, nn.ModuleList):
            for blk in self.blocks:
                h = blk(h)
            center_idx = S // 2
            h_center = h[:, center_idx, :]
        else:
            h_center = self.blocks(h[:, 0, :])

        raw = self.head(h_center)
        u_raw, v_raw, p = raw[:, 0:1], raw[:, 1:2], raw[:, 2:3]

        if self.hard_noslip:
            phi_0, v_wall_0 = self.body_sdf_and_vy(x, y, t)
            # Smooth wall-damping factor: vanishes identically on phi = 0
            wall_factor = 1.0 - torch.exp(-torch.clamp(phi_0, min=0.0) / self.delta)
            u = wall_factor * u_raw
            v = v_wall_0 + wall_factor * (v_raw - v_wall_0)
        else:
            u, v = u_raw, v_raw

        return u, v, p


# ---------------------------------------------------------------------------
# 2. Data Loading (Airfoil AllinOne*.dat, Cylinder .npz, or Synthetic Smoke)
# ---------------------------------------------------------------------------

def fit_sinusoidal_motion(times: np.ndarray, center_y: np.ndarray, omega: float) -> Tuple[float, float, float]:
    if len(times) < 3 or omega == 0.0:
        return float(np.mean(center_y)), 0.0, 0.0
    design = np.column_stack((np.ones_like(times), np.sin(omega * times), np.cos(omega * times)))
    intercept, sine, cosine = np.linalg.lstsq(design, center_y, rcond=None)[0]
    amplitude = float(math.hypot(sine, cosine))
    phase = float(math.atan2(cosine, sine))
    return float(intercept), amplitude, phase


def locate_airfoil_files(path: Path) -> Tuple[Path, bool]:
    """Locate Spatial_files_with_body or Spatial_files, including one nested level (e.g. 300_1pt0/300_1pt0)."""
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
    raise FileNotFoundError(
        f"Could not find Spatial_files_with_body or Spatial_files under {path}."
    )


def analytical_body_sdf_np(xy: np.ndarray, times: np.ndarray | float, body_meta: dict) -> np.ndarray:
    """Compute analytical signed distance phi(x, y, t) using NumPy (no SciPy needed)."""
    x = xy[..., 0]
    y = xy[..., 1]
    t = np.asarray(times, dtype=np.float64)
    cy = body_meta["center_y"] + body_meta["amplitude"] * np.sin(body_meta["omega"] * t + body_meta["phase"])
    dx = x - body_meta["center_x"]
    dy = y - cy
    implicit = np.sqrt((dx / body_meta["a"]) ** 2 + (dy / body_meta["b"]) ** 2 + 1e-12)
    return (implicit - 1.0) * min(body_meta["a"], body_meta["b"])


def generate_synthetic_airfoil(n_nodes: int, n_frames: int, t0: float, dt: float, body_meta: dict, dom: dict) -> dict:
    """Pure-NumPy synthetic plunging-airfoil flow for local/CPU smoke testing."""
    rng = np.random.default_rng(42)
    fx = rng.uniform(dom["xmin"], dom["xmax"], size=n_nodes).astype(np.float32)
    fy = rng.uniform(dom["ymin"], dom["ymax"], size=n_nodes).astype(np.float32)
    xy = np.column_stack([fx, fy])
    times = t0 + dt * np.arange(n_frames, dtype=np.float64)
    uv = np.zeros((n_frames, n_nodes, 2), dtype=np.float32)

    for fi, tv in enumerate(times):
        phi = analytical_body_sdf_np(xy, tv, body_meta)
        v_wall = body_meta["amplitude"] * body_meta["omega"] * math.cos(body_meta["omega"] * tv + body_meta["phase"])
        wall_mask = 1.0 - np.exp(-np.maximum(phi, 0.0) / 0.05)
        wake = np.exp(-0.35 * np.maximum(xy[:, 0] - 0.5, 0.0)) * np.exp(-1.2 * xy[:, 1] ** 2)
        phase = 2.0 * np.pi * (0.22 * tv - 0.35 * xy[:, 0])
        u_field = wall_mask * (1.0 - 0.45 * wake * (1.0 + 0.3 * np.cos(phase)))
        v_field = v_wall + wall_mask * (0.35 * wake * np.sin(phase) - v_wall)
        uv[fi, :, 0] = u_field
        uv[fi, :, 1] = v_field

    return {"xy": xy, "uv": uv, "times": times, "body_meta": body_meta}


def load_cfd_dataset(cfg: dict, path_override: str | None = None) -> dict:
    """
    Loads one of:
      - 'airfoil_dir': proprietary_data/300_1pt0[/300_1pt0]/Spatial_files_with_body/AllinOne*.dat
      - 'npz': cylinder_crop.npz (supports 'fields' or 'uv' arrays)
      - 'synthetic': pure-NumPy synthetic plunging airfoil for quick smoke tests
    """
    dcfg = cfg["data"]
    fmt = dcfg.get("format", "airfoil_dir")
    dom = dcfg["domain"]

    body_meta = {
        "center_x": float(dcfg.get("body_center_x", 0.0)),
        "center_y": float(dcfg.get("body_center_y", 0.0)),
        "a": float(dcfg.get("body_a", 0.5)),
        "b": float(dcfg.get("body_b", 0.0625)),
        "amplitude": float(dcfg.get("body_amplitude", 0.25)),
        "omega": float(dcfg.get("body_omega", 4.0)),
        "phase": float(dcfg.get("body_phase", 0.0)),
    }

    if fmt == "synthetic":
        return generate_synthetic_airfoil(
            int(dcfg.get("n_nodes", 4000)),
            int(dcfg.get("n_frames", 40)),
            float(dcfg.get("t0", 36.0)),
            float(dcfg.get("dt", 0.05)),
            body_meta,
            dom,
        )

    path = Path(path_override) if path_override else Path(dcfg["path"])
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Pass --airfoil-data /path/to/300_1pt0 or check config."
        )

    if fmt == "npz" or path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as raw:
            xy_all = np.asarray(raw["xy"], dtype=np.float32)
            times = np.asarray(raw["times"], dtype=np.float64)
            if "uv" in raw:
                uv_all = np.asarray(raw["uv"], dtype=np.float32)
            elif "fields" in raw:
                uv_all = np.asarray(raw["fields"][:, :, :2], dtype=np.float32)
            else:
                raise ValueError(f"{path} must contain 'uv' or 'fields' array")
        mask = (
            (xy_all[:, 0] >= dom["xmin"]) & (xy_all[:, 0] <= dom["xmax"])
            & (xy_all[:, 1] >= dom["ymin"]) & (xy_all[:, 1] <= dom["ymax"])
        )
        return {
            "xy": np.ascontiguousarray(xy_all[mask], dtype=np.float32),
            "uv": np.ascontiguousarray(uv_all[:, mask, :], dtype=np.float32),
            "times": times,
            "body_meta": body_meta,
        }

    # Default: plunging-airfoil directory with AllinOne*.dat files
    data_dir, has_body_columns = locate_airfoil_files(path)
    files = sorted(
        (p for p in data_dir.glob("AllinOne*.dat") if FILE_RE.fullmatch(p.name)),
        key=lambda p: int(FILE_RE.fullmatch(p.name).group(1)),
    )
    if not files:
        raise FileNotFoundError(f"No AllinOne*.dat snapshots found in {data_dir}")

    dt = float(dcfg.get("dt", 0.0002))
    times = np.asarray([int(FILE_RE.fullmatch(p.name).group(1)) * dt for p in files], dtype=np.float64)

    xy: np.ndarray | None = None
    uv: np.ndarray | None = None
    crop_mask: np.ndarray | None = None
    body_centers = []

    for index, file_path in enumerate(files):
        cols = (0, 1, 2, 3, 4, 5) if has_body_columns else (0, 1, 2, 3)
        values = np.loadtxt(file_path, skiprows=1, usecols=cols, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != len(cols):
            raise ValueError(f"Unexpected columns in {file_path}: {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite values in {file_path}")
        coords = values[:, :2]
        if xy is None:
            crop_mask = (
                (coords[:, 0] >= dom["xmin"]) & (coords[:, 0] <= dom["xmax"])
                & (coords[:, 1] >= dom["ymin"]) & (coords[:, 1] <= dom["ymax"])
            )
            if not crop_mask.any():
                raise ValueError(f"Domain crop {dom} selects no nodes in {file_path}")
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
    if has_body_columns:
        centers = np.asarray(body_centers, dtype=np.float64)
        body_meta["center_x"] = float(np.median(centers[:, 0]))
        cy0, amp, phase = fit_sinusoidal_motion(times, centers[:, 1], body_meta["omega"])
        body_meta["center_y"] = cy0
        body_meta["amplitude"] = amp
        body_meta["phase"] = phase

    return {"xy": xy, "uv": uv, "times": times, "body_meta": body_meta}


def select_stratified_sensors(
    xy: np.ndarray, domain: dict, n_sensors: int, bin_size: float, seed: int
) -> np.ndarray:
    """Balanced spatial binning across the airfoil crop."""
    rng = np.random.default_rng(seed)
    bx = np.floor((xy[:, 0] - domain["xmin"]) / bin_size).astype(int)
    by = np.floor((xy[:, 1] - domain["ymin"]) / bin_size).astype(int)
    bins: Dict[Tuple[int, int], list] = {}
    for i, key in enumerate(zip(bx, by)):
        bins.setdefault(key, []).append(i)

    keys = list(bins.keys())
    rng.shuffle(keys)
    nodes_by_bin = {k: rng.permutation(bins[k]).tolist() for k in keys}

    selected = []
    round_id = 0
    while len(selected) < n_sensors:
        added = 0
        for k in keys:
            if round_id < len(nodes_by_bin[k]):
                selected.append(nodes_by_bin[k][round_id])
                added += 1
                if len(selected) == n_sensors:
                    break
        if added == 0:
            raise ValueError(f"Requested {n_sensors} sensors but only {len(selected)} available.")
        round_id += 1
    return np.asarray(selected, dtype=int)


# ---------------------------------------------------------------------------
# 3. Physics Residuals & Causal Loss (Navier-Stokes + Continuity)
# ---------------------------------------------------------------------------

def compute_navier_stokes_residuals(
    model: AirfoilPhysicsFormerSDF,
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    reynolds: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes 2D incompressible Navier-Stokes momentum and continuity residuals via AD."""
    x = x.detach().requires_grad_(True)
    y = y.detach().requires_grad_(True)
    t = t.detach().requires_grad_(True)

    u, v, p = model(x, y, t)
    ones = torch.ones_like(u)

    u_t = torch.autograd.grad(u, t, grad_outputs=ones, create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, grad_outputs=ones, create_graph=True)[0]
    u_y = torch.autograd.grad(u, y, grad_outputs=ones, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=ones, create_graph=True)[0]
    u_yy = torch.autograd.grad(u_y, y, grad_outputs=ones, create_graph=True)[0]

    v_t = torch.autograd.grad(v, t, grad_outputs=ones, create_graph=True)[0]
    v_x = torch.autograd.grad(v, x, grad_outputs=ones, create_graph=True)[0]
    v_y = torch.autograd.grad(v, y, grad_outputs=ones, create_graph=True)[0]
    v_xx = torch.autograd.grad(v_x, x, grad_outputs=ones, create_graph=True)[0]
    v_yy = torch.autograd.grad(v_y, y, grad_outputs=ones, create_graph=True)[0]

    p_x = torch.autograd.grad(p, x, grad_outputs=ones, create_graph=True)[0]
    p_y = torch.autograd.grad(p, y, grad_outputs=ones, create_graph=True)[0]

    inv_re = 1.0 / reynolds
    r_mom_x = u_t + u * u_x + v * u_y + p_x - inv_re * (u_xx + u_yy)
    r_mom_y = v_t + u * v_x + v * v_y + p_y - inv_re * (v_xx + v_yy)
    r_cont = u_x + v_y
    return r_mom_x, r_mom_y, r_cont


def causal_weighted_pde_loss(
    r_mom_x: torch.Tensor,
    r_mom_y: torch.Tensor,
    r_cont: torch.Tensor,
    t: torch.Tensor,
    t_start: float,
    t_end: float,
    n_bins: int,
    epsilon: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Wang et al. (2022) causal residual weighting along each time window."""
    mom_sq = r_mom_x.pow(2) + r_mom_y.pow(2)
    cont_sq = r_cont.pow(2)

    if epsilon <= 0.0 or n_bins <= 1 or t_end <= t_start:
        return mom_sq.mean(), cont_sq.mean()

    bin_idx = torch.clamp(
        ((t.squeeze(-1) - t_start) / (t_end - t_start) * n_bins).long(), 0, n_bins - 1
    )
    bin_losses = []
    for b in range(n_bins):
        mask = bin_idx == b
        if mask.any():
            bin_losses.append((mom_sq[mask] + cont_sq[mask]).mean())
        else:
            bin_losses.append(torch.tensor(0.0, device=t.device))
    stacked = torch.stack(bin_losses)
    cum_prev = torch.cumsum(stacked.detach(), dim=0) - stacked.detach()
    weights = torch.exp(-epsilon * cum_prev)  # [n_bins]

    sample_w = weights[bin_idx].unsqueeze(-1)
    return (sample_w * mom_sq).mean(), (sample_w * cont_sq).mean()


# ---------------------------------------------------------------------------
# 4. Evaluation, Collocation Pooling & Sequential Training Loop
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_window(
    model: AirfoilPhysicsFormerSDF,
    xy_np: np.ndarray,
    uv_truth: np.ndarray,
    times: np.ndarray,
    frame_indices: np.ndarray,
    body_meta: dict,
    device: torch.device,
    chunk_size: int = 4096,
) -> dict:
    """Evaluate relative L2 and RMSE on fluid-side test points across given frames."""
    model.eval()
    err_sq = np.zeros(2, dtype=np.float64)
    tru_sq = np.zeros(2, dtype=np.float64)
    total_pts = 0

    for fi in frame_indices:
        tv = float(times[fi])
        phi_f = analytical_body_sdf_np(xy_np, tv, body_meta)
        fluid = phi_f >= 1e-5
        if not np.any(fluid):
            continue
        xy_f = xy_np[fluid]
        truth = uv_truth[fi, fluid]
        N = len(xy_f)
        preds = np.empty((N, 2), dtype=np.float32)

        for s in range(0, N, chunk_size):
            e = min(N, s + chunk_size)
            xy_c = torch.as_tensor(xy_f[s:e], dtype=torch.float32, device=device)
            t_c = torch.full((e - s, 1), tv, dtype=torch.float32, device=device)
            u_p, v_p, _ = model(xy_c[:, 0:1], xy_c[:, 1:2], t_c)
            preds[s:e, 0] = u_p.squeeze(-1).cpu().numpy()
            preds[s:e, 1] = v_p.squeeze(-1).cpu().numpy()

        diff = preds - truth
        err_sq += np.sum(diff ** 2, axis=0)
        tru_sq += np.sum(truth ** 2, axis=0)
        total_pts += N

    rmse = np.sqrt(err_sq / max(total_pts, 1))
    rel_l2 = 100.0 * np.sqrt(err_sq / np.maximum(tru_sq, 1e-30))
    return {
        "rmse_u": float(rmse[0]),
        "rmse_v": float(rmse[1]),
        "rel_l2_u": float(rel_l2[0]),
        "rel_l2_v": float(rel_l2[1]),
        "eval_points": int(total_pts),
    }


def build_collocation_pool(xy: np.ndarray, min_phi: np.ndarray):
    """Partitions crop points into near-body envelope, wake, and far-field pools."""
    near_wall = np.flatnonzero(min_phi <= 0.25)
    wake = np.flatnonzero((min_phi > 0.25) & (xy[:, 0] > 0.0) & (np.abs(xy[:, 1]) <= 1.0))
    far = np.flatnonzero((min_phi > 0.25) & ~((xy[:, 0] > 0.0) & (np.abs(xy[:, 1]) <= 1.0)))
    return near_wall, wake, far


def transfer_weights_preserve_time_norm(
    dst: AirfoilPhysicsFormerSDF, src: AirfoilPhysicsFormerSDF
) -> None:
    """Copy learned parameters and Fourier basis from previous window while keeping dst's time norm."""
    src_state = src.state_dict()
    filtered = {k: v for k, v in src_state.items() if k not in {"t_center", "t_scale"}}
    dst.load_state_dict(filtered, strict=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SOTA Airfoil PINN (PhysicsFormer-SDF)")
    parser.add_argument("--config", default="sota_airfoil_pinn/configs/sota_airfoil.json", help="Path to JSON config")
    parser.add_argument("--run-dir", default="sota_airfoil_pinn/runs/sota_airfoil", help="Output directory")
    parser.add_argument("--airfoil-data", default=None, help="Optional override for cfg['data']['path']")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--verify-only", action="store_true", help="Load and validate dataset, then exit")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    if args.airfoil_data is not None:
        cfg["data"]["path"] = args.airfoil_data

    seed = int(cfg["seed"])
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[{cfg['experiment_name']}] Running on device: {device}", flush=True)

    # Load dataset and body motion parameters
    data = load_cfd_dataset(cfg, path_override=args.airfoil_data)
    xy, uv, times, body_meta = data["xy"], data["uv"], data["times"], data["body_meta"]
    dom = cfg["data"]["domain"]

    # Precompute minimum wall distance over time for spatial pooling & normalization
    sample_t = times[:: max(1, len(times) // 25)]
    phi_grid = analytical_body_sdf_np(xy[None, :, :], sample_t[:, None], body_meta)  # [Ts, N]
    min_phi = np.min(np.maximum(phi_grid, 0.0), axis=0)
    ever_fluid = np.any(phi_grid >= 1e-5, axis=0)
    if not np.all(ever_fluid):
        xy = xy[ever_fluid]
        uv = uv[:, ever_fluid, :]
        min_phi = min_phi[ever_fluid]
        phi_grid = phi_grid[:, ever_fluid]

    phi_scale = float(np.percentile(np.maximum(phi_grid, 0.0), 90))
    phi_scale = max(phi_scale, 1e-3)

    print(
        f"Loaded dataset: xy={xy.shape}, uv={uv.shape}, t=[{times[0]:.4f}, {times[-1]:.4f}], "
        f"body_center=({body_meta['center_x']:.4f}, {body_meta['center_y']:.4f}), "
        f"axes=({body_meta['a']}, {body_meta['b']}), amp={body_meta['amplitude']:.4f}, "
        f"omega={body_meta['omega']:.4f}",
        flush=True,
    )

    if args.verify_only:
        print("Verification passed: dataset, moving-body metadata, and pure-NumPy/PyTorch pipeline are ready.", flush=True)
        return

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "resolved_config.json").open("w", encoding="utf-8") as f:
        json.dump({**cfg, "resolved_body_meta": body_meta}, f, indent=2)

    # Select sparse sensors and held-out spatial test nodes
    sensor_idx = select_stratified_sensors(
        xy, dom, int(cfg["data"]["n_sensors"]), float(cfg["data"]["bin_size"]), seed
    )
    remain = np.setdiff1d(np.arange(len(xy)), sensor_idx)
    n_hold = min(int(cfg["data"]["n_holdout"]), len(remain))
    test_idx = np.sort(rng.choice(remain, size=n_hold, replace=False))

    near_pool, wake_pool, far_pool = build_collocation_pool(xy, min_phi)
    print(
        f"Crop fluid nodes: {len(xy):,} | Sensors: {len(sensor_idx)} | "
        f"Test nodes: {len(test_idx)} | Near-wall: {len(near_pool):,} | Wake: {len(wake_pool):,}",
        flush=True,
    )

    # Split frames into overlapping sequential windows (Sundar et al., 2025)
    tcfg = cfg["training"]
    n_win = int(tcfg["n_time_windows"])
    overlap_ratio = float(tcfg["window_overlap_ratio"])
    total_frames = len(times)
    base_len = max(2, total_frames // n_win)
    ov_frames = max(2, int(round(base_len * overlap_ratio)))

    windows = []
    for w in range(n_win):
        start_f = max(0, w * base_len - (ov_frames if w > 0 else 0))
        end_f = total_frames if w == n_win - 1 else min(total_frames, (w + 1) * base_len)
        windows.append((start_f, end_f))

    xy_t = torch.tensor(xy, dtype=torch.float32, device=device)
    test_xy_np = xy[test_idx]
    test_uv_np = uv[:, test_idx, :]

    prev_model: AirfoilPhysicsFormerSDF | None = None
    prev_window_range: Tuple[float, float] | None = None
    summary_rows = []
    window_results = []
    t_stride = max(1, int(cfg["data"]["heldout_time_stride"]))
    t_total_start = time.time()

    for w_idx, (f_start, f_end) in enumerate(windows):
        w_times = times[f_start:f_end]
        t_min, t_max = float(w_times[0]), float(w_times[-1])
        print(
            f"\n--- Window {w_idx + 1}/{n_win}: frames [{f_start}, {f_end}) | "
            f"t in [{t_min:.4f}, {t_max:.4f}] ---",
            flush=True,
        )

        norm_stats = {
            "xy_mean": xy.mean(axis=0).tolist(),
            "xy_std": np.maximum(xy.std(axis=0), 1e-6).tolist(),
            "t_center": 0.5 * (t_min + t_max),
            "t_scale": max(0.5 * (t_max - t_min), 1e-3),
            "phi_scale": phi_scale,
        }
        model = AirfoilPhysicsFormerSDF(cfg, norm_stats, body_meta).to(device)
        if prev_model is not None:
            transfer_weights_preserve_time_norm(model, prev_model)

        # Observed sensor frames inside this window (withheld-time stride)
        obs_local = np.arange(0, f_end - f_start, t_stride)
        obs_frames = f_start + obs_local
        unseen_local = np.setdiff1d(np.arange(0, f_end - f_start), obs_local)
        unseen_frames = f_start + unseen_local if len(unseen_local) > 0 else obs_frames

        # Prebuild fluid-only sparse sensor training tensors
        s_x, s_y, s_t, s_u, s_v = [], [], [], [], []
        sensor_xy = xy[sensor_idx]
        for fi in obs_frames:
            tv = float(times[fi])
            phi_s = analytical_body_sdf_np(sensor_xy, tv, body_meta)
            valid = phi_s >= 1e-5
            if not np.any(valid):
                continue
            s_x.append(sensor_xy[valid, 0])
            s_y.append(sensor_xy[valid, 1])
            s_t.append(np.full(int(valid.sum()), tv))
            s_u.append(uv[fi, sensor_idx[valid], 0])
            s_v.append(uv[fi, sensor_idx[valid], 1])

        sx_t = torch.tensor(np.concatenate(s_x)[:, None], dtype=torch.float32, device=device)
        sy_t = torch.tensor(np.concatenate(s_y)[:, None], dtype=torch.float32, device=device)
        st_t = torch.tensor(np.concatenate(s_t)[:, None], dtype=torch.float32, device=device)
        su_t = torch.tensor(np.concatenate(s_u)[:, None], dtype=torch.float32, device=device)
        sv_t = torch.tensor(np.concatenate(s_v)[:, None], dtype=torch.float32, device=device)
        print(f"  Observed sensor points in window: {len(sx_t):,} across {len(obs_frames)} frames", flush=True)

        optimizer = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=1e-5)
        epochs = int(tcfg["epochs_per_window"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=float(tcfg["lr_min"])
        )

        lw = tcfg["loss_weights"]
        batch_col = int(tcfg["batch_collocation"])
        n_near = int(batch_col * float(tcfg["near_wall_fraction"]))
        n_wake = int(batch_col * float(tcfg["wake_fraction"]))
        n_far = max(1, batch_col - n_near - n_wake)

        re_start = float(cfg["physics"]["reynolds_start"])
        re_target = float(cfg["physics"]["reynolds_target"])
        re_frac = float(cfg["physics"]["re_anneal_fraction"])

        def sample_fluid_collocation() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            idx_near = rng.choice(near_pool if len(near_pool) > 0 else np.arange(len(xy)), size=n_near, replace=True)
            idx_wake = rng.choice(wake_pool if len(wake_pool) > 0 else np.arange(len(xy)), size=n_wake, replace=True)
            idx_far = rng.choice(far_pool if len(far_pool) > 0 else np.arange(len(xy)), size=n_far, replace=True)
            c_idx = np.concatenate([idx_near, idx_wake, idx_far])
            cx = xy_t[c_idx, 0:1]
            cy = xy_t[c_idx, 1:2]
            ct = torch.empty((len(c_idx), 1), device=device).uniform_(t_min, t_max)
            with torch.no_grad():
                cphi, _ = model.body_sdf_and_vy(cx, cy, ct)
                fluid_mask = (cphi >= 1e-4).squeeze(-1)
            if fluid_mask.any():
                cx, cy, ct = cx[fluid_mask], cy[fluid_mask], ct[fluid_mask]
            return cx, cy, ct

        t0_wall = time.time()
        for ep in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad()

            if re_frac > 0.0 and ep <= int(epochs * re_frac):
                alpha = ep / max(1, int(epochs * re_frac))
                re_curr = re_start + alpha * (re_target - re_start)
            else:
                re_curr = re_target

            cx, cy, ct = sample_fluid_collocation()
            r_mx, r_my, r_c = compute_navier_stokes_residuals(model, cx, cy, ct, re_curr)
            loss_mom, loss_cont = causal_weighted_pde_loss(
                r_mx, r_my, r_c, ct, t_min, t_max,
                int(tcfg["causal_bins"]), float(tcfg["causal_epsilon"]),
            )

            u_s, v_s, _ = model(sx_t, sy_t, st_t)
            loss_data = (u_s - su_t).pow(2).mean() + (v_s - sv_t).pow(2).mean()

            # Interface continuity loss on overlapping temporal region with previous window
            loss_ov = torch.tensor(0.0, device=device)
            if prev_model is not None and prev_window_range is not None:
                ov_start, ov_end = t_min, prev_window_range[1]
                if ov_end > ov_start:
                    ov_idx = rng.choice(len(xy), size=min(1024, len(xy)), replace=False)
                    ov_x = xy_t[ov_idx, 0:1]
                    ov_y = xy_t[ov_idx, 1:2]
                    ov_t = torch.empty((len(ov_idx), 1), device=device).uniform_(ov_start, ov_end)
                    with torch.no_grad():
                        ov_phi, _ = model.body_sdf_and_vy(ov_x, ov_y, ov_t)
                        ov_fluid = (ov_phi >= 1e-4).squeeze(-1)
                    if ov_fluid.any():
                        ov_x, ov_y, ov_t = ov_x[ov_fluid], ov_y[ov_fluid], ov_t[ov_fluid]
                        with torch.no_grad():
                            u_prev, v_prev, _ = prev_model(ov_x, ov_y, ov_t)
                        u_curr, v_curr, _ = model(ov_x, ov_y, ov_t)
                        loss_ov = (u_curr - u_prev).pow(2).mean() + (v_curr - v_prev).pow(2).mean()

            loss = (
                float(lw["data"]) * loss_data
                + float(lw["pde_momentum"]) * loss_mom
                + float(lw["pde_continuity"]) * loss_cont
                + float(lw["window_overlap"]) * loss_ov
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            if ep % int(tcfg["eval_every"]) == 0 or ep == epochs:
                metrics = evaluate_window(
                    model, test_xy_np, test_uv_np, times, unseen_frames, body_meta, device
                )
                print(
                    f"  Ep {ep:4d}/{epochs} | Re={re_curr:5.1f} | "
                    f"Data={loss_data.item():.3e} PDE={(loss_mom + loss_cont).item():.3e} OV={loss_ov.item():.3e} | "
                    f"Unseen rL2 u={metrics['rel_l2_u']:6.2f}% v={metrics['rel_l2_v']:6.2f}% | "
                    f"{time.time() - t0_wall:.1f}s",
                    flush=True,
                )

        # Optional L-BFGS fine-tuning polish (Raissi et al., 2019)
        lbfgs_steps = int(tcfg["lbfgs_steps_per_window"])
        if lbfgs_steps > 0:
            print(f"  Running L-BFGS polish ({lbfgs_steps} max_iter)...", flush=True)
            lbfgs = torch.optim.LBFGS(
                model.parameters(), max_iter=lbfgs_steps, line_search_fn="strong_wolfe"
            )
            cx_f, cy_f, ct_f = sample_fluid_collocation()

            ov_fixed = None
            if prev_model is not None and prev_window_range is not None:
                ov_start, ov_end = t_min, prev_window_range[1]
                if ov_end > ov_start:
                    ov_idx = rng.choice(len(xy), size=min(1024, len(xy)), replace=False)
                    ox = xy_t[ov_idx, 0:1]
                    oy = xy_t[ov_idx, 1:2]
                    ot = torch.empty((len(ov_idx), 1), device=device).uniform_(ov_start, ov_end)
                    with torch.no_grad():
                        ophi, _ = model.body_sdf_and_vy(ox, oy, ot)
                        of = (ophi >= 1e-4).squeeze(-1)
                        if of.any():
                            ox, oy, ot = ox[of], oy[of], ot[of]
                            up, vp, _ = prev_model(ox, oy, ot)
                            ov_fixed = (ox, oy, ot, up, vp)

            def closure():
                lbfgs.zero_grad()
                rmx, rmy, rc = compute_navier_stokes_residuals(model, cx_f, cy_f, ct_f, re_target)
                lm, lco = causal_weighted_pde_loss(
                    rmx, rmy, rc, ct_f, t_min, t_max,
                    int(tcfg["causal_bins"]), float(tcfg["causal_epsilon"]),
                )
                us, vs, _ = model(sx_t, sy_t, st_t)
                ld = (us - su_t).pow(2).mean() + (vs - sv_t).pow(2).mean()
                lov = torch.tensor(0.0, device=device)
                if ov_fixed is not None:
                    ox, oy, ot, up, vp = ov_fixed
                    uc, vc, _ = model(ox, oy, ot)
                    lov = (uc - up).pow(2).mean() + (vc - vp).pow(2).mean()
                tot = (
                    float(lw["data"]) * ld
                    + float(lw["pde_momentum"]) * lm
                    + float(lw["pde_continuity"]) * lco
                    + float(lw["window_overlap"]) * lov
                )
                tot.backward()
                return tot

            lbfgs.step(closure)

        final_m = evaluate_window(
            model, test_xy_np, test_uv_np, times, unseen_frames, body_meta, device
        )
        print(
            f"  Window {w_idx + 1} final unseen metrics: "
            f"u_rL2={final_m['rel_l2_u']:.2f}% (RMSE={final_m['rmse_u']:.4f}), "
            f"v_rL2={final_m['rel_l2_v']:.2f}% (RMSE={final_m['rmse_v']:.4f})",
            flush=True,
        )
        summary_rows.append([
            w_idx + 1, t_min, t_max,
            final_m["rmse_u"], final_m["rmse_v"],
            final_m["rel_l2_u"], final_m["rel_l2_v"],
            final_m["eval_points"],
        ])
        window_results.append({
            "window": w_idx + 1,
            "t_start": t_min,
            "t_end": t_max,
            **final_m,
        })
        torch.save(
            {"state_dict": model.state_dict(), "norm_stats": norm_stats, "body_meta": body_meta, "config": cfg},
            run_dir / f"window_{w_idx + 1}.pt",
        )

        prev_model = model
        prev_window_range = (t_min, t_max)

    with (run_dir / "window_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "window", "t_start", "t_end",
            "unseen_rmse_u", "unseen_rmse_v",
            "unseen_rel_L2_u_pct", "unseen_rel_L2_v_pct",
            "eval_points",
        ])
        writer.writerows(summary_rows)

    summary = {
        "experiment_name": cfg["experiment_name"],
        "elapsed_seconds": round(time.time() - t_total_start, 2),
        "mean_unseen_rel_l2_u_pct": float(np.mean([r["rel_l2_u"] for r in window_results])),
        "mean_unseen_rel_l2_v_pct": float(np.mean([r["rel_l2_v"] for r in window_results])),
        "windows": window_results,
    }
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\nTraining complete in {summary['elapsed_seconds']:.1f}s | "
        f"Mean unseen rL2: u={summary['mean_unseen_rel_l2_u_pct']:.2f}%, "
        f"v={summary['mean_unseen_rel_l2_v_pct']:.2f}% | "
        f"Saved to {run_dir.resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
