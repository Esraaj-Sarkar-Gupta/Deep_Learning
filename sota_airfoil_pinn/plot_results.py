#!/usr/bin/env python3
"""
Generate comparison plots for sota_airfoil_pinn (PhysicsFormer-SDF):
  1. Per-window 2x3 flow-field snapshots (Reference CFD, Prediction, |Error|) for u and v
     at an unseen (held-out) timestamp in each window, with airfoil silhouette & sensor overlay.
  2. Per-window error progression chart (window_error_progression.png).
  3. Cross-model airfoil benchmark comparison chart (airfoil_model_comparison.png).

Only loads the single unseen AllinOne*.dat snapshot needed per window (fast, <10s).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch

from train import (
    FILE_RE,
    AirfoilPhysicsFormerSDF,
    analytical_body_sdf_np,
    locate_airfoil_files,
    select_stratified_sensors,
)


def load_single_snapshot(file_path: Path, has_body_columns: bool, dom: dict) -> tuple[np.ndarray, np.ndarray]:
    cols = (0, 1, 2, 3, 4, 5) if has_body_columns else (0, 1, 2, 3)
    values = np.loadtxt(file_path, skiprows=1, usecols=cols, dtype=np.float32)
    coords = values[:, :2]
    mask = (
        (coords[:, 0] >= dom["xmin"]) & (coords[:, 0] <= dom["xmax"])
        & (coords[:, 1] >= dom["ymin"]) & (coords[:, 1] <= dom["ymax"])
    )
    return np.ascontiguousarray(coords[mask], dtype=np.float32), np.ascontiguousarray(values[mask, 2:4], dtype=np.float32)


@torch.no_grad()
def predict_field(model: AirfoilPhysicsFormerSDF, xy: np.ndarray, tv: float, device: torch.device, chunk_size: int = 8192) -> np.ndarray:
    model.eval()
    N = len(xy)
    out = np.empty((N, 2), dtype=np.float32)
    for s in range(0, N, chunk_size):
        e = min(N, s + chunk_size)
        xy_c = torch.as_tensor(xy[s:e], dtype=torch.float32, device=device)
        t_c = torch.full((e - s, 1), tv, dtype=torch.float32, device=device)
        u_p, v_p, _ = model(xy_c[:, 0:1], xy_c[:, 1:2], t_c)
        out[s:e, 0] = u_p.squeeze(-1).cpu().numpy()
        out[s:e, 1] = v_p.squeeze(-1).cpu().numpy()
    return out


def plot_snapshot_comparison(
    out_path: Path,
    xy: np.ndarray,
    truth: np.ndarray,
    pred: np.ndarray,
    sensor_xy: np.ndarray,
    tv: float,
    body_meta: dict,
    dom: dict,
    window_idx: int,
    reynolds: float,
    u_rl2: float,
    v_rl2: float,
) -> None:
    # Subsample uniformly if > 60k points so scatter renders cleanly & keeps PNG lightweight
    rng = np.random.default_rng(0)
    if len(xy) > 60000:
        idx = rng.choice(len(xy), size=60000, replace=False)
        xy_p, truth_p, pred_p = xy[idx], truth[idx], pred[idx]
    else:
        xy_p, truth_p, pred_p = xy, truth, pred

    err_p = np.abs(pred_p - truth_p)
    cy = body_meta["center_y"] + body_meta["amplitude"] * math.sin(body_meta["omega"] * tv + body_meta["phase"])

    fig, axes = plt.subplots(2, 3, figsize=(15, 6.8), constrained_layout=True)
    for row, comp in enumerate(("u", "v")):
        lo = float(np.percentile(truth_p[:, row], 1))
        hi = float(np.percentile(truth_p[:, row], 99))
        if comp == "v":
            vmax_sym = max(abs(lo), abs(hi), 1e-3)
            lo, hi = -vmax_sym, vmax_sym
            cmap_field = "RdBu_r"
        else:
            cmap_field = "viridis"

        err_hi = float(np.percentile(err_p[:, row], 99))
        panels = [
            (truth_p[:, row], f"{comp}: Reference CFD (with 64 sensors)", cmap_field, lo, hi),
            (pred_p[:, row], f"{comp}: PhysicsFormer-SDF Prediction", cmap_field, lo, hi),
            (err_p[:, row], f"{comp}: Absolute Error (rL2 = {u_rl2 if row == 0 else v_rl2:.2f}%)", "magma", 0.0, max(err_hi, 1e-3)),
        ]
        for col, (vals, title, cmap, vmin, vmax) in enumerate(panels):
            ax = axes[row, col]
            sc = ax.scatter(xy_p[:, 0], xy_p[:, 1], c=vals, s=2.2, cmap=cmap, vmin=vmin, vmax=vmax, rasterized=True)
            if col == 0:
                ax.scatter(sensor_xy[:, 0], sensor_xy[:, 1], s=14, c="lime", edgecolors="black", linewidths=0.4, zorder=5, label="Sensors")
            ellipse = patches.Ellipse(
                (body_meta["center_x"], cy),
                width=2.0 * body_meta["a"],
                height=2.0 * body_meta["b"],
                facecolor="white",
                edgecolor="black",
                linewidth=1.2,
                zorder=6,
            )
            ax.add_patch(ellipse)
            ax.set_xlim(dom["xmin"], dom["xmax"])
            ax.set_ylim(dom["ymin"], dom["ymax"])
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("x")
            if col == 0:
                ax.set_ylabel("y")
            fig.colorbar(sc, ax=ax, fraction=0.032, pad=0.02)

    fig.suptitle(
        f"SOTA Airfoil PINN (PhysicsFormer-SDF) — Window {window_idx} Unseen Frame (t = {tv:.4f}, Re = {reynolds:g})",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_window_progression(out_path: Path, metrics: dict) -> None:
    wins = metrics["windows"]
    w_ids = [w["window"] for w in wins]
    u_rl2 = [w["rel_l2_u"] for w in wins]
    v_rl2 = [w["rel_l2_v"] for w in wins]
    u_rmse = [w["rmse_u"] for w in wins]
    v_rmse = [w["rmse_v"] for w in wins]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)

    ax1.plot(w_ids, u_rl2, marker="o", linewidth=2, color="#1f77b4", label="u relative L2 (%)")
    ax1.plot(w_ids, v_rl2, marker="s", linewidth=2, color="#d62728", label="v relative L2 (%)")
    for x, yu, yv in zip(w_ids, u_rl2, v_rl2):
        ax1.annotate(f"{yu:.1f}%", (x, yu), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color="#1f77b4")
        ax1.annotate(f"{yv:.1f}%", (x, yv), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, color="#d62728")
    ax1.set_xticks(w_ids)
    ax1.set_xticklabels([f"W{w}\n[{wins[i]['t_start']:.1f}, {wins[i]['t_end']:.1f}]" for i, w in enumerate(w_ids)], fontsize=8.5)
    ax1.set_ylabel("Unseen Relative L2 Error (%)")
    ax1.set_title("Relative L2 Across Time Windows")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(w_ids, u_rmse, marker="o", linewidth=2, color="#1f77b4", label="u RMSE")
    ax2.plot(w_ids, v_rmse, marker="s", linewidth=2, color="#d62728", label="v RMSE")
    for x, yu, yv in zip(w_ids, u_rmse, v_rmse):
        ax2.annotate(f"{yu:.3f}", (x, yu), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color="#1f77b4")
        ax2.annotate(f"{yv:.3f}", (x, yv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color="#d62728")
    ax2.set_xticks(w_ids)
    ax2.set_xticklabels([f"W{w}" for w in w_ids])
    ax2.set_ylabel("Unseen RMSE")
    ax2.set_title("RMSE Across Time Windows")
    ax2.grid(alpha=0.3)
    ax2.legend()

    fig.suptitle(
        f"SOTA Airfoil PINN Window Progression — Mean u rL2 = {metrics['mean_unseen_rel_l2_u_pct']:.2f}%, v rL2 = {metrics['mean_unseen_rel_l2_v_pct']:.2f}%",
        fontsize=11,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_cross_model_comparison(out_path: Path, sota_metrics: dict, debug_metrics: dict | None = None) -> None:
    # Benchmarks recorded in the repository's committed results.csv / summary.csv files
    entries = [
        ("Gen-PINN\nPlain (64)", 49.74, 114.04),
        ("Gen-PINN\nAttn (64)", 52.65, 108.70),
        ("Gen-PINN\nSeg (64)", 44.10, 108.65),
        ("Sensor-Enc\n0% Noise (256)", 49.14, 114.01),
        ("Airfoil-PINN\nPlain (64)", 47.58, 115.50),
        ("Airfoil-PINN\nAttn (64)", 48.78, 110.17),
        ("Airfoil-PINN\nSeg (64)", 40.94, 110.23),
    ]
    if debug_metrics is not None:
        entries.append((
            "SOTA Airfoil\n100 ep (64)",
            debug_metrics["mean_unseen_rel_l2_u_pct"],
            debug_metrics["mean_unseen_rel_l2_v_pct"],
        ))
    entries.append((
        "SOTA Airfoil\nFull 4W (64)",
        sota_metrics["mean_unseen_rel_l2_u_pct"],
        sota_metrics["mean_unseen_rel_l2_v_pct"],
    ))

    labels = [e[0] for e in entries]
    u_vals = [e[1] for e in entries]
    v_vals = [e[2] for e in entries]
    x = np.arange(len(labels))
    width = 0.38

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.0), constrained_layout=True)

    colors_u = ["#7f9fbf"] * (len(entries) - (2 if debug_metrics else 1)) + (["#2ca02c", "#1f77b4"] if debug_metrics else ["#1f77b4"])
    bars_u = ax1.bar(x, u_vals, width=0.62, color=colors_u, edgecolor="black", linewidth=0.6)
    for bar, val in zip(bars_u, u_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax1.set_ylabel("Relative L2 Error (%)")
    ax1.set_ylim(0, max(u_vals) + 10)
    ax1.set_title("Streamwise Velocity (u) Relative L2 Error — Lower is Better", fontsize=10.5)
    ax1.grid(axis="y", alpha=0.3)

    colors_v = ["#d98880"] * (len(entries) - (2 if debug_metrics else 1)) + (["#2ca02c", "#c0392b"] if debug_metrics else ["#c0392b"])
    bars_v = ax2.bar(x, v_vals, width=0.62, color=colors_v, edgecolor="black", linewidth=0.6)
    for bar, val in zip(bars_v, v_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.axhline(100.0, color="gray", linestyle="--", linewidth=1.0, label="Zero-prediction baseline (100%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax2.set_ylabel("Relative L2 Error (%)")
    ax2.set_ylim(0, max(v_vals) + 15)
    ax2.set_title("Transverse Velocity (v) Relative L2 Error — Lower is Better", fontsize=10.5)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Plunging Airfoil (Re = 300) Model Comparison Across Architectures", fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SOTA Airfoil PINN comparison plots")
    parser.add_argument("--run-dir", required=True, help="Path to completed run directory (e.g. sota_airfoil_pinn/runs/sota_airfoil_job_19146)")
    parser.add_argument("--airfoil-data", default="proprietary_data/300_1pt0/300_1pt0", help="Path to airfoil dataset directory")
    parser.add_argument("--debug-metrics", default="sota_airfoil_pinn/runs/debug_job_19143/metrics.json", help="Optional fast_debug metrics.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    cfg = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    debug_path = Path(args.debug_metrics)
    debug_metrics = json.loads(debug_path.read_text(encoding="utf-8")) if debug_path.is_file() else None

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    print(f"Generating comparison plots for {run_dir} on {device}...", flush=True)

    # 1. Summary charts (metrics only)
    plot_window_progression(run_dir / "window_error_progression.png", metrics)
    plot_cross_model_comparison(run_dir / "airfoil_model_comparison.png", metrics, debug_metrics)
    print("Saved window_error_progression.png and airfoil_model_comparison.png", flush=True)

    # 2. Per-window flow-field snapshot comparisons on unseen frames
    data_dir, has_body_columns = locate_airfoil_files(Path(args.airfoil_data))
    files = sorted(
        (p for p in data_dir.glob("AllinOne*.dat") if FILE_RE.fullmatch(p.name)),
        key=lambda p: int(FILE_RE.fullmatch(p.name).group(1)),
    )
    dt = float(cfg["data"].get("dt", 0.0002))
    times = np.asarray([int(FILE_RE.fullmatch(p.name).group(1)) * dt for p in files], dtype=np.float64)
    dom = cfg["data"]["domain"]
    body_meta = cfg["resolved_body_meta"]

    # Reconstruct exact sensor layout from frame 0 coordinates
    xy0, _ = load_single_snapshot(files[0], has_body_columns, dom)
    sample_t = times[:: max(1, len(times) // 25)]
    phi_grid = analytical_body_sdf_np(xy0[None, :, :], sample_t[:, None], body_meta)
    ever_fluid = np.any(phi_grid >= 1e-5, axis=0)
    xy_fluid_all = xy0[ever_fluid]
    sensor_idx = select_stratified_sensors(
        xy_fluid_all, dom, int(cfg["data"]["n_sensors"]), float(cfg["data"]["bin_size"]), int(cfg["seed"])
    )
    sensor_xy_all = xy_fluid_all[sensor_idx]

    tcfg = cfg["training"]
    n_win = int(tcfg["n_time_windows"])
    overlap_ratio = float(tcfg["window_overlap_ratio"])
    total_frames = len(times)
    base_len = max(2, total_frames // n_win)
    ov_frames = max(2, int(round(base_len * overlap_ratio)))
    t_stride = max(1, int(cfg["data"]["heldout_time_stride"]))

    best_win = min(metrics["windows"], key=lambda w: w["rel_l2_u"])["window"]

    for w_idx in range(n_win):
        start_f = max(0, w_idx * base_len - (ov_frames if w_idx > 0 else 0))
        end_f = total_frames if w_idx == n_win - 1 else min(total_frames, (w_idx + 1) * base_len)
        obs_local = np.arange(0, end_f - start_f, t_stride)
        unseen_local = np.setdiff1d(np.arange(0, end_f - start_f), obs_local)
        mid_local = int(unseen_local[len(unseen_local) // 2]) if len(unseen_local) > 0 else (end_f - start_f) // 2
        fi = start_f + mid_local
        tv = float(times[fi])

        ckpt = torch.load(run_dir / f"window_{w_idx + 1}.pt", map_location=device, weights_only=False)
        model = AirfoilPhysicsFormerSDF(cfg, ckpt["norm_stats"], ckpt["body_meta"]).to(device)
        model.load_state_dict(ckpt["state_dict"])

        xy_raw, uv_raw = load_single_snapshot(files[fi], has_body_columns, dom)
        phi_f = analytical_body_sdf_np(xy_raw, tv, body_meta)
        fluid = phi_f >= 1e-5
        xy_f = xy_raw[fluid]
        uv_f = uv_raw[fluid]

        pred_f = predict_field(model, xy_f, tv, device)
        diff = pred_f - uv_f
        u_rl2 = float(100.0 * np.sqrt(np.sum(diff[:, 0] ** 2) / max(np.sum(uv_f[:, 0] ** 2), 1e-30)))
        v_rl2 = float(100.0 * np.sqrt(np.sum(diff[:, 1] ** 2) / max(np.sum(uv_f[:, 1] ** 2), 1e-30)))

        sensor_fluid = analytical_body_sdf_np(sensor_xy_all, tv, body_meta) >= 1e-5
        out_png = run_dir / f"snapshot_window_{w_idx + 1}.png"
        plot_snapshot_comparison(
            out_png,
            xy_f,
            uv_f,
            pred_f,
            sensor_xy_all[sensor_fluid],
            tv,
            body_meta,
            dom,
            w_idx + 1,
            float(cfg["physics"]["reynolds_target"]),
            u_rl2,
            v_rl2,
        )
        print(f"Saved {out_png.name} (frame {fi}, t={tv:.4f}, full-field u_rL2={u_rl2:.2f}%, v_rL2={v_rl2:.2f}%)", flush=True)

        if (w_idx + 1) == best_win:
            plot_snapshot_comparison(
                run_dir / "snapshot_comparison.png",
                xy_f,
                uv_f,
                pred_f,
                sensor_xy_all[sensor_fluid],
                tv,
                body_meta,
                dom,
                w_idx + 1,
                float(cfg["physics"]["reynolds_target"]),
                u_rl2,
                v_rl2,
            )

    print("All comparison plots generated successfully.", flush=True)


if __name__ == "__main__":
    main()
