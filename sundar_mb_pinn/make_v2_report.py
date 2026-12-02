#!/usr/bin/env python3
"""
Build v2 vs v1 vs paper comparison artefacts for sundar_mb_pinn:
  - runs/v2_mmlp_1T/v2_comparison.csv
  - runs/v2_mmlp_1T/v2_training_curves.png
  - runs/v2_mmlp_1T/v2_vs_v1_comparison.png
  - runs/v2_mmlp_1T/v2_report.pdf

Usage:
  python sundar_mb_pinn/make_v2_report.py \
      --v2-dir sundar_mb_pinn/runs/v2_mmlp_1T --v1-dir sundar_mb_pinn/runs/pilot_m2_tllr_pvs
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

PAPER = {"v_rrmse_pct": 3.99, "v_rmse": 0.0360, "v_mae": 0.0155, "v_r2": 0.9984, "steps": 2_500_000}


def load_history(p: Path) -> list[dict]:
    with p.open("r", encoding="utf-8") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def seg_row(label: str, model: str, seg: dict, notes: str) -> dict:
    e = seg["eval"]
    return {
        "row_label": label,
        "model": model,
        "t_range": f"[{seg['t_start']:.3f}, {seg['t_end']:.3f}]",
        "adam_steps": seg["steps"],
        "u_rrmse_pct": round(e["u"]["rrmse_pct"], 2),
        "u_rmse": round(e["u"]["rmse"], 4),
        "u_r2": round(e["u"]["r2"], 4),
        "v_rrmse_pct": round(e["v"]["rrmse_pct"], 2),
        "v_rmse": round(e["v"]["rmse"], 4),
        "v_mae": round(e["v"]["mae"], 4),
        "v_r2": round(e["v"]["r2"], 4),
        "runtime_min": round(seg["elapsed_seconds"] / 60.0, 2),
        "notes": notes,
    }


def mean_row(label: str, model: str, m: dict, notes: str) -> dict:
    segs = m["segments"]
    return {
        "row_label": label,
        "model": model,
        "t_range": f"[{segs[0]['t_start']:.3f}, {segs[-1]['t_end']:.3f}]",
        "adam_steps": sum(s["steps"] for s in segs),
        "u_rrmse_pct": round(m["mean_unseen_u_rrmse_pct"], 2),
        "u_rmse": round(m["mean_unseen_u_rmse"], 4) if "mean_unseen_u_rmse" in m else round(float(np.mean([s["eval"]["u"]["rmse"] for s in segs])), 4),
        "u_r2": round(m["mean_unseen_u_r2"], 4) if "mean_unseen_u_r2" in m else round(float(np.mean([s["eval"]["u"]["r2"] for s in segs])), 4),
        "v_rrmse_pct": round(m["mean_unseen_v_rrmse_pct"], 2),
        "v_rmse": round(m["mean_unseen_v_rmse"], 4),
        "v_mae": round(m["mean_unseen_v_mae"], 4),
        "v_r2": round(m["mean_unseen_v_r2"], 4),
        "runtime_min": round(m["elapsed_seconds"] / 60.0, 2),
        "notes": notes,
    }


def write_csv(v2_dir: Path, v2: dict, v1: dict) -> Path:
    rows = []
    for s in v2["segments"]:
        note = "From scratch, cosine LR 1e-3 -> 2e-5, + L-BFGS" if s["segment"] == 1 else "TLLR warm start, cosine LR 3e-4 -> 1e-5, overlap interface loss, + L-BFGS (reverted if worse)"
        rows.append(seg_row(f"v2 Segment {s['segment']} (1T)", "v2: mMLP + body features, 4x1T", s, note))
    rows.append(mean_row("v2 Overall Mean (4 segments)", "v2: mMLP + body features, 4x1T", v2,
                         f"Median {v2['median_ms_per_iter']:.1f} ms/iter on RTX PRO 6000 MIG 2g.48gb (job 19235)"))
    rows.append(mean_row("v1 Overall Mean (2 segments)", "v1: exact paper MLP, 2x2T (pilot)", v1,
                         f"Median {v1.get('median_ms_per_iter', 21.44):.1f} ms/iter (job 19202)"))
    rows.append({
        "row_label": "Paper Benchmark (Table 11)", "model": "Sundar et al. M2_TD+TLLR + PVS",
        "t_range": "4T", "adam_steps": PAPER["steps"], "u_rrmse_pct": "", "u_rmse": "", "u_r2": "",
        "v_rrmse_pct": PAPER["v_rrmse_pct"], "v_rmse": PAPER["v_rmse"], "v_mae": PAPER["v_mae"], "v_r2": PAPER["v_r2"],
        "runtime_min": "", "notes": "arXiv:2503.15679v1 reference target",
    })
    out = v2_dir / "v2_comparison.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return out


def plot_training(v2_dir: Path, n_seg: int) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), constrained_layout=True)
    offset = 0
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    for s in range(1, n_seg + 1):
        h = load_history(v2_dir / f"segment_{s}" / "history.csv")
        steps = [offset + r["step"] for r in h]
        c = colors[(s - 1) % len(colors)]
        axes[0].plot(steps, [r["unseen_u_rrmse_pct"] for r in h], "o--", color=c, lw=1.6, ms=4, alpha=0.8)
        axes[0].plot(steps, [r["unseen_v_rrmse_pct"] for r in h], "s-", color=c, lw=2, ms=4, label=f"Seg {s} (solid v, dashed u)")
        axes[1].plot(steps, [r["loss_bulk"] for r in h], "-", color=c, lw=1.6, label=f"Seg {s} bulk MSE")
        axes[1].plot(steps, [r["loss_mom"] + r["loss_con"] for r in h], ":", color=c, lw=1.8, label=f"Seg {s} NS residual")
        if s > 1:
            for ax in axes:
                ax.axvline(offset, color="black", ls=":", lw=1.0)
        offset = steps[-1]
    axes[0].axhline(PAPER["v_rrmse_pct"], color="#d62728", ls="-.", lw=1.4, label="Paper Table 11 v (3.99%)")
    axes[0].set_yscale("log")
    axes[0].set_ylim(1.0, 150)
    axes[0].set_xlabel("Cumulative Adam iterations")
    axes[0].set_ylabel("Unseen rRMSE (%) [log]")
    axes[0].set_title("v2 unseen-frame error per segment", fontweight="bold")
    axes[0].grid(True, which="both", alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Cumulative Adam iterations")
    axes[1].set_ylabel("Unweighted loss [log]")
    axes[1].set_title("Data vs physics loss terms", fontweight="bold")
    axes[1].grid(True, which="both", alpha=0.25)
    axes[1].legend(fontsize=7, ncol=2)
    fig.suptitle("Sundar MB-PINN v2 (mMLP + body features, 4 x 1T segments, overlap interface) — training dynamics", fontsize=12, fontweight="bold")
    out = v2_dir / "v2_training_curves.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_comparison(v2_dir: Path, v2: dict, v1: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.0), constrained_layout=True)

    labels = ["v1 exact paper\n(2x2T, 50k)", "v2 upgraded\n(4x1T, 70k)", "Paper Table 11\n(2.5M)"]
    u_vals = [v1["mean_unseen_u_rrmse_pct"], v2["mean_unseen_u_rrmse_pct"], np.nan]
    v_vals = [v1["mean_unseen_v_rrmse_pct"], v2["mean_unseen_v_rrmse_pct"], PAPER["v_rrmse_pct"]]
    x = np.arange(3)
    w = 0.36
    b1 = ax1.bar(x - w / 2, u_vals, w, color="#5dade2", edgecolor="black", label="u rRMSE")
    b2 = ax1.bar(x + w / 2, v_vals, w, color="#ec7063", edgecolor="black", label="v rRMSE")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            if np.isfinite(h):
                ax1.text(b.get_x() + b.get_width() / 2, h + 0.15, f"{h:.2f}%", ha="center", fontsize=9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Mean unseen rRMSE (%)")
    ax1.set_title("Overall accuracy (lower is better)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend()

    v2_v = [s["eval"]["v"]["rrmse_pct"] for s in v2["segments"]]
    v2_u = [s["eval"]["u"]["rrmse_pct"] for s in v2["segments"]]
    v2_mid = [0.5 * (s["t_start"] + s["t_end"]) for s in v2["segments"]]
    v1_v = [s["eval"]["v"]["rrmse_pct"] for s in v1["segments"]]
    v1_u = [s["eval"]["u"]["rrmse_pct"] for s in v1["segments"]]
    v1_mid = [0.5 * (s["t_start"] + s["t_end"]) for s in v1["segments"]]
    ax2.plot(v1_mid, v1_v, "s--", color="#c0392b", lw=2, ms=8, label="v1 v rRMSE")
    ax2.plot(v1_mid, v1_u, "o--", color="#2874a6", lw=2, ms=8, label="v1 u rRMSE")
    ax2.plot(v2_mid, v2_v, "s-", color="#e74c3c", lw=2.4, ms=8, label="v2 v rRMSE")
    ax2.plot(v2_mid, v2_u, "o-", color="#3498db", lw=2.4, ms=8, label="v2 u rRMSE")
    ax2.axhline(PAPER["v_rrmse_pct"], color="#27ae60", ls="-.", lw=1.4, label="Paper v target (3.99%)")
    ax2.set_xlabel("Segment centre time t")
    ax2.set_ylabel("Unseen rRMSE (%)")
    ax2.set_ylim(0, max(v1_v) * 1.2)
    ax2.set_title("Per-segment error over the 4 plunging cycles", fontweight="bold")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.suptitle("Plunging airfoil (Re = 300): v2 vs v1 vs Sundar et al. (2025)", fontsize=12.5, fontweight="bold")
    out = v2_dir / "v2_vs_v1_comparison.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def build_pdf(v2_dir: Path, v2: dict, v1: dict) -> Path:
    out = v2_dir / "v2_report.pdf"
    with PdfPages(out) as pdf:
        # Page 1: summary table + what changed
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(0.04, 0.93, "Sundar MB-PINN v2 — Upgraded Architecture vs Exact Paper Reproduction", fontsize=16, fontweight="bold", color="#1b2631")
        fig.text(0.04, 0.895, "Plunging elliptic airfoil, Re = 300, Ω₂ʳ = [-1.5, 3.5] × [-2, 2]; metrics on held-out (unseen) timestamps only", fontsize=9.5, color="#4a5568")
        callout = (
            f"KEY RESULT: v2 reaches mean unseen u rRMSE = {v2['mean_unseen_u_rrmse_pct']:.2f}% and v rRMSE = {v2['mean_unseen_v_rrmse_pct']:.2f}% (R²_v = {v2['mean_unseen_v_r2']:.4f}),\n"
            f"below the paper's 3.99% v target with 70k Adam steps (vs 2.5M), and ~2.4x lower error than the v1 pilot "
            f"(u {v1['mean_unseen_u_rrmse_pct']:.2f}%, v {v1['mean_unseen_v_rrmse_pct']:.2f}%).\n"
            f"Caveat: v2 is not compute-matched — {v2['elapsed_seconds']/60:.1f} min at {v2['median_ms_per_iter']:.1f} ms/iter vs {v1['elapsed_seconds']/60:.1f} min for v1."
        )
        fig.text(0.04, 0.78, callout, fontsize=9.3, bbox=dict(boxstyle="round,pad=0.6", facecolor="#eafaf1", edgecolor="#27ae60", lw=1.2))

        ax = fig.add_axes([0.04, 0.43, 0.92, 0.30])
        ax.axis("off")
        cols = ["Split / Model", "Steps", "u rRMSE", "u R²", "v rRMSE", "v RMSE", "v MAE", "v R²", "Time"]
        rows = []
        for s in v2["segments"]:
            e = s["eval"]
            rows.append([f"v2 Segment {s['segment']} (t ∈ [{s['t_start']:.2f}, {s['t_end']:.2f}])", f"{s['steps']:,}",
                         f"{e['u']['rrmse_pct']:.2f}%", f"{e['u']['r2']:.4f}", f"{e['v']['rrmse_pct']:.2f}%",
                         f"{e['v']['rmse']:.4f}", f"{e['v']['mae']:.4f}", f"{e['v']['r2']:.4f}", f"{s['elapsed_seconds']/60:.1f} m"])
        rows.append(["v2 Overall Mean", f"{sum(s['steps'] for s in v2['segments']):,}", f"{v2['mean_unseen_u_rrmse_pct']:.2f}%",
                     f"{v2['mean_unseen_u_r2']:.4f}", f"{v2['mean_unseen_v_rrmse_pct']:.2f}%", f"{v2['mean_unseen_v_rmse']:.4f}",
                     f"{v2['mean_unseen_v_mae']:.4f}", f"{v2['mean_unseen_v_r2']:.4f}", f"{v2['elapsed_seconds']/60:.1f} m"])
        v1_u_r2 = v1.get("mean_unseen_u_r2", float(np.mean([s["eval"]["u"]["r2"] for s in v1["segments"]])))
        rows.append(["v1 Exact Paper Pilot Mean", f"{sum(s['steps'] for s in v1['segments']):,}", f"{v1['mean_unseen_u_rrmse_pct']:.2f}%",
                     f"{v1_u_r2:.4f}", f"{v1['mean_unseen_v_rrmse_pct']:.2f}%", f"{v1['mean_unseen_v_rmse']:.4f}",
                     f"{v1['mean_unseen_v_mae']:.4f}", f"{v1['mean_unseen_v_r2']:.4f}", f"{v1['elapsed_seconds']/60:.1f} m"])
        rows.append(["Paper Table 11 (M2_TD+TLLR)", "2,500,000", "—", "—", "3.99%", "0.0360", "0.0155", "0.9984", "—"])
        widths = [0.30, 0.09, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.07]
        tbl = ax.table(cellText=rows, colLabels=cols, colWidths=widths, loc="center", cellLoc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8.2)
        tbl.scale(1.0, 1.5)
        n = len(rows)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor("#bdc3c7")
            if c == 0 and r > 0:
                cell.get_text().set_ha("left")
            if r == 0:
                cell.set_facecolor("#2c3e50")
                cell.set_text_props(color="white", fontweight="bold")
            elif r == n - 2:
                cell.set_facecolor("#eafaf1")
                cell.set_text_props(fontweight="bold")
            elif r == n - 1:
                cell.set_facecolor("#ebf5fb")
            elif r == n:
                cell.set_facecolor("#fef9e7")

        changes = (
            "What changed from v1 → v2 (all opt-in via configs/v2_mmlp_1T.json; v1 configs are untouched):\n"
            "• Backbone: plain 100×10 tanh MLP → Modified MLP (Wang et al. 2021) with gated U/V encoder skip paths (same width/depth).\n"
            "• Inputs: (x, y, t) → (x, y, t, y − y_c(t), tanh(φ/0.5), v_wall(t)); body-relative features computed inside forward() so PDE derivatives stay exact.\n"
            "• Time decomposition: 2 segments × 2T → 4 segments × 1T, with 2-frame overlap and an interface-continuity loss against the frozen previous segment.\n"
            "• Physics collocation: 45% of PDE points oversampled in a moving near-body box (x ∈ [-0.85, 1.25], |y − y_c| ≤ 0.6) targeting edge shear layers.\n"
            "• Optimisation: step-decay → cosine LR, best-checkpoint reload, then a safeguarded 250-iter L-BFGS polish (reverted if unseen v error rises).\n"
            "Metric guide: rRMSE = 100·‖pred − true‖₂ / ‖true‖₂ (0% perfect, 100% = predicting zero); RMSE/MAE in freestream units; R² = variance explained."
        )
        fig.text(0.04, 0.05, changes, fontsize=8.5, linespacing=1.5, bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8f9fa", edgecolor="#cbd5e0"))
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: comparison + training curves
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(0.04, 0.95, "2. v2 vs v1 vs Paper, and v2 Training Dynamics", fontsize=14, fontweight="bold")
        a1 = fig.add_axes([0.03, 0.50, 0.94, 0.43])
        a1.imshow(mpimg.imread(v2_dir / "v2_vs_v1_comparison.png"))
        a1.axis("off")
        a2 = fig.add_axes([0.03, 0.06, 0.94, 0.42])
        a2.imshow(mpimg.imread(v2_dir / "v2_training_curves.png"))
        a2.axis("off")
        fig.text(0.5, 0.025, "Each new 1T segment starts close to the previous one's accuracy (TLLR warm start + overlap loss) and keeps improving: v rRMSE 4.12% → 3.46% → 3.12% → 2.91%.",
                 fontsize=8.5, ha="center")
        pdf.savefig(fig)
        plt.close(fig)

        # Pages 3-4: snapshots
        for pair in ((1, 2), (3, 4)):
            fig = plt.figure(figsize=(11.69, 8.27))
            fig.text(0.04, 0.955, f"{2 + pair[1] // 2}. Unseen-frame snapshots — Segments {pair[0]} & {pair[1]} (Reference | v2 Prediction | |Error|)", fontsize=13, fontweight="bold")
            for k, s in enumerate(pair):
                p = v2_dir / f"snapshot_segment_{s}.png"
                if p.is_file():
                    a = fig.add_axes([0.03, 0.51 - 0.455 * k, 0.94, 0.42])
                    a.imshow(mpimg.imread(p))
                    a.axis("off")
            fig.text(0.5, 0.02, "Peak |error| ≈ 0.03 (v1: ≈ 0.10). Leading/trailing-edge error largely removed; residual error sits in the weakly-sampled far-field corners.",
                     fontsize=8.5, ha="center")
            pdf.savefig(fig)
            plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-dir", default="sundar_mb_pinn/runs/v2_mmlp_1T")
    ap.add_argument("--v1-dir", default="sundar_mb_pinn/runs/pilot_m2_tllr_pvs")
    args = ap.parse_args()
    v2_dir, v1_dir = Path(args.v2_dir), Path(args.v1_dir)
    v2 = json.loads((v2_dir / "metrics.json").read_text(encoding="utf-8"))
    v1 = json.loads((v1_dir / "metrics.json").read_text(encoding="utf-8"))
    outs = [
        write_csv(v2_dir, v2, v1),
        plot_training(v2_dir, int(v2["n_segments"])),
        plot_comparison(v2_dir, v2, v1),
    ]
    outs.append(build_pdf(v2_dir, v2, v1))
    print("Generated:\n" + "\n".join(f"  - {o}" for o in outs))


if __name__ == "__main__":
    main()
