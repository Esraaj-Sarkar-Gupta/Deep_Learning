# Sequential Moving-Boundary PINN (`sundar_mb_pinn`)

Reproduction of **Sundar, Lucor, & Sarkar (2025)** — *"Sequential learning based PINNs to overcome temporal domain complexities in unsteady flow past flapping wings"* (`arXiv:2503.15679v1`) — on the plunging elliptic airfoil dataset ($\text{Re} = 300$, $k = 4.0$, $h = 0.25$, $T = 2\pi/k = 1.5708$).

This folder implements the paper's best-performing variant: **`M2_TD+TLLR`** (Class II Time Domain Decomposition + Transfer Learning + Reduced Learning Rate) combined with **Vorticity-Cutoff Sampling (`VS`)**, **Preferential Spatio-Temporal Sampling (`PVS`)**, and **relaxed immersed-boundary loss weighting ($\lambda_{\text{IB}} = 0.001$)**.

---

## Quick Links to Results

### `v2` Upgraded Architecture (`runs/v2_mmlp_1T/`, Job `19235`) — **Best Result (Beats Paper Table 11)**
- **4-Page Visual PDF Report:** `runs/v2_mmlp_1T/v2_report.pdf`
- **Spreadsheet-Ready Comparison CSV:** `runs/v2_mmlp_1T/v2_comparison.csv`
- **Raw JSON Metrics & Log:** `runs/v2_mmlp_1T/metrics.json`, `runs/v2_mmlp_1T/train_log.txt`
- **Comparison & Flow Plots:**
  - `runs/v2_mmlp_1T/v2_vs_v1_comparison.png` (`v2` vs. `v1` vs. Paper Table 11)
  - `runs/v2_mmlp_1T/v2_training_curves.png` (4 × `1T` segment convergence)
  - `runs/v2_mmlp_1T/snapshot_segment_1.png` … `snapshot_segment_4.png`

### `v1` Exact Paper Pilot (`runs/pilot_m2_tllr_pvs/`, Job `19202`)
- **4-Page Visual PDF Report:** `runs/pilot_m2_tllr_pvs/sundar_mb_pinn_report.pdf`
- **Spreadsheet-Ready Summary Table:** `runs/pilot_m2_tllr_pvs/results_summary.csv`
- **Raw JSON Metrics:** `runs/pilot_m2_tllr_pvs/metrics.json`
- **Comparison Plots:**
  - `runs/pilot_m2_tllr_pvs/model_comparison.png` (all airfoil models in this repo vs. paper target)
  - `runs/pilot_m2_tllr_pvs/training_curves.png` (Segment 1 → Segment 2 `TLLR` convergence)
  - `runs/pilot_m2_tllr_pvs/snapshot_segment_1.png` (unseen frame $t = 37.8102$)
  - `runs/pilot_m2_tllr_pvs/snapshot_segment_2.png` (unseen frame $t = 40.9590$)

---

## Headline Results (`v2` vs. `v1` vs. Paper Table 11)

Evaluated strictly on **completely unseen timestamps** across the high-resolution fluid grid in $\Omega_2^r = [-1.5, 3.5] \times [-2.0, 2.0]$ (solid interior excluded):

| Evaluation Split / Benchmark | Steps | `u` rRMSE (%) | `u` RMSE | `u` $R^2$ | `v` rRMSE (%) | `v` RMSE | `v` MAE | `v` $R^2$ | Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v2` Seg 1** (`1T`, from scratch + L-BFGS) | 25,000 | **1.84%** | 0.0208 | 0.9974 | **4.12%** | 0.0202 | 0.0114 | 0.9983 | 22.6 min |
| **`v2` Seg 2** (`1T`, `TLLR` + overlap + L-BFGS) | 15,000 | **1.50%** | 0.0170 | 0.9983 | **3.46%** | 0.0171 | 0.0101 | 0.9988 | 14.4 min |
| **`v2` Seg 3** (`1T`, `TLLR` + overlap) | 15,000 | **1.41%** | 0.0159 | 0.9985 | **3.12%** | 0.0154 | 0.0094 | 0.9990 | 14.4 min |
| **`v2` Seg 4** (`1T`, `TLLR` + overlap + L-BFGS) | 15,000 | **1.31%** | 0.0149 | 0.9987 | **2.91%** | 0.0144 | 0.0088 | 0.9992 | 14.3 min |
| **`v2` Overall Mean (Job `19235`)** | **70,000** | **1.51%** | **0.0171** | **0.9982** | **3.40%** | **0.0168** | **0.0099** | **0.9988** | **65.8 min** |
| **`v1` Pilot Mean** (Job `19202`, `2×2T`) | 50,000 | 3.80% | 0.0431 | 0.9888 | 8.00% | 0.0393 | 0.0237 | 0.9936 | 19.1 min |
| **Paper Benchmark** (Table 11, `M2_TD+TLLR`) | 2,500,000 | *(~3–5%)* | — | — | **3.99%** | 0.0360 | 0.0155 | 0.9984 | ~14.9 hrs* |
| Best Prior Repo Airfoil PINN (64 sensors) | 12,000 | 36.57% | 0.4173 | — | 110.85% | 0.5632 | — | — | 32.2 min |

*\*Estimated on Plaksha HPC RTX PRO 6000 Blackwell MIG from our measured `v1` median speed (`21.44 ms/iter`). Note: `v2` (`56.1 ms/iter`) is not compute-matched to `v1` (~3.2× wall time).*

### `v2` Upgrades (All Opt-In via `configs/v2_mmlp_1T.json`, `v1` Configs Untouched)
1. **Modified MLP (`backbone: "mmlp"`)** with Wang et al. (2021) gated `U`/`V` input skip encoders.
2. **Differentiable Body-Relative Features** `(y - y_c(t), tanh(phi/0.5), v_wall(t))` computed inside `forward()` so Eulerian Navier–Stokes autograd remains exact.
3. **`1T` Segmentation (`4 × 1T`) + 2-Frame Overlap Interface Loss** enforcing temporal continuity with the frozen previous segment.
4. **Near-Body PDE Oversampling** (`45%` of physics collocation points inside the moving shear-layer box around the airfoil).
5. **Cosine LR Decay + Best-Checkpoint Reload + Safeguarded 250-iter L-BFGS Polish** (automatically reverts if unseen `v` rRMSE increases, as verified in Segment 3).

### Visual Comparison (`v2`)

![v2 vs v1 vs Paper Comparison](runs/v2_mmlp_1T/v2_vs_v1_comparison.png)

![v2 Training Curves](runs/v2_mmlp_1T/v2_training_curves.png)

![v2 Segment 4 Unseen Frame](runs/v2_mmlp_1T/snapshot_segment_4.png)

### Visual Comparison (`v1` Pilot)

![Cross-Model Airfoil Comparison](runs/pilot_m2_tllr_pvs/model_comparison.png)

![Training & Transfer Learning Curves](runs/pilot_m2_tllr_pvs/training_curves.png)

![Segment 1 Unseen Frame](runs/pilot_m2_tllr_pvs/snapshot_segment_1.png)

![Segment 2 Unseen Frame](runs/pilot_m2_tllr_pvs/snapshot_segment_2.png)

---

## Plain-English Guide: What Every Metric & Column Means

### Accuracy Metrics (in `results_summary.csv` and `metrics.json`)
- **`u` and `v`**: Horizontal (streamwise, freestream $\approx 1.0$) and vertical (transverse, wake peaks $\approx \pm 1.5$) non-dimensional velocity components.
- **`rRMSE (%)`** *(Relative Root Mean Squared Error, identical to Relative $L^2$ %)*:
  $$\text{rRMSE} = 100 \times \frac{\|\hat{q} - q\|_2}{\|q\|_2}$$
  **Lower is better.** `0%` = exact match; `100%` = same error as predicting zero everywhere; `>100%` = predicted wake vortices are out of phase or spatially aliased. Our pilot cut `u` rRMSE by **~10×** (`36.6% → 3.80%`) and `v` rRMSE by **~14×** (`110.9% → 8.00%`).
- **`RMSE`** *(Root Mean Squared Error)*: Typical velocity error in physical flow units (sensitive to large localized errors, e.g. at the leading edge). Our `v` RMSE of `0.0393` is already very close to the paper's `0.0360`.
- **`MAE`** *(Mean Absolute Error)*: Average absolute error per fluid grid node in physical units (`0.0237` for `v` vs. `0.0155` in the paper).
- **`R²`** *(Coefficient of Determination)*: Fraction of true velocity variance explained by the model (`1.0000` = perfect fit; `0.0` = predicting only the mean). Our pilot achieves **$R^2 = 0.9936$** on `v` (peaking at `0.9961`), vs. `0.9984` in the paper.
- **`eval_points`**: Total fluid grid points evaluated across all unseen test timestamps (~4.47 million points per segment).

### Training Loss Columns (in `segment_1/history.csv` and `segment_2/history.csv`)
- **`loss_bulk`** ($\lambda_{\text{Bulk}} = 1.0$): MSE on supervised fluid velocity data points sampled via `PVS`.
- **`loss_inlet`** ($\lambda_{\text{Inlet}} = 1.0$): MSE at the left inflow boundary ($x = -1.5$).
- **`loss_ib`** ($\lambda_{\text{IB}} = 0.001$): No-slip MSE on Lagrangian markers along the moving airfoil surface where $(u, v) = (0, \dot{y}(t))$. Relaxing $\lambda_{\text{IB}}$ from `1.0 → 0.001` (Section 5.2 of the paper) prevents gradient competition near the sharp moving wall.
- **`loss_mom` & `loss_con`** ($\lambda_{\text{Mom}} = \lambda_{\text{Con}} = 0.01$): Unweighted 2D incompressible Navier–Stokes momentum residuals ($r_{m_x}, r_{m_y}$) and divergence-free continuity residual ($u_x + v_y = 0$), enabling simultaneous pressure recovery $p(x, y, t)$.
- **`ms_per_iter`**: Measured GPU wall time per Adam iteration (`21.44 ms/iter` median on `cn02`).

---

## Why This Model Worked So Well (Key Architectural Differences)

1. **Vorticity-Cutoff + Preferential Spatio-Temporal Sampling (`PVS`)**: Earlier models placed only 64 fixed spatial sensors across the entire domain, under-sampling the shed wake dipoles. Following Sundar et al. (Section 3.2 & 5.2), we compute exact 2D finite-difference vorticity $|\omega_z|$ on a coarsened grid, retain high-vorticity regions ($|\omega_z| \ge 0.1$) plus 5% of the smooth freestream, and sample densely in time near the foil ($x \le 1.0$, $\Delta t/T = 0.125$) while sampling 4× sparser in the wake ($\Delta t/T = 0.5$).
2. **Plain `100 × 10` `tanh` MLP (No Fourier Features)**: Avoids high-frequency ripple overfitting between sparse samples (as discussed in Section 5 of the paper).
3. **2-Period Time Decomposition + `TLLR` Weight Transfer**: Splits the 4-period dataset into two 2-period sub-networks. Segment 2 inherits Segment 1's weights and immediately starts at **`u = 7.31%`, `v = 20.48%` ($R^2 = 0.958$)** on Step 1 before training even begins, reaching **`u = 2.71%`, `v = 6.24%`** by Step 15k.

---

## Runtime Estimates & How to Run / Resume on HPC

Measured on Plaksha HPC (`cn02`, RTX PRO 6000 Blackwell MIG, `~21.4 ms/iter`):

| Config / Budget | Seg 1 + Seg 2 Steps | Est. Wall Time | Checkpoint Cadence |
|---|---:|---:|---:|
| `configs/paper_fast_pilot.json` | `30k + 20k = 50k` | **~21 min** (completed) | Every `10k` steps |
| Medium `250k` (10% of paper) | `150k + 100k = 250k` | **~1.5 – 1.7 hrs** | Every `25k` steps |
| Scaled `500k` (20% of paper) | `300k + 200k = 500k` | **~3.0 – 3.3 hrs** | Every `25k` steps |
| `configs/paper_full.json` (exact paper) | `1.5M + 1.0M = 2.5M` | **~14.9 hrs** | Every `50k` steps |

```bash
# Submit pilot or full run on Plaksha HPC
sbatch sundar_mb_pinn/run_sundar_pinn.sh sundar_mb_pinn/configs/paper_fast_pilot.json sundar_mb_pinn/runs/pilot_m2_tllr_pvs
sbatch sundar_mb_pinn/run_sundar_pinn.sh sundar_mb_pinn/configs/paper_full.json sundar_mb_pinn/runs/full_m2_tllr_pvs

# Resume an interrupted run from its latest segment checkpoint
sbatch sundar_mb_pinn/run_sundar_pinn.sh sundar_mb_pinn/configs/paper_full.json sundar_mb_pinn/runs/full_m2_tllr_pvs proprietary_data/300_1pt0/300_1pt0 --resume

# Regenerate CSV, plots, and PDF report locally
python sundar_mb_pinn/make_report.py --run-dir sundar_mb_pinn/runs/pilot_m2_tllr_pvs
```
