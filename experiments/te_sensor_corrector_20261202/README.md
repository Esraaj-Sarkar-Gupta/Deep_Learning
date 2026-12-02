# Re 300 sensor-encoder trailing-edge correction pilot

**Decision: retain the frozen encoder. This sensor-only local correction did not earn an improvement.** All ten trained checkpoint candidates worsened cycle-three selection error, so the predeclared rule selected the zero-correction checkpoint. The selected specialist is therefore exactly the base, not an improved trained model. No GPU was used.

Work is in a normal checkout of `Esraaj-Sarkar-Gupta/Deep_Learning`, branch `generalizeable_model`, commit `a9afa1df5426fe57c1fac6073d319a3464490142`. The uncommitted experiment is independent of the earlier segmented-PINN study.

## Base identity and observation access

The supplied local handoff was found in `PINN/airfoil_later_cycle.py` and `PINN/runs/airfoil_local/later_cycle/` in the parent project. Its fourth-cycle nonsensor scores reproduce as **1.00471954% u and 2.01064920% v**, within 0.0001 percentage points of the recorded results. Predictions at all three probes match the handoff's `FrozenEncoder` loader exactly (maximum u/v delta **0.0**, all 257 frames). See [probe parity](pilot_001/reference_probe_parity.json) and [base reproduction](base_reproduction/base_reproduction_metrics.csv).

This is a 128-input sensor-observation MLP (64 sensors, two velocities), followed by a rank-16 POD decoder. The checkpoint provides sensor-specific observation means/scales, coefficient scale, field mean and spatial modes. Outputs are physical lab-frame u/v. There is no additional PINN coordinate scaling, pressure decoder or Navier–Stokes training loss.

The base POD modes and coefficient-fitting targets used **dense CFD fields from cycles one and two**, and its epoch was selected with dense cycle-three validation. The correction fitting uses **only the same 64 sensor velocities in cycles one and two**. Dense cycle-three fields select the correction region and checkpoint. Cycle-four nonsensor truth is used only for scoring; same-frame velocities at all 64 sensors remain available to the base at inference. This is **same-case, later-cycle sparse reconstruction with dense training history**, not unsupervised learning from 64 sensors and not forecasting without current sensors. The published base-score reproduction is a read-only fourth-cycle check; no correction choices use its errors.

## Geometry, support and synthetic checks

The archive's `convert_add_body_position.py` defines `xb=0`, `yb=0.25*sin(4*t)`, with `t=solver_step*0.0002`. Its plotting script uses ellipse semi-axes 0.5 and 0.0625 without pitch. The instantaneous trailing edge is `(0.5, 0.25*sin(4*t))`. The three probes remain fixed in the lab frame, at the nearest nonsensor nodes to `(0.57,0)`, `(1.5,0)` and `(4,0)`; actual node coordinates are in the probe parity file.

The original prepared coordinates and swept-body fluid exclusion are used verbatim. Cycle-three total u+v SSE selects the trailing-edge neighborhood over the predeclared near-wake and downstream candidates; [selection record](pilot_001/region_selection.json). The core is `x/c in [0.25,0.80]`, `abs((y-yb)/c)<=0.30`. A 0.10 chord quintic taper yields compact support `x/c in (0.15,0.90)`, `abs((y-yb)/c)<0.40`. The blend zone is support outside the core. The product gate is C2.

The correction MLP is `4 -> 32 -> 32 -> 2` with tanh, 1,282 parameters. It receives scaled body-relative x/y and sine/cosine of plunge phase. Its output layer starts at zero. The corrected field is `base + gate * correction`. It has no extra access to dense fitting velocities or test fields. [Synthetic smoke](pilot_001/synthetic_smoke.json) verifies zero initial correction, exact outside-support identity after optimizer updates, moving geometry and zero first/second gate derivatives at support boundaries. The real-model initial delta and final outside-support delta are also exactly zero.

## Supervision check and pilot

Only **one distinct sensor**, node **143860** at approximately `(0.522,-0.0519993)`, enters the gate over a cycle. It is covered at every phase: **0% of the cycle lacks a sensor**, on a 4,096-phase grid. Its gate weight ranges from **0.99992246 to 1.0**. [Coverage summary](pilot_001/coverage.json) reports 16 phase bins; [phase-level record](pilot_001/sensor_phase_coverage.csv) reports every sampled phase. This is temporal coverage at one location, not spatial coverage of the correction region.

This finding was surfaced before the bounded pilot. No physics loss is introduced: the frozen grid-indexed POD decoder does not supply a differentiable continuous coordinate/pressure field. Treating its node-index output as an earlier PINN residual would change the problem and give invalid derivatives. The limited supervision justified only a small CPU pilot.

Seed **20261202**; **500 full-sensor optimizer steps**, Adam lr **0.001**; **4 CPU threads**; fitting runtime **7.719 seconds** (excludes reproduction, regional analysis and final scoring). Fitting uses 128 frames (cycles one and two). Cycles are period-length windows anchored to the first saved timestamp, with period pi/2; cycle three is frames 128–191, cycle four is frames 192–255. Frame 256 lies beyond the four complete windows and is unused. These are same-case periods, not independent cases.

Checkpoint selection: minimum physical u+v MSE over a fixed seeded sample of 1,024 nonsensor nodes in the union of cycle-three gate support, across all 64 cycle-three frames. Check every 50 steps, include step zero, and choose the earliest minimum. No test residual enters selection. Initial/selected dev MSE is **0.00042992712**. Step 500 reaches **0.00048748235**, about **13.39% worse**. Selected step: **0**. [Training history](pilot_001/training.csv), [pilot metadata](pilot_001/pilot.json), [selected checkpoint](pilot_001/specialist.pt).

The base encoder file is untouched. Its SHA-256 and the selected checkpoint hash, locked before final scoring, are in [provenance](pilot_001/provenance.json). The specialist checkpoint stores the correction and metadata; it requires the separately frozen encoder referenced there.

## Cycle-four comparison

All methods use the same 64 frames and 300,020 nonsensor nodes. Errors weight each grid node equally, not physical area. The selected specialist is identical to the base in every row below. Values are relative L2 percentages; full RMSE values and sample counts are in [comparison metrics](pilot_001/comparison_metrics.csv).

| Region | Base/selected specialist u | Base/selected specialist v | Fixed blend u | Fixed blend v |
|---|---:|---:|---:|---:|
| Trailing-edge core | 3.4630% | 4.4166% | 58.2888% | 90.6502% |
| Blend zone | 1.1881% | 2.1318% | 28.1130% | 58.6245% |
| Near wake | 0.8557% | 1.6416% | 7.9439% | 20.7529% |
| Downstream | 0.1581% | 0.5420% | 0.1581% | 0.5420% |
| Full field | 1.0047% | 2.0106% | 15.6629% | 35.4039% |

The fixed blend is a **new, untuned comparator**: `base + gate*(linear_sensor_interpolation - base)`, reusing the specialist's cycle-three-selected gate. It uses Delaunay interpolation with nearest-sensor fallback outside the hull. It is **not Chat A's earlier segmented-PINN blend**, and does not establish a result against any optimized encoder-specific blend. Pure interpolation is also scored in the CSV: full-field **28.2508% u, 83.2140% v**. No specialist retraining or retuning occurred after inspecting these results.

At the fixed trailing-edge probe, cycle-four CFD minimum v is **-1.395810** at time **41.8200**. Base and selected specialist predict **-1.365066 at that true trough time**; their own minimum is **-1.400987 at 41.7954**, one saved interval earlier. The blend's own minimum is **-1.037718**, which attenuates the negative trough. See [trough metrics](pilot_001/comparison_trough.csv), [probe series](pilot_001/comparison_probes.csv) and [probe plot](pilot_001/cycle4_probe_comparison.png).

Temporal segment-join errors are **not applicable**: this replacement encoder has one instantaneous sensor-conditioned map and no per-segment checkpoints or routing boundaries. The reported cycle-four errors do not pool artificial temporal joins with within-segment errors. The old segmented-PINN join analysis and spatial manifest are not used.

**Use the frozen encoder.** The sensor-only correction did not improve it, and the particular fixed interpolation blend severely degrades it. A selected zero correction beating that blend is not evidence that local training buys accuracy. One sensor location leaves the spatial form of the correction poorly constrained; this pilot supports stopping rather than extending the same fit with more GPU steps.

## Commands

From this checkout's root (PowerShell), the commands actually run were:

```powershell
python experiments/te_sensor_corrector_20261202/core.py
python experiments/te_sensor_corrector_20261202/run.py --data ../PINN/runs/airfoil_local/prepared.npz --encoder ../PINN/runs/airfoil_local/later_cycle/frozen_encoder.pt --protocol ../PINN/runs/airfoil_local/later_cycle/protocol.json --out experiments/te_sensor_corrector_20261202/base_reproduction --reproduce-only
python experiments/te_sensor_corrector_20261202/run.py --data ../PINN/runs/airfoil_local/prepared.npz --encoder ../PINN/runs/airfoil_local/later_cycle/frozen_encoder.pt --protocol ../PINN/runs/airfoil_local/later_cycle/protocol.json --out experiments/te_sensor_corrector_20261202/pilot_001 --steps 500
python experiments/te_sensor_corrector_20261202/compare.py --data ../PINN/runs/airfoil_local/prepared.npz --encoder ../PINN/runs/airfoil_local/later_cycle/frozen_encoder.pt --pilot experiments/te_sensor_corrector_20261202/pilot_001
```

Use [commands.ps1](commands.ps1) for a full replay into new directories. It refuses to overwrite the completed pilot. Python used was 3.14.7, PyTorch 2.13.0+cpu; NumPy and Matplotlib are required. No Slurm allocation or new package installation was needed. To score another externally frozen blend later, keep this specialist checkpoint unchanged and compare that blend on exactly the same cycle-four node/frame IDs; do not fit to the resulting test errors.
