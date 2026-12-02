# Matched pooled-model continuity ablation

## Decision

Continuity improves spatial consistency and full-field v accuracy, but worsens hidden-sensor v and slightly worsens full-field u. Neither pooled variant beats the matched phase baseline. Treat this as a mixed accuracy result, not an overall denoising success. Divergence RMS falls by **84.05%**. This is an incompressibility-regularized model, not a verified full Navier–Stokes PINN. The result is a bounded one-seed, one-weight pilot on a previously inspected periodic same-case benchmark.

## Clean cycle-four scores

| Model | Hidden RMSE u / v | Hidden L2 % u / v | Field RMSE u / v | Field L2 % u / v |
|---|---:|---:|---:|---:|
| data_only | 0.1727 / 0.2568 | 15.8903 / 71.9519 | 0.3759 / 0.5556 | 33.1458 / 115.8507 |
| physics | 0.1704 / 0.2922 | 15.6809 / 81.8865 | 0.3785 / 0.5003 | 33.3726 / 104.3075 |
| sensor_phase (previous matched reference) | 0.0092 / 0.0053 | 0.8486 / 1.4876 | 0.3202 / 0.3990 | 28.2305 / 83.1997 |
| spatial (previous matched reference) | 0.2734 / 0.2579 | 25.1566 / 72.2595 | 0.3475 / 0.4234 | 30.6375 / 88.2806 |
| training_mean (previous matched reference) | 0.2526 / 0.3569 | 23.2398 / 99.9944 | 0.3476 / 0.4796 | 30.6494 / 100.0013 |

| Region | Data-only L2 % u / v | Continuity L2 % u / v | Data-only RMSE u / v | Continuity RMSE u / v |
|---|---:|---:|---:|---:|
| trailing_edge | 55.9501 / 101.3152 | 56.4078 / 92.6205 | 0.7438 / 0.7843 | 0.7499 / 0.7170 |
| near_wake | 39.7301 / 113.4091 | 39.3623 / 108.9407 | 0.5055 / 0.8369 | 0.5009 / 0.8039 |

The previous matched phase, interpolation and mean scores are reused from their preserved results, not refitted. Identical original case-file hashes, sensor IDs and evaluation points make these references directly comparable. Ridge remains a hidden-sensor-only reference (5.9252% u / 17.9865% v); raw hidden noisy readings are an extra-information noise reference (1.1387% / 5.0382%), not an available reconstruction input. Previous dense-supervised encoder and dense phase lookup are not matched sensor-only baselines and are not used here.

## Matching and supervision

Both models have 2,482 parameters and identical initialization, shared token MLP 4→32→16, mean pooling and tanh decoder 20→32→32→2. Train cycles 1–2 (128 frames), development cycle 3 (64), test cycle 4 (64); original 64 sensor IDs, reveal 48/hide 16, both velocity components removed for hidden sites. Both use the original saved 16/4/5 training/development/test mask/noise draws, seed 20261202, identical seed-487 batch sequence, AdamW lr .002 and weight decay .0001, batch 32, 3,000 updates. Checkpoint selection is minimum noisy development hidden-sensor MSE every 100 steps including step zero. Both selected step 3000; no clean target or dense-field score selects weights/checkpoints.

Only noisy sensor targets supervise fitting. Clean training-sensor standard deviations originally calibrated sigma_u=0.0125951741 and sigma_v=0.0176291964; normalization is from the original noisy training bank. The added physics uses **coordinates only** from the fluid crop and training-frame phases, never dense velocity targets. Each case gets 32 independently sampled fluid collocation nodes per update (seed 8801). These are outside the swept ellipse. Complete matching, source hashes and checkpoint locks are in [protocol.json](results/protocol.json); unchanged original normalization/config/case banks live in the [previous experiment](../sensor_denoising_20261202/README.md). Primary controls reproduce its checkpoint parameters exactly (maximum difference 0) and its clean metrics numerically.

Data-only objective: mean((predicted u,v − noisy hidden u,v)²). Physics objective adds **0.01 mean((du/dx+dv/dy)²)**, fixed before final evaluation. Budget is matched by optimization updates, not wall-clock time. The scalar coefficient is tied to these stored chord/velocity conventions and is not claimed universal.

## Physics verification and exclusions

The documented flow is 2-D incompressible. Spatial continuity requires neither pressure nor viscosity, and zero divergence is preserved under the existing common velocity/chord units. Autograd differentiates physical de-normalized u,v with respect to **raw lab x,y**, through decoder coordinate scaling x/6,y/1.5. The frame latent, sensor observations and phase are held fixed in query-coordinate differentiation; trainable encoder/decoder parameters still receive gradients through the divergence objective. No temporal derivative is taken. The analytic divergence-free test yields zero; finite-difference versus decoder autograd differs by only 5.54e-5 or less. See [smoke.json](results/smoke.json).

Archive converter/plot metadata confirm ellipse axes (0.5,0.0625), laboratory coordinates/velocities, and y_b=.25 sin(4t), hence prescribed translation v_b=cos(4t). A training-only raw-frame diagnostic gives fluid finite-difference divergence RMS 0.003936 away from the body; this is a source-consistency check, not an exact discretized solver residual or training target. Near-wall stored samples are not exact boundary nodes and do not verify a no-slip condition. **Wall loss is disabled.** Viscosity/pressure conventions and the physical unsteady derivative of a same-frame sensor-conditioned decoder are not sufficiently verified, so momentum/vorticity losses are also disabled. Fixed-context query time differentiation alone would omit the evolving-latent contribution and is not asserted to be the physical time derivative.

[physics_verification.json](results/physics_verification.json) records archive source hashes and raw checks. A preliminary continuity-plus-assumed-wall trial was trained, then its evaluation was interrupted when boundary verification proved insufficient. It is preserved separately in [preliminary_wall_assumption/](preliminary_wall_assumption/) and excluded from this primary comparison and all conclusions; no test-score retuning followed. The primary continuity weight remained 0.01.

## Consistency, controls and costs

On the same 10,240 deterministic test collocation queries, divergence RMS is 3.473442 data-only versus 0.553959 continuity. This is a point-sampled spatial consistency diagnostic, not a guarantee throughout the field. Hypothetical rigid-wall mismatches are saved but cannot establish boundary accuracy against unverified wall data.

Wrong-frame controls preserve visible IDs, target phase/query frame and exact additive noise, substituting readings from test slot (slot+16) mod 64. Their joint-RMSE ratios (wrong/correct) are 1.2180 hidden / 1.0035 field for data-only and 1.2143 / 1.0209 for continuity. Input sensitivity alone is not useful denoising. Permutation invariance and hidden-target mutation checks pass. Checkpoints are hash-locked before clean scoring and unchanged afterwards.

CPU, four Torch threads: training took 8.966s data-only and 18.156s continuity. Checkpoint sizes are 15,395 / 14,911 bytes. Median resident full-field inference (including one encoding, chunked decoding; excluding loading/scoring) is 58.31 / 50.41 ms over 300,020 nonsensor fluid nodes, chunk 16,384. Training budget does not include smoke tests, source verification or final evaluation. No GPU/Slurm job was used.

## Aggregation and limitations

Relative L2 is 100 sqrt(sum(error²)/sum(truth²)), per component across identical points, frames and draws; RMSE is sqrt(mean(error²)) in stored velocity units. Equal node weights, not area weights. Field scoring uses all original 300,020 nonsensor fluid nodes, without changing coverage between models. Moving trailing-edge region: .25≤x<.8, |y−.25 sin(4t)|≤.3; near wake: .8≤x<2.5, |y|≤.6. Low reference v norms can enlarge percentages, so RMSE is reported alongside L2. [metrics.csv](results/metrics.csv) separates SD across five draws from SD across 64 frames; [draw_metrics.csv](results/draw_metrics.csv) and [frame_metrics.csv](results/frame_metrics.csv) retain those aggregations. This is one periodic trajectory with prior cycle-four inspection, not unseen-event or unseen-case generalization. Development loss was still falling at step 3,000; no convergence or universal claim about physics is warranted.

![Where continuity gains or loses against data-only](results/gain_loss_map.png)

## Runnable commands

From the project root, preserve existing outputs by choosing a new output directory:

```powershell
python specialist-checkout/experiments/pooled_physics_20261202/run.py --out specialist-checkout/experiments/pooled_physics_20261202/reproduction
python specialist-checkout/experiments/pooled_physics_20261202/verify_source.py
python specialist-checkout/experiments/pooled_physics_20261202/summarize.py
```

The last two commands inspect/build the original completed results. To evaluate the saved primary checkpoints without training:

```powershell
python specialist-checkout/experiments/pooled_physics_20261202/evaluate.py --checkpoints specialist-checkout/experiments/pooled_physics_20261202/results --out specialist-checkout/experiments/pooled_physics_20261202/evaluation_replay
```

Requires Python, NumPy, Torch and Matplotlib, plus preserved source prepared data, protocol and case banks. Output creation refuses an existing directory. Source scripts and existing results are preserved. Selected checkpoints: [data_only.pt](results/data_only.pt), [physics.pt](results/physics.pt). Exact active loss config: [config.json](results/config.json). Completion checks: [final_checks.json](results/final_checks.json).
