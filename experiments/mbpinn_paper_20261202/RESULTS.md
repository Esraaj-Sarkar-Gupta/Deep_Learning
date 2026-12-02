# First moving-boundary PINN comparison

## Three answers

1. **Did it beat temporal interpolation?** On the preregistered primary vertical-velocity aggregate: M0 **No**, M2 TD+TL **No**. Compare component and regional results below; this verdict does not imply pressure accuracy.
2. **Did sequential TD+TL improve on M0 at matched total updates?** **Yes** for primary v error. Each method received 1,200 updates with identical batch counts and observed arrays. Measured times differ (75.16s M0; 54.65s M2 total), so this is matched update count, not exactly matched elapsed seconds. A TD-without-TL ablation was not run: any difference belongs to the decomposition-plus-transfer package and cannot isolate transfer alone.
3. **Which deviations matter most?** Our Re=300,h=.25,k=4 case differs from the published periodic Re=500 case; the pilot is dramatically shorter; local time scaling, tanh/Xavier, minibatches and loss weights include documented defaults; observations are only approximately phase-aligned; vorticity-biased sampling is omitted; scoring excludes the swept-solid strip. Original solver input and reference pressure are unavailable. These prevent a claim of reproducing published scores.

## Main common-fluid comparison

| Method | RMSE u / v | Relative L2 % u / v | Mean snapshot rRMSE % u / v |
|---|---:|---:|---:|
| interpolation | 0.2354 / 0.3755 | 20.7548 / 78.2462 | 19.5821 / 74.8844 |
| M0 | 0.3309 / 0.4514 | 29.1748 / 94.0701 | 29.0654 / 93.3474 |
| M2 | 0.2986 / 0.4275 | 26.3296 / 89.0930 | 26.1417 / 89.1173 |

Both components are scored at 297,229 common swept-safe fluid nodes per frame (99.049% of 300,084 prepared nodes), over 124 withheld frames. All primary timestamps lie strictly between observed snapshots. The observation grid contains 18,802 bulk nodes and 118 inlet nodes per observed snapshot. Global relative L2 and arithmetic mean of frame-wise relative RMS ratios are both reported; they are not assumed interchangeable. RMSE is in stored velocity units. Dense velocity fields at withheld times are never fitted or used for checkpoint selection. This is temporal reconstruction from bulk observations, not the earlier sparse live-sensor benchmark.

| Region | Method | RMSE u / v | Relative L2 % u / v |
|---|---|---:|---:|
| near_body | interpolation | 0.3774 / 0.5548 | 33.6149 / 98.4717 |
| near_body | M0 | 0.5289 / 0.5831 | 47.1135 / 103.4949 |
| near_body | M2 | 0.5128 / 0.5832 | 45.6827 / 103.5300 |
| wake | interpolation | 0.3353 / 0.5531 | 26.3470 / 75.7318 |
| wake | M0 | 0.3937 / 0.6776 | 30.9348 / 92.7836 |
| wake | M2 | 0.3736 / 0.6161 | 29.3538 / 84.3589 |

Full machine-readable outputs: [metrics.csv](pilot/metrics.csv), [frame_metrics.csv](pilot/frame_metrics.csv), [manifest.json](pilot/manifest.json), [evaluation_protocol.json](pilot/evaluation_protocol.json).

## Physics and interface diagnostics

| Method | Divergence RMS | x/y momentum residual RMS | Analytic wall RMSE u / v |
|---|---:|---:|---:|
| M0 | 0.49577 | 0.44649 / 0.59699 | 0.13801 / 0.22975 |
| M2 | 0.42044 | 0.53493 / 0.83120 | 0.09790 / 0.10219 |

Diagnostics use identical deterministic spatial/time queries for both models and the analytic moving-wall velocity; these are constraint violations, not pressure-reference error. No pressure error can be reported: the fifth archive scalar remains unidentified. Gauge is the documented soft point constraint p(6,1.5,t)=0. Independent segment gauges are not aligned to unknown CFD pressure.

At t=37.7856, the RMS jump between M2's two networks is u/v/p = 0.11343 / 0.12277 / 0.14641. The router uses the later network at that shared endpoint. No smoothing hides this discrepancy, and no interface penalty was added. Adjacent withheld times are reported separately:

| Model | Adjacent withheld frame | u L2 % | v L2 % | v RMSE |
|---|---:|---:|---:|---:|
| interpolation | 63 | 4.0357 | 13.8953 | 0.0704 |
| M0 | 63 | 31.9411 | 98.2796 | 0.4982 |
| M2 | 63 | 23.2644 | 75.1896 | 0.3812 |
| interpolation | 65 | 4.0697 | 14.1312 | 0.0722 |
| M0 | 65 | 32.2398 | 95.3191 | 0.4871 |
| M2 | 65 | 18.3612 | 61.3216 | 0.3133 |

## Training, memory and inference

| Method / network | Updates | Fit seconds | Parameters | Checkpoint bytes |
|---|---:|---:|---:|---:|
| M0 / 0 | 1200 | 75.161 | 91603 | 375186 |
| M2 / 0 | 600 | 27.239 | 91603 | 375186 |
| M2 / 1 | 600 | 27.413 | 91603 | 375186 |

M2 retains two 91,603-parameter models (183,206 stored trainable parameters) and evaluates the routed one. The maximum whole-process resident peak recorded during fitting was 890.5 MiB, including runtime/data preparation; this is not a network-only allocation. Timing varies with CPU load and cache state. Resident chunked inference timings are in [inference.json](pilot/inference.json).

- M0 segment 0: logged total loss 3.80026 → 0.45652; last three logged values 0.48260, 0.44252, 0.45652.
- M2 segment 0: logged total loss 3.79346 → 0.26664; last three logged values 0.29141, 0.27664, 0.26664.
- M2 segment 1: logged total loss 0.25273 → 0.13656; last three logged values 0.17410, 0.16114, 0.13656.

Logged losses are stochastic minibatch observations, not a held-out convergence certificate. At this short budget both methods remain undertrained; declining endpoint losses warrant a longer preregistered budget rather than a claim of converged superiority. Final weights were retained without inspecting withheld errors. Actual sequential transfer deltas were zero; every checkpoint's hash was locked before scoring and unchanged afterwards. See [training_cost.json](pilot/training_cost.json), [smoke.json](pilot/smoke.json), [final_checks.json](pilot/final_checks.json).

Using measured CPU throughput only, a rough linear extrapolation is 26.1 CPU-hours for the 1.5M-update M0 and 19.0 CPU-hours for the equal-total M2. These are projections, not measured full runs; GPU throughput must be benchmarked on the target Slurm node. The original per-network preset doubles the sequential total to 3M. No production run was launched.

![CFD and model velocities with shared-scale errors](pilot/comparison.png)

![Loss histories at matched total updates](pilot/loss_curves.png)

All equations, assumptions, commands, segment convention, full presets and Slurm instructions are in [README.md](README.md). Run `python specialist-checkout/experiments/mbpinn_paper_20261202/summarize.py` from the project root to rebuild this results report after evaluation.
