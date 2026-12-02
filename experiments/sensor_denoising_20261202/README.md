# Sensor-only masked-sensor denoising pilot

## Decision

**Prioritize a transient trajectory before testing attention or a temporal window.** The zero-live-sensor periodic template is the key control in this highly periodic case. This bounded pooled pilot does not establish useful denoising beyond that reference. The best hidden-sensor baseline by clean joint RMSE is **sensor_phase**; the best field-capable baseline on the final full field is **sensor_phase**. These final rankings are descriptive, not inputs to any checkpoint selection.

The pooled model's joint RMSE is **29.08 times the best baseline at hidden sensors** and **1.31 times the best baseline on the full nonsensor field**. It does not win either task. The historical noisy sensor-phase template does reduce hidden-sensor RMSE below the raw noise level, but its full-field interpolation remains inaccurate. Regional and per-component results below take precedence over any aggregate ranking.

## Data access and split

This experiment uses the unchanged prepared Re 300 airfoil crop and the 64 sensor IDs and frame lists from the saved `later_cycle/protocol.json`. Train: cycles one and two, 128 frames. Development: cycle three, 64 frames. Final comparison: cycle four, 64 frames. The last exported frame outside those four period-length windows is unused. Original 300,020 nonsensor fluid nodes are the dense scoring set. The swept-body exclusion and coordinates are unchanged.

**No dense velocity field or clean sensor target is used to fit or select any model in this pilot.** Only historical noisy readings at the original sensor sites are used. Clean training-sensor standard deviations calibrate the prescribed synthetic noise amplitude; all actual normalization is estimated from the noisy training bank. Clean hidden-sensor and dense field values are used only after both learned artifacts are locked, for final scoring. Coordinates and prescribed phase are known inputs.

Previous cycle-four outcomes informed the project direction, so this is a **same-case benchmark**, not a new untouched research test or unseen flow case.

## Masks, noise and normalization

Each case reveals 48 complete sensor tokens and hides 16 complete sensors (both u and v). Training randomly samples cases from a fixed bank with 16 independent mask/noise draws per training frame. Development uses four frozen draws per frame; test uses five. All methods share the same cases. Visible/hidden arrays, frame IDs, noise and noisy readings are saved in [train_cases.npz](results/train_cases.npz), [dev_cases.npz](results/dev_cases.npz), and [test_cases.npz](results/test_cases.npz).

Gaussian component noise has zero mean and independent entries across sensors, components and cases. Its standard deviations are **0.01259517 u** and **0.01762920 v**, in velocity units: 5% of each component's training-sensor standard deviation. The same full 64-sensor noisy realization supplies visible inputs and noisy hidden labels; the disjoint sensor entries have independent noise. The pooled model never receives the hidden entries. The raw noisy hidden readings are shown below only as a scoring reference, not an encoder input.

Noisy training normalization: mean `[1.0572104454040527, 0.0023722979240119457]`, standard deviation `[0.2522159516811371, 0.3529367744922638]`. All seeds, draws and hyperparameters are in [config.json](results/config.json); source/split hashes and exact frame/sensor IDs are in [protocol.json](results/protocol.json).

## Model, fitting and checks

Shared token MLP: `[x/6, y/1.5, normalized noisy u, normalized noisy v] -> 32 -> 16`, tanh. Mean pooling gives one frame latent. Query decoder: `[x/6, y/1.5, sin(4t), cos(4t), latent16] -> 32 -> 32 -> 2`, tanh hidden layers, outputs de-normalized to physical u/v. Phase is the prescribed motion `yb=0.25*sin(4t)`, period pi/2. The frame latent is cached for full-field decoding in chunks of 16384.

Seed 20261202, **3000 steps**, batches of 32 cases, AdamW lr 0.002, weight decay 0.0001. Fit loss is physical masked u/v MSE against **noisy** hidden targets. There is no attention, temporal window, physics loss, dense reconstruction target, or clean-target selection.

Checkpoint: step **3000**, selected by minimum frozen noisy development masked-sensor MSE, checked every 100 steps, with step zero eligible. Fitting took **9.736 CPU seconds**; noisy dev MSE was **0.04606765**. Development error was still declining at the budget endpoint, so this is a bounded pilot, not a convergence or architectural impossibility claim.

[Smoke results](results/smoke.json) verify token-order invariance within floating-point tolerance, exact zero influence from mutating hidden target velocities, and nonzero optimization gradients. [Additional checks](results/architecture_and_checks.json) verify that mutating hidden target velocities also cannot alter ridge input features. Both hidden velocity components are zeroed in those features and an explicit 64-bit visibility mask is present. All learned artifacts were hash-locked before clean scoring and unchanged afterwards.

## Baselines and information matching

- **Spatial:** linear Delaunay interpolation from exactly the same 48 current noisy visible sensors, nearest-sensor fallback outside their hull. No obstruction constraint is added, preserving the original convention.
- **Sensor phase:** separate periodic Fourier templates for u/v at each of the original 64 sensor locations, fitted to noisy cycles one and two only. Harmonic count was selected from [2, 4, 8, 12, 16] using noisy hidden development MSE; selected **16**. It can use the same permitted historical noisy readings/labels (16 augmentation draws per training frame), and averages their information through template fitting. It uses **zero current/live sensors**. Its field version interpolates phase-predicted values from all 64 historical sites.
- **Ridge:** fixed-site hidden-sensor predictor with zero-filled normalized visible readings, explicit visibility mask, sin/cos phase and intercept. Each output's fit uses only cases where that sensor is hidden. Selected alpha **10.0** from [0.001, 0.1, 10.0] by noisy hidden development MSE. It is reported only at hidden sensors; there is no separately specified full-field decoder or dense training target.
- **Training mean:** constant componentwise mean of the noisy training-sensor bank.
- **Wrong frame:** frozen pooled model with readings from test-cycle frame slot `(slot+16) mod 64`. This is approximately a quarter-cycle phase shift. Visible IDs, query locations, target-frame decoder phase, and the exact target-case additive noise realization remain unchanged. [Source frame/phase records](results/coverage_and_wrong_frames.csv) document every case.

Wrong-frame joint RMSE / correct-input joint RMSE is **1.218x at hidden sensors** and **1.003x on the full field**. Sensitivity to inconsistent inputs does not by itself prove useful denoising: compare correct-input accuracy with phase, ridge, interpolation, and the raw noise level.

## Clean hidden-sensor scores

Every entry is `u / v`. RMSE is in velocity units; relative L2 is a percentage. Aggregate relative L2 is `100*sqrt(sum(error²)/sum(truth²))` over the same hidden points/frames/draws for every method. SD across draws aggregates over frames first. SD across frames aggregates over draws first, so the two sources are not pooled into one variability number.

| Method | Clean RMSE u / v | Relative L2 % u / v | Across-draw L2 SD (percentage points) | Across-frame L2 SD (percentage points) |
|---|---:|---:|---:|---:|
| pooled | 0.1727 / 0.2568 | 15.8903 / 71.9519 | 0.6354 / 1.5805 | 5.4081 / 9.6434 |
| wrong_frame | 0.1870 / 0.3273 | 17.2063 / 91.7024 | 0.6000 / 3.4400 | 5.1888 / 36.1789 |
| spatial | 0.2734 / 0.2579 | 25.1566 / 72.2595 | 0.4205 / 2.6719 | 7.5009 / 14.9613 |
| sensor_phase | 0.0092 / 0.0053 | 0.8486 / 1.4876 | 0.2198 / 0.2960 | 0.6564 / 1.9399 |
| ridge | 0.0644 / 0.0642 | 5.9252 / 17.9865 | 0.4024 / 1.1171 | 2.8575 / 11.2780 |
| training_mean | 0.2526 / 0.3569 | 23.2398 / 99.9944 | 0.3845 / 0.0151 | 6.2530 / 0.0848 |
| raw_noisy | 0.0124 / 0.0180 | 1.1387 / 5.0382 | 0.0174 / 0.1526 | 0.0926 / 3.2320 |

## Clean nonsensor-field scores

The primary `all` comparison includes the original fluid nodes outside the current visible hull, using the stated fallback. Every method is scored on identical points in each comparison. Moving trailing edge: `0.25<=x/c<0.8`, `abs(y-0.25*sin(4t))<=0.30`. Near wake: `0.8<=x/c<2.5`, `abs(y)<=0.60` in the lab frame. Node weighting is equal, not area-weighted.

| Method | Full-field RMSE u / v | Full-field L2 % u / v | Moving trailing-edge L2 % u / v | Near-wake L2 % u / v |
|---|---:|---:|---:|---:|
| pooled | 0.3759 / 0.5556 | 33.1458 / 115.8507 | 55.9501 / 101.3152 | 39.7301 / 113.4091 |
| wrong_frame | 0.3777 / 0.5572 | 33.3058 / 116.1796 | 55.6936 / 96.2534 | 39.9065 / 115.3797 |
| spatial | 0.3475 / 0.4234 | 30.6375 / 88.2806 | 56.9321 / 95.6725 | 37.8600 / 90.2066 |
| sensor_phase | 0.3202 / 0.3990 | 28.2305 / 83.1997 | 58.2069 / 90.6272 | 35.1700 / 87.4016 |
| training_mean | 0.3476 / 0.4796 | 30.6494 / 100.0013 | 47.8620 / 100.0004 | 38.9188 / 100.0008 |

| Method | Full-field across-draw L2 SD | Full-field across-frame L2 SD |
|---|---:|---:|
| pooled | 0.1384 / 0.5272 | 3.6673 / 7.7061 |
| wrong_frame | 0.0506 / 0.6181 | 3.7919 / 7.0971 |
| spatial | 0.2227 / 1.4480 | 3.0657 / 9.0302 |
| sensor_phase | 0.0000 / 0.0000 | 2.6897 / 11.4924 |
| training_mean | 0.0000 / 0.0000 | 0.9314 / 0.0480 |

Mean spatial hull coverage is **89.57% of hidden sites** and **99.65% of nonsensor nodes**. The historical 64-site phase decoder covers **100.00%** of nonsensor nodes in-hull. These differ because the phase template uses 64 historical sites and no live sensors, while spatial interpolation uses the visible 48. Coverage by case is saved.

For the secondary in-hull comparison, the same 48-visible hull intersection mask is applied to every method, including the 64-site phase decoder. No method-specific dropping of points is used.

| Method | Hidden common-hull L2 % u / v | Field common-hull L2 % u / v |
|---|---:|---:|
| pooled | 16.5418 / 72.0018 | 33.1895 / 115.8515 |
| spatial | 26.0723 / 71.1928 | 30.6750 / 88.2705 |
| sensor_phase | 0.8880 / 1.4761 | 28.2694 / 83.2050 |
| ridge | 6.2046 / 18.0212 | Not specified |
| training_mean | 24.1909 / 99.9955 | 30.6886 / 100.0013 |

All regional RMSEs, sample counts and variability are in [metrics.csv](results/metrics.csv); individual aggregated draws and frames are in [draw_metrics.csv](results/draw_metrics.csv) and [frame_metrics.csv](results/frame_metrics.csv). A few hidden trailing-edge frame/region intersections have no target sites; frame variability there uses only nonempty intersections, rather than fabricating zero errors.

## Gains, losses and cost

[Gain/loss map](results/gain_loss_map.png) plots pooled minus baseline pointwise RMSE over all 64 test frames and five draws. Blue means the pooled model is better; red means worse. The comparator **sensor_phase** was selected before dense scoring using noisy development hidden-sensor MSE among field-capable baselines. It was not chosen or tuned from the dense map. Its spatial decoder can still have large errors between sensor sites despite accurate hidden-sensor templates.

The pooled model has **2,482 parameters** and its selected checkpoint is **14,701 bytes**. Full-field single-frame resident inference median is **77.677 ms** on CPU/four Torch threads, including encoding and chunked decoding, excluding file loading and metric computation. Seven repetitions are retained after two warm-ups. During the five-draw evaluation, cached encoding averaged **0.0252 ms/case**, decoding **90.418 ms/case**. [Cost/repeats](results/cost.json). Timing does not include the baselines or the wrong-frame control.

## Separately labeled dense-supervised references

Earlier dense-trained rank-16 sensor encoder: **1.0047% u / 2.0106% v**, with 64 clean current sensors and dense training history. Earlier dense full-field phase lookup: **0.2125% u / 0.5234% v**, supplied in the task, zero live sensors but dense training targets. These are prior references, **not matched sensor-only/noisy pilot baselines**, and neither was fitted or used for selection in this task.

## Reproduction and recommendation

From the existing `generalizeable_model` checkout root:

```powershell
python experiments/sensor_denoising_20261202/model.py
python experiments/sensor_denoising_20261202/experiment.py
python experiments/sensor_denoising_20261202/summarize.py
```

The experiment reads the parent project's unchanged `PINN/runs/airfoil_local/` inputs and saves to this experiment's `results/`. It refuses to overwrite an existing results directory; pass `--out <new-directory>` to both experiment and summary commands for another run. Selected weights: [pooled.pt](results/pooled.pt); baseline coefficients: [baselines.npz](results/baselines.npz); compact table: [compact_results.csv](results/compact_results.csv). Code versions/hashes are in [source audit](results/source_audit.json). Existing runs are preserved.

**Recommendation: prioritize a transient trajectory.** A highly periodic same-case benchmark with known phase strongly rewards historical templates, so attention or a short temporal window here would not yet establish a need for live-observation integration. Use a trajectory with departures from a phase template to test that question. The present bounded pooled fit remains a useful audited baseline, but its current-input sensitivity should not be mistaken for demonstrated denoising.
