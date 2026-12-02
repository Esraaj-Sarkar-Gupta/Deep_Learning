# Regional momentum ablation results

At 12,000 updates, the validation rule selected **uniform**. On the reserved comparison, wake weighting changes wake-v RMSE by -22.81% and near-body-u RMSE by +6.30% against the matched uniform control. These test outcomes did not change the selection.

## Validation decisions

| Method | Upstream RMSE u / v | Near-body RMSE u / v | Wake RMSE u / v | Full RMSE u / v |
|---|---:|---:|---:|---:|
| interpolation | 0.02950 / 0.03302 | 0.38533 / 0.56254 | 0.30766 / 0.52752 | 0.23559 / 0.37692 |
| uniform | 0.04877 / 0.03808 | 0.27796 / 0.26293 | 0.16692 / 0.24322 | 0.15021 / 0.17689 |
| wake_weighted | 0.04811 / 0.03372 | 0.29495 / 0.28457 | 0.13157 / 0.18634 | 0.14318 / 0.15908 |

The 4,800-budget monitoring trends triggered extension for both methods, as recorded in [extension_decision.json](runs/extension_decision.json). Final selection used the declared wake-v ≥1% improvement and near-body-u ≤2% degradation guard. The exact frozen decision and checkpoint hashes are in [selection_lock.json](selection_lock.json). No 124-frame target values entered training, extension or variant/blend selection.

| Budget | Uniform / weighted wake-v RMSE | Wake-v improvement | Uniform / weighted near-body-u RMSE | Near-body-u change |
|---|---:|---:|---:|---:|
| 4800 | 0.41961 / 0.37507 | 10.615% | 0.34891 / 0.35140 | +0.715% |
| 12000 | 0.24322 / 0.18634 | 23.385% | 0.27796 / 0.29495 | +6.111% |

Budget sensitivity matters: a small-budget win need not retain the same near-body tradeoff after longer fitting. Both new models also benefit from more updates than the original 1,200-update pilot; only the equal-budget uniform/weighted contrast estimates the regional-loss change.

Validation has 63 distinct cycle-three timestamps and two correlated, phase-folded segment views at 8,192 common nonsensor points. Frame 128 was excluded because it is observed in the paper task. This is same-case periodic reconstruction, not independent-trajectory generalization or future-time extrapolation. The 124-frame final set was seen in the earlier pilot, so “reserved” applies to this new ablation's selection loop, not an untouched project-wide test.

## Reserved 124-timestamp comparison

| Method | Upstream RMSE u / v | Near-body RMSE u / v | Wake RMSE u / v | Full RMSE u / v |
|---|---:|---:|---:|---:|
| interpolation | 0.03038 / 0.03401 | 0.37737 / 0.55475 | 0.31332 / 0.53271 | 0.23539 / 0.37548 |
| uniform | 0.04898 / 0.03930 | 0.27978 / 0.26821 | 0.16997 / 0.24151 | 0.15142 / 0.17635 |
| wake_weighted | 0.04820 / 0.03488 | 0.29741 / 0.29097 | 0.13338 / 0.18641 | 0.14422 / 0.16009 |

Full regional componentwise relative L2 percentages are retained alongside RMSE in [final regional metrics](final_comparison/regional_metrics.csv). All models and interpolation use the same 297,229 common fluid nodes per timestamp. Each component's RMSE is sqrt(total squared error / node-frame count); relative L2 is 100 sqrt(total squared error / total reference energy). Node weighting is equal, not area weighting. Region masks are fixed from geometry/motion and partition the common field with an additional “other” region. No clean reference pressure exists.

The selected PINN's wake-v error is below interpolation on this reserved comparison. Judge every regional/component result rather than treating full-field aggregation as a universal winner.

## Repeated seeds

| Seed | Wake-v relative improvement | Near-body-u relative change | Passes declared guard |
|---|---:|---:|---|
| 20261202 | 23.385% | 6.111% | False |

The final weighted variant did not pass the predeclared guard, so the conditional additional-seed branch was not triggered. Only primary seed 20261202 was fitted; no cross-seed robustness is claimed. All candidates use the same observations and collocation sequence within each seed's pair, and the same validation sample. Seed changes alter initialization and training sampling together. Reported variation is seed sensitivity on one periodic case, not an uncertainty interval for unseen trajectories.

## Upstream blend

The predeclared upstream interpolation-win fractions were 0.746 for u and 0.611 for v across frame/view pairs. Trigger: **False**; retained after direct validation checks: **False**. The gate uses coordinates only: interpolation coefficient one at x≤−1.2, zero at x≥−.8, with a quintic transition and no fitted amplitude/width.

Candidate support covers **3.156%** of common field nodes; **0.789%** are in its fully interpolated strip. Actual enabled support is **0.000%**. The rest retains the selected PINN; near-body and wake predictions are numerically identical to that PINN. This blend is an accuracy hybrid, not a newly trained PDE-constrained model.

## Where the other models win and what to borrow

| Method | Upstream RMSE u / v | Near-body RMSE u / v | Wake RMSE u / v | Full RMSE u / v |
|---|---:|---:|---:|---:|
| paper_M0_1200 | 0.20376 / 0.15441 | 0.52937 / 0.58930 | 0.37334 / 0.66241 | 0.33045 / 0.45401 |
| paper_M2_1200 | 0.14482 / 0.12319 | 0.50989 / 0.58505 | 0.35609 / 0.61705 | 0.29708 / 0.42984 |
| legacy_segmented_40k_reference | 0.11931 / 0.08372 | 0.40983 / 0.43625 | 0.20672 / 0.24673 | 0.21489 / 0.24214 |
| dense_encoder_reference | 0.00047 / 0.00056 | 0.02641 / 0.02004 | 0.00894 / 0.00990 | 0.01132 / 0.00952 |

All reference rows use the same cycle-three points, actual fields, region masks and phase-equivalent views. However, the legacy 40k segmented PINN fitted cycle-three sensor readings, and the replacement encoder was trained on dense historical fields, selected using dense cycle three, and sees 64 clean current sensors. Their rows are **descriptive and unequal-information references**, not fair competitors for this five-bulk-snapshot temporal task. The original paper M0/M2 rows are frozen 1,200-update references, not matched-budget models.

[component_decision.json](component_decision.json) records per-component, per-region frame/view win fractions against the selected current PINN. The strongest component hypothesis is the replacement encoder's **spatial low-rank decoder**, separately retrained under an explicitly matched data budget. We do not graft its existing rank-16 weights into this comparison, because those weights encode many additional dense snapshots. Directly comparing errors does not isolate whether the architecture or the extra information caused its advantage.

![Original pilot validation winner map](validation_reference_map/winner_map.png)

## Surface and interface checks

| Variant | Analytic wall RMSE u / v | Interface jump RMS u / v / p | Wake continuity / x-momentum / y-momentum RMS |
|---|---:|---:|---:|
| uniform | 0.01403 / 0.01985 | 0.03907 / 0.05231 / 0.19629 | 0.29418 / 0.55386 / 0.72218 |
| wake_weighted | 0.01294 / 0.02042 | 0.04902 / 0.07716 / 0.24290 | 0.26239 / 0.37588 / 0.29695 |

Analytic-wall errors supplement near-body CFD errors because the prepared dense crop excludes the closest swept-solid strip. Residuals use identical random fluid queries (seed 9307); these are constraint diagnostics without dense training targets. Pressure jumps use independently gauged inferred pressure, not pressure-reference error. Exact interface ownership is the later segment. Adjacent withheld frames are separate:

| Method | Frame | u RMSE | v RMSE |
|---|---:|---:|---:|
| interpolation | 63 | 0.04644 | 0.07044 |
| uniform | 63 | 0.06960 | 0.11297 |
| wake_weighted | 63 | 0.06298 | 0.09523 |
| interpolation | 65 | 0.04673 | 0.07221 |
| uniform | 65 | 0.06162 | 0.10763 |
| wake_weighted | 65 | 0.06516 | 0.11988 |

## Budget and reproducibility

| Budget | Variant | Updates per subnet / total | Fit+validation seconds |
|---|---|---:|---:|
| 4800 | uniform | 2400 / 4800 | 353.93 |
| 4800 | wake_weighted | 2400 / 4800 | 346.57 |
| 12000 | uniform | 6000 / 12000 | 753.87 |
| 12000 | wake_weighted | 6000 / 12000 | 747.33 |

The two methods have identical mean-one total momentum weight, data/wall objectives, architecture, first initialization and optimizer schedule. Every batch hash matched. Later subnetworks inherit their own preceding final weights; those inherited values may differ as a consequence of the objective. The 12k pair was scheduled concurrently with four CPU threads per model, so per-model times overlap; compare model updates separately from joint elapsed time. Extra failed/interrupted development work is retained separately and is excluded from the final model lineages, not hidden as equal training compute. This includes the corrected validation-endpoint smoke and an aborted serial 12k warmup.

Environment/configuration, model-selection logic, commands and site-specific Slurm files are documented in [README.md](README.md). Checkpoints are under [runs/](runs/), validation outputs under [selected_validation/](selected_validation/), and final outputs under [final_comparison/](final_comparison/). No original experiment/checkpoint was overwritten.

![Wake weighting gains and losses](selected_validation/gain_loss_map.png)

![Validation curves across both budgets](selected_validation/validation_curves.png)
