# Airfoil residual specialist

The moving trailing-edge specialist reduced cycle-four full-field relative L2 from **1.0047% to 0.8432% for u** and **2.0106% to 1.7409% for v**. Trailing-edge RMSE fell 23.1% for u and 25.5% for v. Median inference time increased from 1.18 to 11.90 ms per frame in the final local benchmark.

## Cycle-three regional map

Scores use all 64 cycle-three frames and 300,020 nonsensor nodes per frame. RMSE is in the CFD velocity units. Relative L2 divides the residual norm by the truth norm within each region and component. Squared error share divides regional SSE by full-field SSE for that component. Samples are weighted equally, so the nonuniform grid affects each region's contribution. The three windows omit parts of the crop, so their shares sum to less than 100%.

| Region | u RMSE | u relative L2 | u SSE share | v RMSE | v relative L2 | v SSE share |
|---|---:|---:|---:|---:|---:|---:|
| Moving trailing edge | 0.04601 | 3.460% | 71.949% | 0.03418 | 4.418% | 55.517% |
| Near wake | 0.01084 | 0.852% | 18.806% | 0.01206 | 1.635% | 32.585% |
| Downstream wake | 0.00188 | 0.155% | 0.358% | 0.00301 | 0.527% | 1.288% |
| Full field | 0.01137 | 1.003% | 100% | 0.00962 | 2.005% | 100% |

The trailing-edge window uses 0.25 ≤ x/c < 0.80 and |y/c − 0.25 sin(4t)| ≤ 0.30. The fixed near wake uses 0.80 ≤ x/c < 2.50 and |y/c| ≤ 0.60. The fixed downstream wake uses 2.50 ≤ x/c ≤ 6.00 and |y/c| ≤ 0.75. Blank bins on the [RMSE map](runs/airfoil_local/residual_specialist/cycle3_error_map.png) have no eligible observations.

To test repeatability, cycle-two residual fields were interpolated in phase and compared with signed cycle-three residuals on the same nodes. A component qualified with pooled cosine above 0.3 and cosine above 0.2 in at least three phase quarters. I ranked regions by the squared error explained by the positive projection onto that earlier pattern, with a 1% floor relative to full-field u+v SSE. The trailing edge ranked first at **63.52%**, followed by the near wake at **22.57%** and downstream at **0.33%**. Trailing-edge cosine was 0.991 for u and 0.981 for v. These comparisons use two cycles from the same case. [Phase-by-phase results](runs/airfoil_local/residual_specialist/cycle3_coherence.csv)

### Cycle-three fixed probes

Signed amplitude errors are the predicted peak minus the CFD peak and predicted trough minus the CFD trough, each taken over the 64 samples in the cycle. The two extrema may occur at different times. The probe CSV also records the error at each CFD extremum and the timing difference. In particular, u often has nearly equal extrema about half a period apart, so the global extremum timing difference can reflect which event is largest.

| Fixed probe x/c | u peak | u trough | v peak | v trough |
|---|---:|---:|---:|---:|
| Trailing edge, 0.57000 | +0.07073 | −0.10426 | +0.01930 | −0.00579 |
| Near wake, 1.50003 | +0.00126 | −0.00302 | −0.00159 | −0.00212 |
| Downstream, 4.01445 | +0.00030 | +0.00027 | −0.00130 | −0.00047 |

[Cycle-three probe amplitudes, timing, and reference-time errors](runs/airfoil_local/residual_specialist/cycle3_probes.csv)

## Training and selection

The frozen rank-16 encoder uses the existing 64 velocity sensors. The specialist fits a rank-six POD basis to the encoder residuals using the same first 128 snapshots and the same CFD velocity supervision as the encoder. A 128→16→6 head receives those same normalized sensor velocities and predicts correction coefficients. The known plunge motion just positions the spatial gate. The correction is multiplied by a product of quintic tapers with compact support.

The zero output layer reproduced the frozen encoder exactly on all 19,201,280 cycle-three frame–node pairs for both components and both taper candidates. Of the two tested half-widths, 0.06c and 0.12c, the 0.06c gate and step 360 gave the lowest cycle-three combined u+v SSE. Step 360 was the end of the tested budget. The selected state and input hashes were recorded before cycle-four evaluation. Cycle-three full-field relative L2 moved from 1.003% to 0.839% for u and 2.005% to 1.732% for v. [Gate search](runs/airfoil_local/residual_specialist/cycle3_gate_search.csv) · [Frozen selection](runs/airfoil_local/residual_specialist/specialist_selection.json)

## Cycle-four held-out comparison

Both models used the same 64 frames, sensors, and nonsensor scoring nodes. The base full-field scores reproduce the original encoder run within 0.000001 percentage points.

| Region or band | u RMSE, base → corrected | v RMSE, base → corrected |
|---|---:|---:|
| Full field | 0.011395 → 0.009563 | 0.009643 → 0.008349 |
| Moving trailing edge | 0.046036 → 0.035411 | 0.034191 → 0.025465 |
| Near wake | 0.010888 → 0.010824 | 0.012115 → 0.012051 |
| Downstream wake | 0.001916 → 0.001916 | 0.003096 → 0.003096 |
| Gate core | 0.056439 → 0.042669 | 0.040960 → 0.029884 |
| Inner taper | 0.021546 → 0.019345 | 0.019476 → 0.016393 |
| Outer taper | 0.016443 → 0.015916 | 0.016473 → 0.015894 |
| Just outside taper | 0.013274 → 0.013274 | 0.013652 → 0.013652 |

The full-field relative L2 reductions were 0.1615 percentage points for u and 0.2698 percentage points for v. Both taper bands improved in aggregate. At a threshold of 0.000001 velocity units, absolute error increased at 41.5% of u and 40.7% of v samples in the inner taper, and 30.7% of u and 30.2% of v samples in the outer taper. The largest outer-taper increases were 0.03671 for u and 0.02519 for v. Predictions were exactly equal wherever the gate was zero.

| Fixed probe | u peak, base → corrected | u trough, base → corrected | v peak, base → corrected | v trough, base → corrected |
|---|---:|---:|---:|---:|
| Trailing edge | +0.06287 → +0.10804 | −0.10987 → −0.07748 | +0.02179 → −0.00574 | −0.00518 → −0.00508 |
| Near wake | +0.00231 → +0.00231 | −0.00441 → −0.00441 | −0.00041 → −0.00041 | −0.00194 → −0.00194 |
| Downstream | +0.00129 → +0.00129 | +0.00042 → +0.00042 | −0.00244 → −0.00244 | −0.00021 → −0.00021 |

At the trailing-edge probe and the CFD event times, the u trough error grew from −0.02963 to −0.07451 and the v peak error grew from −0.05189 to −0.06528. The probe timing offsets were unchanged.

[Regional scores](runs/airfoil_local/residual_specialist/comparison_regions.csv) · [Gate-edge changes](runs/airfoil_local/residual_specialist/gate_edge_changes.csv) · [All probe comparisons](runs/airfoil_local/residual_specialist/comparison_probes.csv)

## Added cost

The specialist added 2,166 trainable parameters and a 2.87 MB checkpoint including residual modes and support indices. Fitting and selecting across two gate candidates took 7.44 seconds, including residual extraction and basis construction. On a Core i7-12800H with four PyTorch CPU threads and batches of eight, the median over seven timed cycle-four passes was 1.18 ms/frame for the base and 11.90 ms/frame corrected, an increase of 10.72 ms/frame. The timing includes field decoding and gating and excludes file loading and scoring. An earlier run measured 0.69 → 6.75 ms/frame on the same hardware, so the absolute timings varied while the ratio stayed near 10×. [Training cost](runs/airfoil_local/residual_specialist/training_cost.json) · [Inference cost](runs/airfoil_local/residual_specialist/inference_cost.json)

## Reproduce

From the workspace root, run the three stages in order with a fresh output directory.

```powershell
$inputs = @(
    '--data', 'PINN/runs/airfoil_local/prepared.npz',
    '--sensors', 'PINN/runs/airfoil_local/full/sensors.npz',
    '--base', 'PINN/runs/airfoil_local/later_cycle/frozen_encoder.pt',
    '--protocol', 'PINN/runs/airfoil_local/later_cycle/protocol.json',
    '--out', 'PINN/runs/airfoil_local/residual_specialist_reproduction'
)
python PINN/airfoil_residual_specialist.py @inputs --stage analyze
python PINN/airfoil_residual_specialist.py @inputs --stage fit
python PINN/airfoil_residual_specialist.py @inputs --stage evaluate
```

## Phase-template comparison

Keeping the live-sensor base and the frozen 0.06c gate, the phase template beat the sensor-conditioned specialist on both cycle-four components. The phase lookup also won when using the specialist's same six spatial modes.

| Cycle-four correction | u full-field relative L2 | v full-field relative L2 | u trailing-edge RMSE | v trailing-edge RMSE |
|---|---:|---:|---:|---:|
| Base only | 1.0047% | 2.0106% | 0.04604 | 0.03419 |
| Learned from fresh sensors | 0.8432% | 1.7409% | 0.03541 | 0.02546 |
| Phase template, same six modes | 0.6989% | 1.5873% | 0.02482 | 0.01979 |
| Phase template, nodewise | 0.5591% | 1.3859% | 0.01054 | 0.00929 |

For each of cycles one and two, I computed CFD minus the live-sensor base at the stored support nodes. The nodewise template averages the two residual fields after periodic linear interpolation to the same plunge phase. The rank-matched template averages per-frame least-squares coefficients, found using the frozen six modes and the same gate-weighted field objective as the learned specialist. Both templates apply the original moving gate at inference. The corrections use the known plunge phase, and the base uses fresh observations in every run.

The template was frozen using only the original 128 training frames. All methods were scored on the same non-sensor nodes and reproduced the base exactly outside the gate. Cycle three showed the same ordering. The rank-matched template reduced combined cycle-four squared error by 25.1% relative to the learned specialist. The nodewise template reduced it by 47.6% and stores a denser residual field. These results apply to this periodic airfoil case with known phase.

After the specialist has been frozen, run the comparison with the same inputs and output directory.

```powershell
python PINN/airfoil_residual_specialist.py @inputs --stage compare-template
```

[Cycle-three and cycle-four regional scores](runs/airfoil_local/residual_specialist/phase_template/comparison_regions.csv) · [Fixed-probe scores](runs/airfoil_local/residual_specialist/phase_template/comparison_probes.csv) · [Frozen phase templates](runs/airfoil_local/residual_specialist/phase_template/frozen_templates.npz)
