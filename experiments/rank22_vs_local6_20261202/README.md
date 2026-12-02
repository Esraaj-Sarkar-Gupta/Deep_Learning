# Does assigning six modes to the trailing edge help?

**Yes for trailing-edge accuracy; no for full-field accuracy or inference speed in these implementations.** The frozen rank-16 encoder plus six local residual modes beats the newly trained global rank-22 model in the trailing-edge neighborhood, while global rank 22 is slightly more accurate over the whole field and substantially faster. Local modes reduce stored model size.

This compares the **dense-trained six-mode POD residual specialist** found in the parent project's `PINN/runs/airfoil_local/residual_specialist/`. It does not use the earlier sensor-only coordinate-MLP pilot that selected a zero correction. The local checkpoint was reused unchanged, with matching base and dataset SHA-256 hashes.

## Same inputs and holdout

Both use the original 64 sensor locations, prepared Re 300 plunging-airfoil crop and swept-body exclusion, lab-frame u/v, and the same saved cycle split. Dense fields from cycles one and two fit the global POD/encoder and local residual modes/head. Dense cycle three selects checkpoints. Cycle-four nonsensor fields are used only for scoring, after both checkpoint hashes are locked. Both receive same-frame sensor velocities during cycle-four inference. The test covers 64 frames and 300,020 nonsensor nodes, equally weighted by node rather than area.

This is same-case, later-cycle reconstruction with dense training history and current sparse observations, not forecasting or generalization to an unseen flow case. The fourth cycle has already been examined in prior experiments; this comparison is not a fresh independent test set. No choice or refitting was made using its outcomes here.

## Training and model definitions

Global rank 22 was fitted with the rank-16 base's original recipe: seed **42**, train-snapshot POD with field mean, sensor-wise training mean/std (minimum scale 0.01), scalar coefficient normalization, and MLP **128 -> 64 -> 22** with tanh. AdamW uses lr 0.002 and weight decay 0.0001 for **600 full-batch epochs**. Checkpoint selection minimizes the expanded nonsensor cycle-three field SSE at every epoch. **Epoch 600** was selected. Fit time was **10.678 seconds** on CPU with four Torch threads, excluding data loading and final scoring.

The frozen local composite uses the original **128 -> 64 -> 16** base and an additional **128 -> 16 -> 6** residual-coefficient head. Its six spatial residual modes were fitted on dense cycle-one/two residuals in the local support. The head started at zero. The earlier local run compared taper widths 0.06 and 0.12 chord for 360 steps each and selected width **0.06**, step **360**, using cycle three. This code and selection are snapshotted and fingerprinted; the local model was not retuned against rank 22.

The gate follows the plunge, with nominal region `x/c in [0.25,0.80]`, `abs((y-0.25*sin(4t))/c)<=0.30`. Its symmetric quintic taper is the original local specialist's gate, not the later coordinate-MLP pilot's gate. Local predictions reproduce the earlier six-mode checkpoint's scores, and predictions remain exactly equal to rank 16 outside the gate.

The total number of latent outputs is 22 in both, but the head architectures, optimization histories, and selection searches differ. This is a practical comparison of the requested pipelines, not a parameter-, compute-, or hyperparameter-search-matched causal experiment. One seed cannot establish a universal advantage for either mode allocation.

## Held-out accuracy

Numbers below are relative L2 percentages on identical points. Lower is better. [accuracy.csv](results/accuracy.csv) also contains RMSE and sample counts.

| Region | Global 22 u | Global 22 v | Rank 16 + local 6 u | Rank 16 + local 6 v |
|---|---:|---:|---:|---:|
| Full field | 0.8227% | 1.7034% | 0.8432% | 1.7409% |
| Trailing edge | 2.8505% | 3.7266% | 2.6638% | 3.2894% |
| Blend zone | 1.1533% | 2.0865% | 1.3412% | 2.1333% |
| Near wake | 0.6662% | 1.3938% | 0.8506% | 1.6330% |
| Downstream | 0.1583% | 0.5470% | 0.1581% | 0.5420% |

Relative to global 22, the local composite reduces trailing-edge error **6.55% u / 11.73% v**. Its full-field errors are **2.49% u / 2.20% v higher**. The original global rank-16 base is **1.0047% u / 2.0106% v** over the full field, so both 22-output alternatives improve on it.

The blend zone is the original specialist's full taper band, where absolute signed distance from the nominal core boundary is less than 0.06. It includes inner and outer taper samples and is not disjoint from the trailing-edge neighborhood. Near wake is `0.8<=x/c<2.5, abs(y/c)<=0.6`; downstream is `2.5<=x/c<=6, abs(y/c)<=0.75`. The trailing-edge neighborhood uses body-relative y; the wake regions use lab-frame y.

## Parameter count and storage

| Quantity | Global 22 | Rank 16 + local 6 |
|---|---:|---:|
| Learned MLP weights/biases, complete model | 9,686 | 11,462 |
| MLP coefficients optimized in the newly added stage | 9,686 | 2,166 (base's 9,296 frozen) |
| Stored decoder mode coefficients + field mean | 13,803,864 | 10,814,940 |
| Encoder + decoder scalar count | 13,813,550 | 10,826,402 |
| Standalone serialized model, decimal MB | 55.260 | 44.130 |

POD decoder coefficients are learned spatial weights stored as frozen tensors, not zero-cost nonparameters. Normalization tensors, sensor IDs, local support indices/coordinates and serialization overhead are included in on-disk size but excluded from the encoder/decoder scalar counts. The local standalone checkpoint includes the full frozen base and support geometry; its smaller size is not an add-on-only comparison. Both use float32 weights. Local checkpoint storage is **20.14% smaller**. See [model_cost.csv](results/model_cost.csv).

## Inference measurement

Both run on the same local CPU, **four Torch threads**, Python 3.14.7 / PyTorch 2.13.0+cpu. Weights and inputs are resident. Each prediction emits u/v at all **300,020 nonsensor nodes**. Timing includes sensor normalization, encoder, dense decoder, local gate construction/scatter where applicable, and output concatenation. It excludes file loading, training and metric calculations. Two warm-up runs are discarded, method order alternates, and the table reports medians with interquartile ranges.

| Workload | Global 22 ms/frame | Rank 16 + local 6 ms/frame |
|---|---:|---:|
| Single frame, batch 1; 21 repeats | 3.558 (2.534–4.113) | 5.949 (5.403–8.819) |
| Full 64-frame cycle, batches of 8; 9 repeats | 1.715 (1.106–2.077) | 9.122 (8.667–10.420) |

The local implementation is **1.67x slower** for single-frame latency and **5.32x slower** for the batched workload. Its extra head, NumPy/Torch gate construction and scatter incur overhead despite fewer decoder coefficients. These are measured implementation costs, not a lower bound for an optimized local decoder. Timing variability is visible in [inference.csv](results/inference.csv); every repeat is in [inference_repeats.csv](results/inference_repeats.csv).

## Decision

Choose **global rank 22** for the best full-field accuracy and speed in this comparison. Choose the **rank-16 + six-local-mode composite** if lower trailing-edge error and reduced stored model size justify slower inference and slightly worse global accuracy. The local allocation buys a real regional gain in this one-cycle comparison, especially for v, but does not dominate the extra global modes.

## Outputs and reproduction

- [Global rank-22 standalone checkpoint](results/global22.pt)
- [Rank-16 + six-local-mode standalone checkpoint](results/local16_plus6.pt)
- [Protocol, split, source identities and checkpoint locks](results/protocol.json)
- [Validation checks and reference-code hashes](results/checks.json)
- [Probe series](results/probes.csv)
- [Regional accuracy plot](results/regional_errors.png)

Run from the normal `generalizeable_model` checkout root:

```powershell
python experiments/rank22_vs_local6_20261202/experiment.py
```

The runner reads handoff data/checkpoints from the parent project's `PINN/runs/airfoil_local/` directory. Its default output is this experiment's `results/`; it refuses to overwrite it. Supply `--out <new-directory>` for a repeat. Reference code is snapshotted under [reference/](reference/) so future edits in another chat do not change the implementation used here. No HPC job, new installation, retraining of the local specialist, or test-driven hyperparameter tuning was needed.
