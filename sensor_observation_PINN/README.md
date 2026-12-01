# Sensor-observation encoder PINN

This directory contains separate training entry points for the cylinder and the moving airfoil. Both use the same observation encoder and velocity-field decoder in `trainer.py`.

## The basic idea

The existing coordinate network receives a point and predicts its velocity. This model first reads a small set of sensor observations and builds a compact summary of what the sensors see. It then combines that summary with the coordinate of a requested point to predict `u,v`. If several nearby sensors report similar flow, attention can combine their evidence instead of treating each noisy reading in isolation.

The diagram in [`docs/sensor_observation_encoder.svg`](../docs/sensor_observation_encoder.svg) shows this flow: noisy sensor records enter an attention encoder, the encoder produces `z`, and a coordinate query plus `z` enters the PINN decoder.

## Architecture and training

Each observation token contains normalized sensor `x,y`, time offset from the query frame, and `u,v` scaled by component RMS. A two-layer token MLP embeds each record. Two Transformer encoder layers model relationships between sensor records, and a learned attention-pooling query reduces the set to one latent vector `z`.

The decoder concatenates `z` with the generalized trainer's 11 normalized coordinate and case features: `x,y,t`, Reynolds number, body dimensions, current body position and velocity, and approximate body distance. A three-hidden-layer tanh MLP returns exactly two outputs, `u,v`.

For each training step, a random time is selected. A fraction of sensor records at that time is masked and becomes the reconstruction target. The remaining sensors at that frame, plus sensor records from the nearby context window, form the encoder input. The target sensor values are never included in the same-frame context. With `--noise-level`, Gaussian noise is added independently to context and target velocities; clean dense fields remain the evaluation source in principle. The physics and wall losses are evaluated with `z` held fixed while differentiating the decoder with respect to query coordinates.

The loss combines masked sensor reconstruction MSE, continuity and pressure-free vorticity-transport residuals, and the no-slip wall loss. Cylinder wall velocity is zero. Airfoil wall velocity is the prescribed vertical body speed. Airfoil fluid residual samples exclude the ellipse interior.

## Run

From the repository root:

```bash
python sensor_observation_PINN/train_cylinder.py --device auto
python sensor_observation_PINN/train_airfoil.py --device auto
```

The airfoil entry point reads `proprietary_data/300_1pt0/Spatial_files_with_body` through the shared loader and uses its standard crop and motion settings. The cylinder entry point reads `Data/prepared/cylinder_crop.npz`. Each run saves a checkpoint and a short metrics summary in `sensor_observation_PINN/runs/<case>/`.

Useful options include `--steps`, `--width`, `--sensors`, `--context-radius`, `--mask-fraction`, `--noise-level`, `--seed`, and `--run-dir`. Same data, seed, settings and library versions reproduce the sensor selection, masks and noise.

For a noisy-observation run, for example:

```bash
python sensor_observation_PINN/train_cylinder.py --noise-level 0.05 --seed 7 --run-dir sensor_observation_PINN/runs/cylinder_noise_005
```

`--noise-level` is the standard deviation as a fraction of each velocity component's RMS in the loaded dataset. Noise is added to encoder observations and masked velocity targets; the saved evaluation reference remains clean. The metric is computed at up to 2,048 fixed non-sensor nodes over up to eight snapshots.

## Scope and caveats

These scripts are a first experiment implementation. The sensor set is fixed for a run, and the context window is measured in a fixed number of snapshots. The dense fields are loaded to supply masked sensor targets and physics samples; at inference, the intended input is a permitted sensor window plus query coordinates. The reported error is a sampled clean-field check, not a full-domain validation result. Compare against existing models using matched sensor locations, noise realizations, validation points and optimizer budgets.
