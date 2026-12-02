import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np


def read_snapshots(path):
    """Read the original CFD export and retain u and v in the report crop."""
    with path.open("rb") as source:
        reynolds, reduced_velocity = map(float, source.readline().split())
        source.readline()  # Blank line
        n_frames, n_nodes = map(int, source.readline().split())
        source.readline()  # Blank line

        times = np.empty(n_frames)
        for frame in range(n_frames):
            times[frame] = float(source.readline())
            # The original export has 70 bytes per node: x, y, u, v, p.
            block = source.read(70 * n_nodes)
            if len(block) != 70 * n_nodes:
                raise ValueError(f"Truncated data in frame {frame}")
            values = np.fromstring(block.decode("ascii"), sep=" ").reshape(n_nodes, 5)

            if frame == 0:
                xy = values[:, :2].copy()
                x, y = xy.T
                wall = np.isclose(np.hypot(x, y), 0.5, rtol=0, atol=1e-4)
                near = (x >= -1.5) & (x <= 1.5) & (np.abs(y) <= 2) & ~wall
                wake = (x > 1.5) & (x <= 8) & (np.abs(y) <= 2)
                crop = near | wake | wall
                velocity = np.empty((n_frames, crop.sum(), 2))
            elif not np.array_equal(xy, values[:, :2]):
                raise ValueError(f"Mesh coordinates or node order changed in frame {frame}")

            velocity[frame] = values[crop, 2:4]

        if source.read(1):
            raise ValueError("Unexpected data after the last frame")

    if not np.isfinite(velocity).all():
        raise ValueError("Non-finite crop velocities")
    return times, xy, crop, wall, near, wake, velocity


def nodal_areas(xy, wall):
    """Assign one third of each fluid triangle's area to each vertex."""
    faces = mtri.Triangulation(*xy.T).triangles
    faces = faces[~wall[faces].all(axis=1)]
    a, b, c = xy[faces].transpose(1, 0, 2)
    ab, ac = b - a, c - a
    area = 0.5 * np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0])
    return np.bincount(
        faces.ravel(), weights=np.repeat(area / 3, 3), minlength=len(xy)
    )


def main():
    parser = argparse.ArgumentParser(description="Interpolate omitted cylinder CFD frames")
    parser.add_argument("data", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("temporal_results"))
    args = parser.parse_args()

    times, xy, crop, wall, near, wake, velocity = read_snapshots(args.data)
    expected_times = 400.0 + np.arange(201) / 10
    if times.shape != expected_times.shape or not np.allclose(
        times, expected_times, rtol=0, atol=1e-6
    ):
        raise ValueError("Expected the report's 201 CFD frames from 400.0 to 420.0")

    observed = np.arange(0, len(times), 5)
    omitted = np.setdiff1d(np.arange(len(times)), observed)
    right_position = np.searchsorted(times[observed], times[omitted])
    left = observed[right_position - 1]
    right = observed[right_position]
    alpha = (times[omitted] - times[left]) / (times[right] - times[left])
    alpha = alpha[:, None, None]

    predicted = (1 - alpha) * velocity[left] + alpha * velocity[right]
    truth = velocity[omitted]
    squared_error = (predicted - truth) ** 2
    square_truth = truth ** 2

    weights = nodal_areas(xy, wall)[crop]
    regions = {
        "near_body": near[crop],
        "wake": wake[crop],
        "cylinder_wall": wall[crop],
        "full_crop": np.ones(crop.sum(), dtype=bool),
    }

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "predictions.npz",
        times=times[omitted],
        observed_times=times[observed],
        xy=xy[crop],
        node_indices=np.flatnonzero(crop),
        fields=np.array(["u", "v"]),
        predicted=predicted,
        truth=truth,
        near_body=regions["near_body"],
        wake=regions["wake"],
        cylinder_wall=regions["cylinder_wall"],
    )

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")
    with (out / "region_scores.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["region", "field", "nodes", "rmse", "relative_l2_percent"])

        for region, mask in regions.items():
            region_weights = weights[mask]
            if region_weights.sum() <= 0:
                raise ValueError(f"No positive nodal area in region {region}")

            error_energy = np.einsum("n,tnc->tc", region_weights, squared_error[:, mask])
            truth_energy = np.einsum("n,tnc->tc", region_weights, square_truth[:, mask])
            frame_rmse = np.sqrt(error_energy / region_weights.sum())

            for component, field in enumerate(("u", "v")):
                rmse = np.sqrt(np.mean(frame_rmse[:, component] ** 2))
                reference = truth_energy[:, component].sum()
                relative_l2 = (
                    100 * np.sqrt(error_energy[:, component].sum() / reference)
                    if reference > 0 else "NA"
                )
                writer.writerow([region, field, mask.sum(), rmse, relative_l2])
                axes[component].plot(times[omitted], frame_rmse[:, component], label=region)

    for ax, field in zip(axes, ("u", "v")):
        ax.set_ylabel(f"{field} RMSE")
        ax.grid(alpha=0.25)
        ax.legend()
    axes[-1].set_xlabel("CFD time")
    fig.savefig(out / "regional_error_over_time.png", dpi=180)
    plt.close(fig)

    # Plot one omitted frame near the middle of the run.
    frame = np.argmin(np.abs(times[omitted] - 410.2))
    crop_x, crop_y = xy[crop].T
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), layout="constrained")
    for component, field in enumerate(("u", "v")):
        actual = truth[frame, :, component]
        estimate = predicted[frame, :, component]
        low = min(actual.min(), estimate.min())
        high = max(actual.max(), estimate.max())
        panels = [
            (actual, "CFD", "RdBu_r", low, high),
            (estimate, "Interpolated", "RdBu_r", low, high),
            (np.abs(estimate - actual), "Absolute error", "magma", 0, None),
        ]
        for ax, (values, title, cmap, vmin, vmax) in zip(axes[component], panels):
            points = ax.scatter(
                crop_x, crop_y, c=values, s=2, linewidths=0,
                cmap=cmap, vmin=vmin, vmax=vmax,
            )
            ax.set(title=f"{field} · {title}", xlabel="x / D", ylabel="y / D", aspect="equal")
            fig.colorbar(points, ax=ax)
    fig.suptitle(f"Omitted CFD frame at t = {times[omitted[frame]]:.1f}")
    fig.savefig(out / "snapshot_comparison.png", dpi=180)
    plt.close(fig)

    print(f"Saved {len(omitted)} predicted frames at {crop.sum()} nodes to {out}")


if __name__ == "__main__":
    main()
