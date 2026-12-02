"""Create reproducible Gaussian-noise copies of the repository's flow datasets.

By default this reads the prepared cylinder crop from Data/prepared/ and the
converted airfoil snapshots from proprietary_data/300_1pt0/Spatial_files_with_body.
It writes separate copies under noisy_data/, adding zero-mean Gaussian noise to
fluid u,v values only. Coordinates, Reynolds numbers, pressure values, and the
airfoil's stored body-center coordinates are preserved. Noise standard
deviations are set as a requested fraction of each component's fluid-velocity
RMS, measured in the selected domain. A recorded seed, derived per-dataset
seeds, and metadata make each generated copy reproducible with the same inputs
and NumPy version. The original datasets remain clean and should be used as
evaluation truth when comparing predictions trained on these noisy copies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent
CYLINDER_DEFAULT = ROOT / "Data" / "prepared" / "cylinder_crop.npz"
AIRFOIL_DEFAULT = ROOT / "proprietary_data" / "300_1pt0" / "Spatial_files_with_body"
DEFAULT_CROP = (-1.5, 6.0, -1.5, 1.5)
AIRFOIL_FILE_PREFIX = "AllinOne"
AIRFOIL_SUFFIX = ".dat"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fluid_velocity_rms(values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
    selected = np.asarray(values[:, mask, :2], dtype=np.float64)
    if selected.size == 0:
        raise ValueError("The selected fluid domain contains no velocity samples")
    rms = np.sqrt(np.mean(selected * selected, axis=(0, 1)))
    return rms, int(selected.shape[0] * selected.shape[1]), selected.sum(axis=(0, 1))


def load_cylinder(path: Path, radius: float, center: tuple[float, float]) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Cylinder dataset not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    required = {"xy", "times", "fields", "re"}
    if missing := required.difference(data):
        raise ValueError(f"Cylinder dataset is missing arrays: {sorted(missing)}")
    xy = np.asarray(data["xy"])
    fields = np.asarray(data["fields"])
    times = np.asarray(data["times"])
    if xy.ndim != 2 or xy.shape[1] != 2 or fields.ndim != 3 or fields.shape[:2] != (len(times), len(xy)) or fields.shape[2] < 2:
        raise ValueError(f"Unexpected cylinder array shapes: xy={xy.shape}, times={times.shape}, fields={fields.shape}")
    if radius <= 0 or not np.isfinite(radius):
        raise ValueError("Cylinder radius must be positive and finite")
    re = float(np.asarray(data["re"]).item())
    if re <= 0 or not np.isfinite(re):
        raise ValueError("Cylinder Reynolds number must be positive and finite")

    distance2 = (xy[:, 0] - center[0]) ** 2 + (xy[:, 1] - center[1]) ** 2
    fluid = distance2 > (radius + 1e-5) ** 2
    rms, sample_count, sums = fluid_velocity_rms(fields, fluid)
    info = {
        "reynolds": re,
        "shape": [int(value) for value in fields.shape],
        "body": {"type": "circle", "center": list(center), "radius": radius},
        "fluid_sample_count": sample_count,
        "velocity_sums": sums.tolist(),
    }
    return data, rms, info


def airfoil_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Airfoil snapshot directory not found: {directory}")
    files = sorted(directory.glob(f"{AIRFOIL_FILE_PREFIX}*{AIRFOIL_SUFFIX}"), key=lambda path: int(path.stem.removeprefix(AIRFOIL_FILE_PREFIX)))
    if not files:
        raise FileNotFoundError(f"No {AIRFOIL_FILE_PREFIX}*{AIRFOIL_SUFFIX} snapshots found in {directory}")
    return files


def read_airfoil_snapshot(path: Path) -> tuple[str, np.ndarray]:
    with path.open("r", encoding="utf-8") as stream:
        header = stream.readline()
        if not header:
            raise ValueError(f"Empty airfoil snapshot: {path}")
    values = np.loadtxt(path, skiprows=1, usecols=(0, 1, 2, 3, 4, 5), dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 6 or not np.isfinite(values).all():
        raise ValueError(f"Expected finite x,y,u,v,body_x,body_y columns in {path}; got {values.shape}")
    return header, values


def airfoil_fluid_mask(values: np.ndarray, crop: tuple[float, float, float, float], axes: tuple[float, float]) -> np.ndarray:
    xmin, xmax, ymin, ymax = crop
    a, b = axes
    if a <= 0 or b <= 0:
        raise ValueError("Airfoil semi-axes must be positive")
    in_crop = (
        (values[:, 0] >= xmin) & (values[:, 0] <= xmax)
        & (values[:, 1] >= ymin) & (values[:, 1] <= ymax)
    )
    dx = values[:, 0] - values[:, 4]
    dy = values[:, 1] - values[:, 5]
    outside_body = (dx / a) ** 2 + (dy / b) ** 2 > 1.0 + 1e-5
    return in_crop & outside_body


def measure_airfoil_rms(
    files: list[Path],
    crop: tuple[float, float, float, float],
    axes: tuple[float, float],
) -> tuple[np.ndarray, int, dict[str, Any]]:
    sums = np.zeros(2, dtype=np.float64)
    count = 0
    coordinate_reference = None
    for index, path in enumerate(files, start=1):
        _, values = read_airfoil_snapshot(path)
        coordinates = values[:, :2]
        if coordinate_reference is None:
            coordinate_reference = coordinates.copy()
        elif not np.array_equal(coordinates, coordinate_reference):
            raise ValueError(f"Airfoil grid coordinates changed in {path}")
        mask = airfoil_fluid_mask(values, crop, axes)
        velocities = values[mask, 2:4]
        sums += np.square(velocities).sum(axis=0)
        count += len(velocities)
        if index == 1 or index == len(files) or index % 50 == 0:
            print(f"Measured airfoil RMS from snapshot {index}/{len(files)}", flush=True)
    if count == 0:
        raise ValueError("The airfoil crop contains no fluid velocity samples")
    rms = np.sqrt(sums / count)
    return rms, count, {"snapshots": len(files), "grid_nodes": int(len(coordinate_reference))}


def noisy_airfoil_copy(
    files: list[Path],
    output_directory: Path,
    crop: tuple[float, float, float, float],
    axes: tuple[float, float],
    sigma: np.ndarray,
    rng: np.random.Generator,
) -> int:
    output_directory.mkdir(parents=True, exist_ok=True)
    changed = 0
    for index, path in enumerate(files, start=1):
        header, values = read_airfoil_snapshot(path)
        mask = airfoil_fluid_mask(values, crop, axes)
        count = int(mask.sum())
        values[mask, 2:4] += rng.normal(loc=0.0, scale=sigma, size=(count, 2))
        target = output_directory / path.name
        with target.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(header if header.endswith("\n") else header + "\n")
            np.savetxt(stream, values, fmt="%.15g", delimiter=" ")
        changed += count
        if index == 1 or index == len(files) or index % 50 == 0:
            print(f"Wrote noisy airfoil snapshot {index}/{len(files)}", flush=True)
    return changed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("both", "cylinder", "airfoil"), default="both")
    parser.add_argument("--seed", type=int, default=42, help="base seed used to derive deterministic per-dataset RNG seeds")
    parser.add_argument("--relative-noise", type=float, default=0.05, help="Gaussian standard deviation as a fraction of each component's fluid RMS")
    parser.add_argument("--cylinder-data", type=Path, default=CYLINDER_DEFAULT)
    parser.add_argument("--airfoil-data", type=Path, default=AIRFOIL_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--cylinder-radius", type=float, default=0.5)
    parser.add_argument("--cylinder-center", nargs=2, type=float, default=(0.0, 0.0), metavar=("X", "Y"))
    parser.add_argument("--airfoil-a", type=float, default=0.5, help="airfoil ellipse x semi-axis")
    parser.add_argument("--airfoil-b", type=float, default=0.0625, help="airfoil ellipse y semi-axis")
    parser.add_argument("--airfoil-crop", nargs=4, type=float, default=DEFAULT_CROP, metavar=("XMIN", "XMAX", "YMIN", "YMAX"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seed < 0:
        raise ValueError("--seed must be nonnegative")
    if args.relative_noise < 0 or not math.isfinite(args.relative_noise):
        raise ValueError("--relative-noise must be finite and nonnegative")
    if args.airfoil_a <= 0 or args.airfoil_b <= 0:
        raise ValueError("Airfoil semi-axes must be positive")

    output_root = args.output_dir or ROOT / f"noisy_data/gaussian_rel_{args.relative_noise:g}_seed_{args.seed}"
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_root}; choose a new --output-dir")
    output_root.mkdir(parents=True, exist_ok=True)

    child_sequences = np.random.SeedSequence(args.seed).spawn(2)
    child_seeds = [int(sequence.generate_state(1, dtype=np.uint64)[0]) for sequence in child_sequences]
    metadata: dict[str, Any] = {
        "noise": "independent zero-mean Gaussian, component-wise standard deviation = relative_noise * fluid_velocity_RMS",
        "relative_noise": args.relative_noise,
        "base_seed": args.seed,
        "per_dataset_seeds": {"cylinder": child_seeds[0], "airfoil": child_seeds[1]},
        "rng": "numpy.random.default_rng (PCG64)",
        "numpy_version": np.__version__,
        "changes": "Only fluid u,v samples are perturbed; coordinates, geometry, body motion, times, Re, and other stored fields are preserved.",
        "datasets": {},
    }

    if args.dataset in ("both", "cylinder"):
        source = args.cylinder_data.resolve()
        data, rms, info = load_cylinder(source, args.cylinder_radius, tuple(args.cylinder_center))
        sigma = args.relative_noise * rms
        xy = np.asarray(data["xy"])
        fluid = (xy[:, 0] - args.cylinder_center[0]) ** 2 + (xy[:, 1] - args.cylinder_center[1]) ** 2 > (args.cylinder_radius + 1e-5) ** 2
        fields = np.array(data["fields"], copy=True)
        generator = np.random.default_rng(child_seeds[0])
        for time_index in range(len(fields)):
            fields[time_index, fluid, :2] += generator.normal(loc=0.0, scale=sigma, size=(int(fluid.sum()), 2))
        data["fields"] = fields
        target = output_root / "cylinder" / "cylinder_crop.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **data)
        metadata["datasets"]["cylinder"] = {
            **info,
            "source": str(source),
            "source_sha256": sha256_file(source),
            "output": str(target.resolve()),
            "component_rms_uv": rms.tolist(),
            "component_noise_std_uv": sigma.tolist(),
            "noisy_fluid_nodes_per_snapshot": int(fluid.sum()),
        }
        print(f"Wrote noisy cylinder data: {target}", flush=True)

    if args.dataset in ("both", "airfoil"):
        source_directory = args.airfoil_data.resolve()
        files = airfoil_files(source_directory)
        crop = tuple(args.airfoil_crop)
        axes = (args.airfoil_a, args.airfoil_b)
        rms, sample_count, grid_info = measure_airfoil_rms(files, crop, axes)
        sigma = args.relative_noise * rms
        target_directory = output_root / "airfoil" / "Spatial_files_with_body"
        generator = np.random.default_rng(child_seeds[1])
        noisy_count = noisy_airfoil_copy(files, target_directory, crop, axes, sigma, generator)
        metadata["datasets"]["airfoil"] = {
            **grid_info,
            "source": str(source_directory),
            "source_snapshot_count": len(files),
            "source_snapshot_names": [path.name for path in files],
            "output_directory": str(target_directory.resolve()),
            "body": {"type": "vertically translating ellipse", "semi_axes": list(axes)},
            "crop_for_rms_and_noise": list(crop),
            "fluid_sample_count_for_rms": sample_count,
            "noisy_fluid_sample_count": noisy_count,
            "component_rms_uv": rms.tolist(),
            "component_noise_std_uv": sigma.tolist(),
        }
        print(f"Wrote noisy airfoil snapshots: {target_directory}", flush=True)

    metadata_path = output_root / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved reproducibility metadata: {metadata_path}", flush=True)


if __name__ == "__main__":
    main()
