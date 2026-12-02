from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


class CylinderMeshDataset(Dataset):
    """
    Loads unsteady 2D cylinder CFD data from either:
      - a single .npz archive (e.g. Data/prepared/cylinder_crop.npz with xy, times, fields[, re]), or
      - separate .npy files (xy.npy, times.npy, fields.npy) inside data_dir.

    Builds geometry features (normalized x, y + optional wall SDF & polar sin/cos encodings),
    exact cylinder wall mask (|r - R| < 1e-3), channel-wise z-score normalization stats, and
    chronological train/val/test autoregressive rollout windows.
    """

    def __init__(
        self,
        cfg: dict,
        split: str = "train",
        stats: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        super().__init__()
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported split: {split}")

        d_cfg = cfg["data"]
        m_cfg = cfg["model"]

        xy, times, fields = self._load_arrays(d_cfg)
        self.num_nodes = int(xy.shape[0])
        self.num_channels = int(fields.shape[-1])
        self.dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.1

        # Subsample frames by stride if configured
        stride = max(1, int(d_cfg.get("stride", 1)))
        times = times[::stride]
        fields = fields[::stride]
        self.dt = float(np.median(np.diff(times))) if len(times) > 1 else self.dt
        total_frames = len(times)

        # Chronological split indices
        train_end = max(2, int(round(total_frames * float(d_cfg.get("train_ratio", 0.8)))))
        val_len = max(1, int(round(total_frames * float(d_cfg.get("val_ratio", 0.1)))))
        val_end = min(total_frames, train_end + val_len)

        # Channel-wise normalization stats computed strictly on training frames
        normalize = bool(d_cfg.get("normalize", True))
        if stats is not None:
            self.stats = stats
        elif normalize:
            train_slice = fields[:train_end]
            mean = train_slice.mean(axis=(0, 1), keepdims=True).astype(np.float32)  # (1, 1, C)
            std = np.maximum(train_slice.std(axis=(0, 1), keepdims=True), 1e-6).astype(np.float32)
            self.stats = {
                "mean": mean[None, ...],  # (1, 1, 1, C) for CylinderFlowLoss
                "std": std[None, ...],
            }
        else:
            self.stats = {
                "mean": np.zeros((1, 1, 1, self.num_channels), dtype=np.float32),
                "std": np.ones((1, 1, 1, self.num_channels), dtype=np.float32),
            }

        mean_3d = self.stats["mean"][0]  # (1, 1, C)
        std_3d = self.stats["std"][0]
        fields_norm = ((fields - mean_3d) / std_3d).astype(np.float32)

        # Geometry features & exact cylinder wall mask
        cx, cy = [float(v) for v in d_cfg.get("cylinder_center", [0.0, 0.0])]
        radius = float(d_cfg.get("cylinder_radius", 0.5))
        dx = xy[:, 0] - cx
        dy = xy[:, 1] - cy
        r = np.hypot(dx, dy)
        wall_mask = (np.abs(r - radius) < 1e-3).astype(np.float32)

        xy_mean = xy.mean(axis=0, keepdims=True)
        xy_std = np.maximum(xy.std(axis=0, keepdims=True), 1e-6)
        xy_norm = ((xy - xy_mean) / xy_std).astype(np.float32)

        if bool(m_cfg.get("use_sdf_features", True)):
            sdf = (r - radius).astype(np.float32)
            sdf_scale = max(float(np.percentile(np.abs(sdf), 90)), 1e-3)
            sdf_norm = (sdf / sdf_scale)[:, None]
            inv_r = 1.0 / np.maximum(r, 1e-6)
            cos_t = (dx * inv_r).astype(np.float32)[:, None]
            sin_t = (dy * inv_r).astype(np.float32)[:, None]
            geom = np.concatenate([xy_norm, sdf_norm, cos_t, sin_t], axis=-1)
        else:
            geom = xy_norm

        self.geom_features = torch.from_numpy(np.ascontiguousarray(geom, dtype=np.float32))
        self.wall_mask = torch.from_numpy(np.ascontiguousarray(wall_mask, dtype=np.float32))

        self.history_steps = int(d_cfg.get("history_steps", 4))
        if split == "train":
            self.rollout_steps = int(d_cfg.get("rollout_steps", 5))
            split_fields = fields_norm[:train_end]
        elif split == "val":
            req_horizon = int(d_cfg.get("val_rollout_steps", d_cfg.get("rollout_steps", 5)))
            # Prepend history_steps frames immediately before val split for causal context
            ctx_start = max(0, train_end - self.history_steps)
            split_fields = fields_norm[ctx_start:val_end]
            max_avail = max(1, len(split_fields) - self.history_steps)
            self.rollout_steps = min(req_horizon, max_avail)
        else:
            req_horizon = int(d_cfg.get("val_rollout_steps", d_cfg.get("rollout_steps", 5)))
            ctx_start = max(0, val_end - self.history_steps)
            split_fields = fields_norm[ctx_start:]
            max_avail = max(1, len(split_fields) - self.history_steps)
            self.rollout_steps = min(req_horizon, max_avail)

        self.fields = torch.from_numpy(np.ascontiguousarray(split_fields, dtype=np.float32))
        self.num_samples = max(0, len(split_fields) - self.history_steps - self.rollout_steps + 1)
        if self.num_samples == 0:
            raise ValueError(
                f"Split '{split}' has {len(split_fields)} frames, insufficient for "
                f"history_steps={self.history_steps} + rollout_steps={self.rollout_steps}."
            )

    @staticmethod
    def _load_arrays(d_cfg: dict):
        data_path = Path(d_cfg["data_dir"])
        npz_candidates = []
        if data_path.is_file() and data_path.suffix == ".npz":
            npz_candidates.append(data_path)
        elif data_path.is_dir():
            npz_candidates.append(data_path / "cylinder_crop.npz")
            npz_candidates.extend(sorted(data_path.glob("*.npz")))

        for npz_file in npz_candidates:
            if npz_file.is_file():
                with np.load(npz_file, allow_pickle=False) as raw:
                    xy = np.asarray(raw["xy"], dtype=np.float32)
                    times = np.asarray(raw["times"], dtype=np.float64)
                    if "fields" in raw:
                        fields = np.asarray(raw["fields"], dtype=np.float32)
                    elif "uv" in raw:
                        fields = np.asarray(raw["uv"], dtype=np.float32)
                    else:
                        raise ValueError(f"{npz_file} must contain 'fields' or 'uv'")
                return xy, times, fields

        # Fallback: separate .npy files
        xy_file = data_path / d_cfg.get("xy_file", "xy.npy")
        times_file = data_path / d_cfg.get("times_file", "times.npy")
        fields_file = data_path / d_cfg.get("fields_file", "fields.npy")
        if xy_file.is_file() and times_file.is_file() and fields_file.is_file():
            return (
                np.load(xy_file).astype(np.float32),
                np.load(times_file).astype(np.float64),
                np.load(fields_file).astype(np.float32),
            )

        raise FileNotFoundError(
            f"Could not find cylinder .npz or .npy files at {data_path}. "
            "Pass --data_dir Data/prepared/cylinder_crop.npz."
        )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict:
        h = self.history_steps
        k = self.rollout_steps
        history = self.fields[idx : idx + h]          # (H, N, C)
        target = self.fields[idx + h : idx + h + k]   # (K, N, C)
        return {
            "geom": self.geom_features,
            "history": history,
            "target": target,
            "wall_mask": self.wall_mask,
        }
