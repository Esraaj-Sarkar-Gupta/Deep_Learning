import ast
import csv
import json
import os
import math
import time
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.dataset import CylinderMeshDataset
from utils.losses import CylinderFlowLoss
from models.transolver_temporal import TemporalTransolver


def load_yaml_config(path: str) -> dict:
    """Load YAML config with PyYAML if installed, or pure-Python fallback parser."""
    try:
        import yaml  # type: ignore
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except ModuleNotFoundError:
        pass

    root: dict = {}
    stack: list[tuple[int, dict]] = [(-1, root)]

    def parse_scalar(val: str):
        # Strip inline comment outside quotes
        in_quote = None
        for idx, ch in enumerate(val):
            if ch in ("'", '"'):
                in_quote = None if in_quote == ch else (ch if in_quote is None else in_quote)
            elif ch == "#" and in_quote is None:
                val = val[:idx]
                break
        val = val.strip()
        low = val.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        if low in ("null", "none", "~"):
            return None
        try:
            return ast.literal_eval(val)
        except Exception:
            try:
                return float(val)
            except ValueError:
                return val.strip("\"'")

    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            indent = len(raw_line) - len(raw_line.lstrip(" "))
            if ":" not in stripped:
                continue
            key, rest = stripped.split(":", 1)
            key = key.strip()
            rest = rest.strip()
            while len(stack) > 1 and indent <= stack[-1][0]:
                stack.pop()
            parent = stack[-1][1]
            # Check if rest is empty or comment-only
            if not rest or rest.startswith("#"):
                new_dict: dict = {}
                parent[key] = new_dict
                stack.append((indent, new_dict))
            else:
                parent[key] = parse_scalar(rest)
    return root


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_cosine_schedule_with_warmup(optimizer, warmup_epochs, total_epochs):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return max(1e-2, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def rollout_step(model, geom, history, steps, pushforward_prob=0.0, training=True):
    """
    Autoregressively unrolls the model for `steps` frames.
    Uses pushforward gradient detachment during training to prevent error explosion.
    """
    preds = []
    curr_hist = history.clone()  # (B, H, N, C)

    for k in range(steps):
        if training and k > 0 and pushforward_prob > 0.0:
            if torch.rand(1).item() < pushforward_prob:
                curr_hist = curr_hist.detach()

        next_state = model(geom, curr_hist)  # (B, N, C)
        preds.append(next_state)
        curr_hist = torch.cat([curr_hist[:, 1:], next_state.unsqueeze(1)], dim=1)

    return torch.stack(preds, dim=1)  # (B, K, N, C)


@torch.no_grad()
def evaluate(model, loader, criterion, device, stats=None, use_amp=False):
    model.eval()
    metrics = {"total": 0.0, "rel_l2": 0.0, "mse": 0.0, "wall_bc": 0.0}
    num_batches = 0

    phys_err_sq = None
    phys_tru_sq = None
    total_pts = 0

    mean_t = torch.as_tensor(stats["mean"], device=device) if stats is not None else None
    std_t = torch.as_tensor(stats["std"], device=device) if stats is not None else None

    for batch in loader:
        geom = batch["geom"].to(device)
        history = batch["history"].to(device)
        target = batch["target"].to(device)
        wall_mask = batch["wall_mask"].to(device)

        steps = target.shape[1]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            preds = rollout_step(model, geom, history, steps=steps, training=False)
        preds = preds.float()
        _, batch_metrics = criterion(preds, target, wall_mask)

        for k in metrics:
            metrics[k] += batch_metrics[k]
        num_batches += 1

        if mean_t is not None and std_t is not None:
            phys_pred = preds * std_t + mean_t
            phys_true = target * std_t + mean_t
            diff_sq = (phys_pred - phys_true).pow(2).sum(dim=(0, 1, 2)).cpu().numpy().astype(np.float64)
            true_sq = phys_true.pow(2).sum(dim=(0, 1, 2)).cpu().numpy().astype(np.float64)
            if phys_err_sq is None:
                phys_err_sq = diff_sq
                phys_tru_sq = true_sq
            else:
                phys_err_sq += diff_sq
                phys_tru_sq += true_sq
            total_pts += int(target.shape[0] * target.shape[1] * target.shape[2])

    out = {k: v / max(1, num_batches) for k, v in metrics.items()}
    if phys_err_sq is not None and phys_tru_sq is not None:
        rmse = np.sqrt(phys_err_sq / max(1, total_pts))
        rel_l2_pct = 100.0 * np.sqrt(phys_err_sq / np.maximum(phys_tru_sq, 1e-30))
        ch_names = ("u", "v", "p")[: len(rmse)]
        out["physical_rmse"] = {c: float(rmse[i]) for i, c in enumerate(ch_names)}
        out["physical_rel_l2_pct"] = {c: float(rel_l2_pct[i]) for i, c in enumerate(ch_names)}
    return out


def main():
    parser = argparse.ArgumentParser(description="Train SOTA Temporal Transolver on Cylinder Flow")
    parser.add_argument("--config", type=str, default="configs/cylinder_transolver.yaml")
    parser.add_argument("--data_dir", type=str, default=None, help="Override data directory or .npz path")
    parser.add_argument("--save_dir", type=str, default=None, help="Override save/run directory")
    parser.add_argument("--batch_size", type=int, default=None, help="Optional batch size override")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)

    if args.data_dir is not None:
        cfg["data"]["data_dir"] = args.data_dir
    if args.save_dir is not None:
        cfg["training"]["save_dir"] = args.save_dir
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size

    set_seed(cfg["seed"])
    use_cuda = torch.cuda.is_available() and cfg["device"] != "cpu"
    device = torch.device(cfg["device"] if use_cuda else "cpu")
    use_amp = bool(use_cuda and torch.cuda.is_bf16_supported())
    save_dir = Path(cfg["training"]["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{cfg['experiment_name']}] Device: {device} | bf16 AMP: {use_amp}", flush=True)

    # 1. Load Datasets
    train_ds = CylinderMeshDataset(cfg, split="train")
    val_cfg = {**cfg, "data": {**cfg["data"], "val_rollout_steps": cfg["training"]["eval_rollout_horizon"]}}
    val_ds = CylinderMeshDataset(val_cfg, split="val", stats=train_ds.stats)
    test_ds = CylinderMeshDataset(val_cfg, split="test", stats=train_ds.stats)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=2,
        pin_memory=use_cuda,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=2,
        pin_memory=use_cuda,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=2,
        pin_memory=use_cuda,
    )

    geom_dim = train_ds.geom_features.shape[-1]
    num_channels = train_ds.num_channels
    print(
        f"Loaded Cylinder Mesh: {train_ds.num_nodes:,} nodes | {num_channels} channels | "
        f"wall_nodes={int(train_ds.wall_mask.sum().item())} | dt={train_ds.dt:.5f}",
        flush=True,
    )
    print(
        f"Train samples: {len(train_ds)} (K={train_ds.rollout_steps}) | "
        f"Val samples: {len(val_ds)} (K={val_ds.rollout_steps}) | "
        f"Test samples: {len(test_ds)} (K={test_ds.rollout_steps})",
        flush=True,
    )

    # 2. Build Temporal Transolver Model
    m_cfg = cfg["model"]
    model = TemporalTransolver(
        geom_dim=geom_dim,
        num_channels=num_channels,
        history_steps=cfg["data"]["history_steps"],
        hidden_dim=m_cfg["hidden_dim"],
        num_layers=m_cfg["num_layers"],
        num_heads=m_cfg["num_heads"],
        slice_num=m_cfg["slice_num"],
        mlp_ratio=m_cfg["mlp_ratio"],
        dropout=m_cfg["dropout"],
        predict_delta=m_cfg["predict_delta"],
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {m_cfg['name']} | Trainable Params: {param_count:,}", flush=True)

    # 3. Optimizer, Scheduler & Physics Loss
    criterion = CylinderFlowLoss(cfg["training"]["loss_weights"], norm_stats=train_ds.stats)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        warmup_epochs=cfg["training"]["warmup_epochs"],
        total_epochs=cfg["training"]["epochs"],
    )

    # 4. Training Loop
    best_val_rel_l2 = float("inf")
    best_val_metrics = None
    history_rows = []
    t0 = time.time()

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        model.train()
        train_loss = 0.0
        train_rel_l2 = 0.0

        for batch in train_loader:
            geom = batch["geom"].to(device)
            history = batch["history"].to(device)
            target = batch["target"].to(device)
            wall_mask = batch["wall_mask"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                preds = rollout_step(
                    model,
                    geom,
                    history,
                    steps=target.shape[1],
                    pushforward_prob=cfg["training"]["pushforward_prob"],
                    training=True,
                )
            loss, metrics = criterion(preds.float(), target, wall_mask)
            loss.backward()

            if cfg["training"]["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip"])

            optimizer.step()
            train_loss += metrics["total"]
            train_rel_l2 += metrics["rel_l2"]

        scheduler.step()
        train_loss /= max(1, len(train_loader))
        train_rel_l2 /= max(1, len(train_loader))

        if epoch % cfg["training"]["log_interval"] == 0 or epoch == 1 or epoch == cfg["training"]["epochs"]:
            val_metrics = evaluate(model, val_loader, criterion, device, stats=train_ds.stats, use_amp=use_amp)
            p_rl2 = val_metrics.get("physical_rel_l2_pct", {})
            u_pct = p_rl2.get("u", float("nan"))
            v_pct = p_rl2.get("v", float("nan"))
            p_pct = p_rl2.get("p", float("nan"))
            elapsed = time.time() - t0
            print(
                f"Epoch [{epoch:03d}/{cfg['training']['epochs']:03d}] | "
                f"Train Loss: {train_loss:.5f} (RelL2: {train_rel_l2:.5f}) | "
                f"Val {val_ds.rollout_steps}-Step RelL2: {val_metrics['rel_l2']:.5f} "
                f"(phys u={u_pct:.2f}% v={v_pct:.2f}% p={p_pct:.2f}%) | {elapsed:.1f}s",
                flush=True,
            )
            history_rows.append([
                epoch, train_loss, train_rel_l2,
                val_metrics["total"], val_metrics["rel_l2"],
                u_pct, v_pct, p_pct, round(elapsed, 2),
            ])

            if val_metrics["rel_l2"] < best_val_rel_l2:
                best_val_rel_l2 = val_metrics["rel_l2"]
                best_val_metrics = val_metrics
                ckpt_path = save_dir / "best_model.pt"
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "stats": train_ds.stats,
                    "config": cfg,
                    "best_val_rel_l2": best_val_rel_l2,
                }, ckpt_path)

    # 5. Final evaluation of best checkpoint on validation & test splits
    best_ckpt = torch.load(save_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    final_val = evaluate(model, val_loader, criterion, device, stats=train_ds.stats, use_amp=use_amp)
    final_test = evaluate(model, test_loader, criterion, device, stats=train_ds.stats, use_amp=use_amp)
    total_elapsed = round(time.time() - t0, 2)

    with (save_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_rel_l2", "val_loss", "val_rel_l2", "val_phys_u_pct", "val_phys_v_pct", "val_phys_p_pct", "elapsed_s"])
        w.writerows(history_rows)

    summary = {
        "experiment_name": cfg["experiment_name"],
        "model": m_cfg["name"],
        "trainable_params": param_count,
        "num_nodes": train_ds.num_nodes,
        "num_channels": num_channels,
        "dt": train_ds.dt,
        "history_steps": train_ds.history_steps,
        "train_rollout_steps": train_ds.rollout_steps,
        "val_rollout_steps": val_ds.rollout_steps,
        "test_rollout_steps": test_ds.rollout_steps,
        "best_epoch": int(best_ckpt["epoch"]),
        "elapsed_seconds": total_elapsed,
        "val_metrics": final_val,
        "test_metrics": final_test,
        "config": cfg,
    }
    with (save_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\nTraining complete in {total_elapsed:.1f}s (best epoch {best_ckpt['epoch']}) | "
        f"Test {test_ds.rollout_steps}-step phys rL2: {final_test.get('physical_rel_l2_pct')} | "
        f"Saved to {save_dir.resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
