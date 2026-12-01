import os
import math
import argparse
import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.dataset import CylinderMeshDataset
from utils.losses import CylinderFlowLoss
from models.transolver_temporal import TemporalTransolver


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
def evaluate(model, loader, criterion, device):
    model.eval()
    metrics = {"total": 0.0, "rel_l2": 0.0, "mse": 0.0, "wall_bc": 0.0}
    num_batches = 0

    for batch in loader:
        geom = batch["geom"].to(device)
        history = batch["history"].to(device)
        target = batch["target"].to(device)
        wall_mask = batch["wall_mask"].to(device)

        steps = target.shape[1]
        preds = rollout_step(model, geom, history, steps=steps, training=False)
        _, batch_metrics = criterion(preds, target, wall_mask)

        for k in metrics:
            metrics[k] += batch_metrics[k]
        num_batches += 1

    return {k: v / max(1, num_batches) for k, v in metrics.items()}


def main():
    parser = argparse.ArgumentParser(description="Train SOTA Temporal Transolver on Cylinder Flow")
    parser.add_argument("--config", type=str, default="configs/cylinder_transolver.yaml")
    parser.add_argument("--data_dir", type=str, default=None, help="Override data directory from config")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    if args.data_dir is not None:
        cfg["data"]["data_dir"] = args.data_dir

    set_seed(cfg["seed"])
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg["training"]["save_dir"], exist_ok=True)

    # 1. Load Datasets
    train_ds = CylinderMeshDataset(cfg, split="train")
    val_cfg = {**cfg, "data": {**cfg["data"], "val_rollout_steps": cfg["training"]["eval_rollout_horizon"]}}
    val_ds = CylinderMeshDataset(val_cfg, split="val", stats=train_ds.stats)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    geom_dim = train_ds.geom_features.shape[-1]
    num_channels = train_ds.num_channels
    print(f"Loaded Cylinder Mesh: {train_ds.num_nodes} nodes | {num_channels} channels | dt={train_ds.dt:.5f}")
    print(f"Train samples: {len(train_ds)} | Val rollout samples: {len(val_ds)}")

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
    print(f"Model: {m_cfg['name']} | Trainable Params: {param_count:,}")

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
    for epoch in range(1, cfg["training"]["epochs"] + 1):
        model.train()
        train_loss = 0.0
        train_rel_l2 = 0.0

        for batch in train_loader:
            geom = batch["geom"].to(device)
            history = batch["history"].to(device)
            target = batch["target"].to(device)
            wall_mask = batch["wall_mask"].to(device)

            optimizer.zero_grad()
            preds = rollout_step(
                model,
                geom,
                history,
                steps=target.shape[1],
                pushforward_prob=cfg["training"]["pushforward_prob"],
                training=True,
            )
            loss, metrics = criterion(preds, target, wall_mask)
            loss.backward()

            if cfg["training"]["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip"])

            optimizer.step()
            train_loss += metrics["total"]
            train_rel_l2 += metrics["rel_l2"]

        scheduler.step()
        train_loss /= max(1, len(train_loader))
        train_rel_l2 /= max(1, len(train_loader))

        if epoch % cfg["training"]["log_interval"] == 0 or epoch == 1:
            val_metrics = evaluate(model, val_loader, criterion, device)
            print(
                f"Epoch [{epoch:03d}/{cfg['training']['epochs']:03d}] | "
                f"Train Loss: {train_loss:.5f} (RelL2: {train_rel_l2:.5f}) | "
                f"Val {cfg['training']['eval_rollout_horizon']}-Step RelL2: {val_metrics['rel_l2']:.5f}"
            )

            if val_metrics["rel_l2"] < best_val_rel_l2:
                best_val_rel_l2 = val_metrics["rel_l2"]
                ckpt_path = os.path.join(cfg["training"]["save_dir"], "best_model.pt")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "stats": train_ds.stats,
                    "config": cfg,
                    "best_val_rel_l2": best_val_rel_l2,
                }, ckpt_path)


if __name__ == "__main__":
    main()