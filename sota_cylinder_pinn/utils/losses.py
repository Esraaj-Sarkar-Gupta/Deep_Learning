import torch
import torch.nn as nn


class CylinderFlowLoss(nn.Module):
    """
    Combines:
      1. Relative L2 error (scale-invariant across u, v, p fields)
      2. Pointwise MSE
      3. No-slip boundary enforcement on cylinder wall nodes (u=0, v=0)
    """

    def __init__(self, weights, norm_stats=None):
        super().__init__()
        self.w_rel = weights.get("rel_l2", 1.0)
        self.w_mse = weights.get("mse", 0.1)
        self.w_bc = weights.get("wall_bc", 0.2)
        self.norm_stats = norm_stats

    def relative_l2(self, pred, target):
        # pred, target: (B, K, N, C)
        diff_norm = torch.norm(pred - target, p=2, dim=2)         # (B, K, C)
        target_norm = torch.norm(target, p=2, dim=2) + 1e-6       # (B, K, C)
        return (diff_norm / target_norm).mean()

    def wall_noslip_loss(self, pred, wall_mask):
        # Enforce physical u=0, v=0 on the cylinder surface in physical units
        if self.norm_stats is None or wall_mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device)

        mean = torch.as_tensor(self.norm_stats["mean"], device=pred.device)  # (1, 1, 1, C)
        std = torch.as_tensor(self.norm_stats["std"], device=pred.device)
        phys_pred = pred * std + mean

        # First 2 channels are velocity (u, v)
        vel_mag_sq = (phys_pred[..., :2] ** 2).sum(dim=-1)  # (B, K, N)
        mask = wall_mask.unsqueeze(1)                       # (B, 1, N)
        return (vel_mag_sq * mask).sum() / (mask.sum() * pred.shape[1] + 1e-6)

    def forward(self, pred, target, wall_mask):
        l_rel = self.relative_l2(pred, target)
        l_mse = torch.mean((pred - target) ** 2)
        l_bc = self.wall_noslip_loss(pred, wall_mask)

        total = self.w_rel * l_rel + self.w_mse * l_mse + self.w_bc * l_bc
        return total, {
            "total": total.item(),
            "rel_l2": l_rel.item(),
            "mse": l_mse.item(),
            "wall_bc": l_bc.item(),
        }