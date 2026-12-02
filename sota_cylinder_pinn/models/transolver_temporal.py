import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class PhysicsAttentionIrregularMesh(nn.Module):
    """
    Physics-Attention mechanism (Wu et al., ICML 2024) enhanced with learnable
    slice temperature (Transolver++ style) for sharp boundary-layer & wake separation.
    Complexity: O(N * M * D + M^2 * D) instead of O(N^2 * D).
    """

    def __init__(self, dim, heads=8, dim_head=32, dropout=0.0, slice_num=64):
        super().__init__()
        inner_dim = dim_head * heads
        self.dim_head = dim_head
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.slice_num = slice_num

        # Learnable temperature per head for sharper physical state assignment
        self.temperature = nn.Parameter(torch.ones(1, heads, 1, 1) * 0.5)

        self.in_project_x = nn.Linear(dim, inner_dim)
        self.in_project_fx = nn.Linear(dim, inner_dim)
        self.in_project_slice = nn.Linear(dim_head, slice_num)
        nn.init.orthogonal_(self.in_project_slice.weight)

        self.to_q = nn.Linear(dim_head, dim_head, bias=False)
        self.to_k = nn.Linear(dim_head, dim_head, bias=False)
        self.to_v = nn.Linear(dim_head, dim_head, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # x: (B, N, D)
        B, N, _ = x.shape

        fx_mid = self.in_project_fx(x).reshape(B, N, self.heads, self.dim_head).transpose(1, 2)
        x_mid = self.in_project_x(x).reshape(B, N, self.heads, self.dim_head).transpose(1, 2)

        # 1. Softly assign N mesh nodes into M physical state slices
        temp = torch.clamp(self.temperature, min=0.1, max=2.0)
        slice_weights = F.softmax(self.in_project_slice(x_mid) / temp, dim=-1)  # (B, H, N, M)
        slice_norm = slice_weights.sum(dim=2, keepdim=True) + 1e-5              # (B, H, 1, M)

        # Aggregate node features into physical slice tokens: (B, H, M, D_h)
        slice_tokens = torch.einsum("bhnc,bhnm->bhmc", fx_mid, slice_weights)
        slice_tokens = slice_tokens / slice_norm.transpose(-1, -2)

        # 2. Self-Attention across physical slice tokens
        q = self.to_q(slice_tokens)
        k = self.to_k(slice_tokens)
        v = self.to_v(slice_tokens)

        attn_scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn_probs = F.softmax(attn_scores, dim=-1)
        out_slice_tokens = torch.matmul(attn_probs, v)  # (B, H, M, D_h)

        # 3. Deslice physical tokens back onto unstructured mesh nodes
        out_x = torch.einsum("bhmc,bhnm->bhnc", out_slice_tokens, slice_weights)
        out_x = out_x.transpose(1, 2).reshape(B, N, -1)
        return self.to_out(out_x)


class MLP(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransolverBlock(nn.Module):
    def __init__(self, dim, heads, dim_head, mlp_ratio=2, dropout=0.0, slice_num=64):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = PhysicsAttentionIrregularMesh(
            dim=dim,
            heads=heads,
            dim_head=dim_head,
            dropout=dropout,
            slice_num=slice_num,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim=dim, hidden_dim=int(dim * mlp_ratio), dropout=dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TemporalTransolver(nn.Module):
    """
    Spatio-temporal Neural Operator for unsteady cylinder vortex shedding.
    Takes geometric features (B, N, G) and temporal history (B, H, N, C),
    and predicts the next physical state (B, N, C).
    """

    def __init__(
        self,
        geom_dim,
        num_channels,
        history_steps=4,
        hidden_dim=128,
        num_layers=6,
        num_heads=8,
        slice_num=64,
        mlp_ratio=2,
        dropout=0.05,
        predict_delta=True,
    ):
        super().__init__()
        self.num_channels = num_channels
        self.history_steps = history_steps
        self.predict_delta = predict_delta

        in_dim = geom_dim + history_steps * num_channels
        dim_head = hidden_dim // num_heads

        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.blocks = nn.ModuleList([
            TransolverBlock(
                dim=hidden_dim,
                heads=num_heads,
                dim_head=dim_head,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                slice_num=slice_num,
            )
            for _ in range(num_layers)
        ])

        self.norm_out = nn.LayerNorm(hidden_dim)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_channels),
        )

    def forward(self, geom, history):
        """
        geom:    (B, N, G)
        history: (B, H, N, C)
        returns: (B, N, C)
        """
        B, H, N, C = history.shape
        hist_flat = history.permute(0, 2, 1, 3).reshape(B, N, H * C)
        x = torch.cat([geom, hist_flat], dim=-1)  # (B, N, G + H*C)

        h = self.encoder(x)
        use_ckpt = self.training and N > 8000 and h.requires_grad
        for blk in self.blocks:
            if use_ckpt:
                h = checkpoint(blk, h, use_reentrant=False)
            else:
                h = blk(h)

        delta = self.decoder(self.norm_out(h))
        if self.predict_delta:
            return history[:, -1] + delta
        return delta