"""Single-stage CC-RefineNet (562K trainable params): irregular contour tokenization and comparison."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .contours import ContourPartition


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


class BankAttention(nn.Module):
    """Temperature-scaled cosine cross-attention between contour tokens and learnable prototypes."""

    def __init__(self, dim: int, temperature: float, dropout: float):
        super().__init__()
        self.temperature = float(temperature)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, tokens: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
        q = F.normalize(self.q(tokens), dim=-1, eps=1e-8)
        k = F.normalize(self.k(bank), dim=-1, eps=1e-8)
        weights = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / self.temperature, dim=-1)
        context = torch.matmul(weights, self.v(bank))
        return self.norm(tokens + self.dropout(self.out(context)))


class RelationBlock(nn.Module):
    """Contour comparison layer: learnable-prototype cross-attention + intra-image self-attention."""

    def __init__(
        self,
        dim: int,
        heads: int,
        ffn_dim: int,
        dropout: float,
        temperature: float,
        *,
        use_prototype_attention: bool = True,
        use_self_attention: bool = True,
    ):
        super().__init__()
        self.proto_attn = BankAttention(dim, temperature, dropout) if use_prototype_attention else None
        self.self_attn = (
            nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=heads,
                dim_feedforward=ffn_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=False,
            )
            if use_self_attention
            else None
        )

    def forward(self, tokens: torch.Tensor, prototypes: torch.Tensor | None) -> torch.Tensor:
        x = tokens
        if self.proto_attn is not None and prototypes is not None:
            x = self.proto_attn(x, prototypes)
        if self.self_attn is not None:
            x = self.self_attn(x)
        return x


class CCRefineNet(nn.Module):
    """Single-stage Contour-Comparison RefineNet (562,035 trainable params under default config).

    Pipeline:
      1. 1x1 projection of frozen DINOv2 (+ optional Dc channel) -> (d, G, G), upsampled to pooling grid.
      2. Exact vectorized scatter pooling (Mean + optional Max) over irregular physical contours {C_1..C_K}
         concatenated with optional 5-D contour position/shape MLP -> K contour tokens (K, d).
      3. 2-layer Contour Transformer: learnable prototype cross-attention + intra-image self-attention.
      4. Residual scoring head -> direct full-resolution contour anomaly map.
    """

    def __init__(
        self,
        input_channels: int = 3073,
        dim: int = 96,
        heads: int = 2,
        ffn_dim: int = 192,
        layers: int = 2,
        dropout: float = 0.10,
        num_prototypes: int = 32,
        temperature: float = 0.07,
        *,
        use_max_pool: bool = True,
        use_geometry: bool = True,
        use_learnable_prototypes: bool = True,
        use_self_attention: bool = True,
        use_base_residual: bool = True,
    ):
        super().__init__()
        self.input_channels = int(input_channels)
        self.dim = int(dim)
        self.use_max_pool = bool(use_max_pool)
        self.use_geometry = bool(use_geometry)
        self.use_learnable_prototypes = bool(use_learnable_prototypes)
        self.use_self_attention = bool(use_self_attention)
        self.use_base_residual = bool(use_base_residual)

        # Keep parameter allocation order identical to finalized benchmark checkpoint initialization.
        if self.use_learnable_prototypes:
            self.learnable_bank = nn.Parameter(torch.randn(int(num_prototypes), self.dim) * 0.02)
        else:
            self.register_parameter("learnable_bank", None)

        gn_groups = 8 if self.dim % 8 == 0 else 1
        self.feature_proj = nn.Sequential(
            nn.Conv2d(self.input_channels, self.dim, kernel_size=1, bias=True),
            nn.GroupNorm(gn_groups, self.dim),
            nn.GELU(),
        )

        fusion_in = self.dim
        if self.use_max_pool:
            fusion_in += self.dim
        if self.use_geometry:
            self.geom_mlp = nn.Sequential(
                nn.Linear(5, self.dim // 2),
                nn.GELU(),
                nn.Linear(self.dim // 2, self.dim // 2),
            )
            fusion_in += self.dim // 2
        else:
            self.geom_mlp = None

        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, self.dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.dim, self.dim),
            nn.LayerNorm(self.dim),
        )

        if self.use_learnable_prototypes or self.use_self_attention:
            self.blocks = nn.ModuleList(
                RelationBlock(
                    self.dim,
                    heads,
                    ffn_dim,
                    dropout,
                    temperature,
                    use_prototype_attention=self.use_learnable_prototypes,
                    use_self_attention=self.use_self_attention,
                )
                for _ in range(int(layers))
            )
        else:
            self.blocks = nn.ModuleList()

        self.head = nn.Sequential(
            nn.Linear(self.dim, max(self.dim // 2, 1)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(self.dim // 2, 1), 1),
        )
        if self.use_base_residual:
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)
            self.base_scale = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
            self.base_bias = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        else:
            self.register_parameter("base_scale", None)
            self.register_parameter("base_bias", None)

    @classmethod
    def from_config(cls, cfg: dict) -> "CCRefineNet":
        m_cfg = cfg["model"]
        backbone_dim = int(cfg["backbone"]["output_dim"])
        in_ch = backbone_dim + (1 if m_cfg["use_dc_channel"] else 0)
        return cls(
            input_channels=in_ch,
            dim=int(m_cfg["token_dim"]),
            heads=int(m_cfg["attention_heads"]),
            ffn_dim=int(m_cfg["ffn_dim"]),
            layers=int(m_cfg["transformer_layers"]),
            dropout=float(m_cfg["dropout"]),
            num_prototypes=int(m_cfg["num_prototypes"]),
            temperature=float(m_cfg["prototype_temperature"]),
            use_max_pool=bool(m_cfg["use_max_pool"]),
            use_geometry=bool(m_cfg["use_geometry"]),
            use_learnable_prototypes=bool(m_cfg["use_learnable_prototypes"]),
            use_self_attention=bool(m_cfg["use_self_attention"]),
            use_base_residual=bool(m_cfg["use_base_residual"]),
        )

    def forward_regions(
        self,
        image_feature: torch.Tensor,
        partition: ContourPartition,
    ) -> torch.Tensor:
        """Return per-contour residual logits of shape (K,)."""
        device = image_feature.device
        k = partition.n_regions
        gh, gw = partition.label_grid.shape

        proj = self.feature_proj(image_feature)
        proj_up = F.interpolate(proj, size=(gh, gw), mode="bilinear", align_corners=False)[0]
        flat_feat = proj_up.reshape(self.dim, -1).transpose(0, 1).contiguous()
        flat_label = torch.from_numpy(partition.label_grid.ravel()).to(device=device, dtype=torch.long)

        counts = torch.bincount(flat_label, minlength=k).clamp_min(1).to(flat_feat.dtype).unsqueeze(1)
        region_sum = torch.zeros((k, self.dim), device=device, dtype=flat_feat.dtype)
        region_sum.index_add_(0, flat_label, flat_feat)
        region_mean = region_sum / counts

        parts: list[torch.Tensor] = [region_mean]

        if self.use_max_pool:
            region_max = torch.full((k, self.dim), -1e4, device=device, dtype=flat_feat.dtype)
            region_max.scatter_reduce_(
                0,
                flat_label.unsqueeze(1).expand(-1, self.dim),
                flat_feat,
                reduce="amax",
                include_self=False,
            )
            parts.append(region_max)

        if self.geom_mlp is not None:
            geom = torch.from_numpy(partition.geometry).to(device=device, dtype=flat_feat.dtype)
            parts.append(self.geom_mlp(geom))

        tokens = self.fusion(torch.cat(parts, dim=-1)).unsqueeze(0)
        protos = (
            F.normalize(self.learnable_bank, dim=-1, eps=1e-8).unsqueeze(0)
            if (self.use_learnable_prototypes and self.learnable_bank is not None)
            else None
        )
        for block in self.blocks:
            tokens = block(tokens, protos)
        return self.head(tokens[0]).squeeze(-1)

    def compose_pixel_map(
        self,
        region_logits: torch.Tensor,
        base_distance_full: torch.Tensor,
        partition: ContourPartition,
    ) -> torch.Tensor:
        """Map per-contour logits back onto exact full-resolution irregular contour pixels."""
        device = region_logits.device
        label_full = torch.from_numpy(partition.label_full.astype(np.int64)).to(device)
        contour_map = region_logits[label_full]
        if self.use_base_residual:
            assert self.base_scale is not None and self.base_bias is not None
            scale = F.softplus(self.base_scale)
            return scale * (base_distance_full - self.base_bias) + contour_map
        return contour_map
