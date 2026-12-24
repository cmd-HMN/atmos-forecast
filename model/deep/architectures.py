from __future__ import annotations

from typing import Any


def require_torch() -> tuple[Any, Any, Any]:
    try:
        import torch
        import torch.nn.functional as F
        from torch import nn
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for model/deep. Install with: uv sync --extra deep"
        ) from exc
    return torch, nn, F


def build_sequence_net(
    arch: str,
    n_feat: int,
    seq_len: int,
    n_cont: int = 7,
) -> Any:
    torch, nn, F = require_torch()

    class MultiTaskHead(nn.Module):
        def __init__(self, in_dim: int, feat_dim: int, dropout: float = 0.25) -> None:
            super().__init__()
            self.drop = nn.Dropout(dropout)
            self.head_cont = nn.Linear(in_dim, n_cont)
            self.head_rain = nn.Linear(in_dim, 1)
            self.head_wet = nn.Linear(in_dim, 1)
            self.hw_norm = nn.LayerNorm(feat_dim)
            self.hw_cont = nn.Linear(feat_dim, n_cont)
            self.hw_rain = nn.Linear(feat_dim, 1)
            self.hw_wet = nn.Linear(feat_dim, 1)

        def forward(
            self,
            h: Any,
            x_last: Any,
            p_scaled: Any,
        ) -> tuple[Any, Any, Any]:
            h = self.drop(h)
            xl = self.hw_norm(x_last)
            yc = p_scaled + self.head_cont(h) + self.hw_cont(xl)
            yr_logit = (self.head_rain(h) + self.hw_rain(xl)).squeeze(-1)
            yw = (self.head_wet(h) + self.hw_wet(xl)).squeeze(-1)
            return yc, yr_logit, yw

    class ResidualBiGRUNet(nn.Module):
        def __init__(self, d_model: int = 96, dropout: float = 0.3) -> None:
            super().__init__()
            self.in_drop = nn.Dropout(0.15)
            self.proj = nn.Sequential(
                nn.Linear(n_feat, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.gru = nn.GRU(
                d_model,
                d_model,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=dropout,
            )
            self.attn = nn.Linear(d_model * 2, 1)
            self.out_norm = nn.LayerNorm(d_model * 4)
            self.head = MultiTaskHead(d_model * 4, n_feat, dropout=dropout)

        def forward(self, x: Any, p_scaled: Any) -> tuple[Any, Any, Any]:
            h = self.proj(self.in_drop(x))
            seq_out, _ = self.gru(h)
            w = torch.softmax(self.attn(seq_out), dim=1)
            ctx = (seq_out * w).sum(dim=1)
            feat = self.out_norm(torch.cat([ctx, seq_out[:, -1, :]], dim=-1))
            return self.head(feat, x[:, -1, :], p_scaled)

    class ResidualPatchTSTNet(nn.Module):
        def __init__(
            self,
            patch_len: int = 6,
            stride: int = 3,
            d_model: int = 128,
            n_heads: int = 4,
            dropout: float = 0.25,
        ) -> None:
            super().__init__()
            eff_patch = min(patch_len, seq_len)
            eff_stride = min(stride, eff_patch)
            self.patch_len = eff_patch
            self.stride = eff_stride
            n_patches = (seq_len - eff_patch) // eff_stride + 1
            self.in_drop = nn.Dropout(0.15)
            self.patch_proj = nn.Sequential(
                nn.Linear(eff_patch * n_feat, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.pos_emb = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                enc_layer, num_layers=2, enable_nested_tensor=False
            )
            self.attn = nn.Linear(d_model, 1)
            self.out_norm = nn.LayerNorm(d_model * 2)
            self.head = MultiTaskHead(d_model * 2, n_feat, dropout=dropout)

        def forward(self, x: Any, p_scaled: Any) -> tuple[Any, Any, Any]:
            batch_size = x.size(0)
            patches = self.in_drop(x).unfold(
                dimension=1, size=self.patch_len, step=self.stride
            )
            patches = patches.reshape(batch_size, patches.size(1), -1)
            tok = self.patch_proj(patches) + self.pos_emb
            enc = self.encoder(tok)
            w = torch.softmax(self.attn(enc), dim=1)
            ctx = (enc * w).sum(dim=1)
            feat = self.out_norm(torch.cat([ctx, enc[:, -1, :]], dim=-1))
            return self.head(feat, x[:, -1, :], p_scaled)

    class ResidualITransformerNet(nn.Module):
        def __init__(
            self,
            d_model: int = 64,
            n_heads: int = 4,
            dropout: float = 0.25,
        ) -> None:
            super().__init__()
            self.in_drop = nn.Dropout(0.15)
            self.var_proj = nn.Sequential(
                nn.Linear(seq_len, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.var_emb = nn.Parameter(torch.randn(1, n_feat, d_model) * 0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                enc_layer, num_layers=2, enable_nested_tensor=False
            )
            pool_k = min(16, n_feat)
            self.var_pool = nn.Linear(n_feat, pool_k)
            self.out_norm = nn.LayerNorm(pool_k * d_model)
            self.head = MultiTaskHead(pool_k * d_model, n_feat, dropout=dropout)

        def forward(self, x: Any, p_scaled: Any) -> tuple[Any, Any, Any]:
            xv = self.in_drop(x).transpose(1, 2)
            tok = self.var_proj(xv) + self.var_emb
            enc = self.encoder(tok)
            pooled = (
                self.var_pool(enc.transpose(1, 2))
                .transpose(1, 2)
                .reshape(x.size(0), -1)
            )
            feat = self.out_norm(pooled)
            return self.head(feat, x[:, -1, :], p_scaled)

    class ResidualDLinearGRNNet(nn.Module):
        def __init__(self, d_hidden: int = 192, dropout: float = 0.3) -> None:
            super().__init__()
            kernel = min(13, seq_len if seq_len % 2 == 1 else max(1, seq_len - 1))
            self.avg = nn.AvgPool1d(
                kernel_size=kernel, stride=1, padding=kernel // 2
            )
            self.trend_lin = nn.Linear(seq_len, 4)
            self.seas_lin = nn.Linear(seq_len, 4)
            self.in_drop = nn.Dropout(0.15)
            in_dim = n_feat * 8 + n_feat
            self.fc1 = nn.Linear(in_dim, d_hidden)
            self.fc2 = nn.Linear(d_hidden, d_hidden)
            self.gate = nn.Linear(d_hidden, d_hidden)
            self.norm = nn.LayerNorm(d_hidden)
            self.drop = nn.Dropout(dropout)
            self.head = MultiTaskHead(d_hidden, n_feat, dropout=dropout)

        def forward(self, x: Any, p_scaled: Any) -> tuple[Any, Any, Any]:
            xd = self.in_drop(x)
            xt = xd.transpose(1, 2)
            trend = self.avg(xt)
            seas = xt - trend
            t_out = self.trend_lin(trend).reshape(x.size(0), -1)
            s_out = self.seas_lin(seas).reshape(x.size(0), -1)
            h = F.gelu(self.fc1(torch.cat([t_out, s_out, xd[:, -1, :]], dim=-1)))
            h = self.drop(h)
            h = self.norm(h + F.gelu(self.fc2(h)) * torch.sigmoid(self.gate(h)))
            return self.head(h, x[:, -1, :], p_scaled)

    builders = {
        "res_bigru": ResidualBiGRUNet,
        "patchtst_res": ResidualPatchTSTNet,
        "itransformer_res": ResidualITransformerNet,
        "dlinear_grn": ResidualDLinearGRNNet,
    }
    if arch not in builders:
        raise ValueError(f"Unknown sequence architecture: {arch}")
    return builders[arch]()
