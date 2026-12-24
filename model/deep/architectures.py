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
            self.gru.flatten_parameters()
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

    class TSMixerBlock(nn.Module):
        def __init__(self, t_len: int, d_model: int, dropout: float = 0.25) -> None:
            super().__init__()
            self.norm_t = nn.LayerNorm(d_model)
            self.time_mlp = nn.Sequential(
                nn.Linear(t_len, t_len),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(t_len, t_len),
                nn.Dropout(dropout),
            )
            self.norm_c = nn.LayerNorm(d_model)
            self.feat_mlp = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model),
                nn.Dropout(dropout),
            )

        def forward(self, x: Any) -> Any:
            h = self.norm_t(x).transpose(1, 2)
            x = x + self.time_mlp(h).transpose(1, 2)
            x = x + self.feat_mlp(self.norm_c(x))
            return x

    class ResidualTSMixerNet(nn.Module):
        def __init__(
            self, d_model: int = 128, n_blocks: int = 3, dropout: float = 0.25
        ) -> None:
            super().__init__()
            self.in_drop = nn.Dropout(0.15)
            self.in_proj = nn.Sequential(
                nn.Linear(n_feat, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.blocks = nn.ModuleList(
                [TSMixerBlock(seq_len, d_model, dropout) for _ in range(n_blocks)]
            )
            self.attn = nn.Linear(d_model, 1)
            self.out_norm = nn.LayerNorm(d_model * 2)
            self.head = MultiTaskHead(d_model * 2, n_feat, dropout=dropout)

        def forward(self, x: Any, p_scaled: Any) -> tuple[Any, Any, Any]:
            h = self.in_proj(self.in_drop(x))
            for blk in self.blocks:
                h = blk(h)
            w = torch.softmax(self.attn(h), dim=1)
            ctx = (h * w).sum(dim=1)
            feat = self.out_norm(torch.cat([ctx, h[:, -1, :]], dim=-1))
            return self.head(feat, x[:, -1, :], p_scaled)

    class ModernTCNBlock(nn.Module):
        def __init__(
            self, d_model: int, kernel_size: int, dropout: float = 0.25
        ) -> None:
            super().__init__()
            k_eff = min(kernel_size, seq_len if seq_len % 2 == 1 else max(1, seq_len - 1))
            self.dw = nn.Conv1d(
                d_model,
                d_model,
                kernel_size=k_eff,
                padding=k_eff // 2,
                groups=d_model,
            )
            self.bn = nn.BatchNorm1d(d_model)
            self.pw1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1)
            self.pw2 = nn.Conv1d(d_model * 2, d_model, kernel_size=1)
            self.drop = nn.Dropout(dropout)

        def forward(self, x: Any) -> Any:
            h = self.bn(self.dw(x))
            h = self.drop(F.gelu(self.pw1(h)))
            h = self.drop(self.pw2(h))
            return x + h

    class ResidualModernTCNNet(nn.Module):
        def __init__(self, d_model: int = 128, dropout: float = 0.25) -> None:
            super().__init__()
            self.in_drop = nn.Dropout(0.15)
            self.stem = nn.Sequential(
                nn.Conv1d(n_feat, d_model, kernel_size=1),
                nn.BatchNorm1d(d_model),
                nn.GELU(),
            )
            self.blocks = nn.Sequential(
                ModernTCNBlock(d_model, kernel_size=7, dropout=dropout),
                ModernTCNBlock(d_model, kernel_size=15, dropout=dropout),
                ModernTCNBlock(d_model, kernel_size=7, dropout=dropout),
            )
            self.attn = nn.Linear(d_model, 1)
            self.out_norm = nn.LayerNorm(d_model * 2)
            self.head = MultiTaskHead(d_model * 2, n_feat, dropout=dropout)

        def forward(self, x: Any, p_scaled: Any) -> tuple[Any, Any, Any]:
            h = self.stem(self.in_drop(x).transpose(1, 2))
            h = self.blocks(h).transpose(1, 2)
            w = torch.softmax(self.attn(h), dim=1)
            ctx = (h * w).sum(dim=1)
            feat = self.out_norm(torch.cat([ctx, h[:, -1, :]], dim=-1))
            return self.head(feat, x[:, -1, :], p_scaled)

    class ResidualTimeMixerNet(nn.Module):
        def __init__(self, d_model: int = 96, dropout: float = 0.25) -> None:
            super().__init__()
            self.in_drop = nn.Dropout(0.15)
            self.proj = nn.Sequential(
                nn.Linear(n_feat, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            k_ma = min(13, seq_len if seq_len % 2 == 1 else max(1, seq_len - 1))
            self.avg_ma = nn.AvgPool1d(kernel_size=k_ma, stride=1, padding=k_ma // 2)
            self.d2_len = max(1, seq_len // 2)
            self.d4_len = max(1, seq_len // 4)
            self.mix1 = TSMixerBlock(seq_len, d_model, dropout)
            self.mix2 = TSMixerBlock(self.d2_len, d_model, dropout)
            self.mix4 = TSMixerBlock(self.d4_len, d_model, dropout)
            self.trend_head = nn.Linear(seq_len, 2)
            self.out_norm = nn.LayerNorm(d_model * 5)
            self.head = MultiTaskHead(d_model * 5, n_feat, dropout=dropout)

        def forward(self, x: Any, p_scaled: Any) -> tuple[Any, Any, Any]:
            h = self.proj(self.in_drop(x))
            ht = h.transpose(1, 2)
            trend = self.avg_ma(ht)
            seas = (ht - trend).transpose(1, 2)
            s1 = self.mix1(seas)[:, -1, :]
            seas_t = seas.transpose(1, 2)
            s2 = self.mix2(
                F.adaptive_avg_pool1d(seas_t, self.d2_len).transpose(1, 2)
            )[:, -1, :]
            s4 = self.mix4(
                F.adaptive_avg_pool1d(seas_t, self.d4_len).transpose(1, 2)
            )[:, -1, :]
            t_feat = self.trend_head(trend).reshape(x.size(0), -1)
            feat = self.out_norm(torch.cat([s1, s2, s4, t_feat], dim=-1))
            return self.head(feat, x[:, -1, :], p_scaled)

    builders = {
        "res_bigru": ResidualBiGRUNet,
        "patchtst_res": ResidualPatchTSTNet,
        "itransformer_res": ResidualITransformerNet,
        "dlinear_grn": ResidualDLinearGRNNet,
        "tsmixer_res": ResidualTSMixerNet,
        "moderntcn_res": ResidualModernTCNNet,
        "timemixer_res": ResidualTimeMixerNet,
    }
    if arch not in builders:
        raise ValueError(f"Unknown sequence architecture: {arch}")
    return builders[arch]()
