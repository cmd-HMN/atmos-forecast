from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize

from model.core.data import FLOAT_LEVEL_TARGETS, KPI_TARGETS
from model.core.metrics import (
    bounds_from_config,
    clip_predictions,
    rain_classification_metrics,
    tune_rain_threshold,
)
from model.deep.base_seq import (
    BaseSeqModel,
    _compute_p_scaled,
    _predict_single_net,
    _resolve_scalers,
    _truth_from_seq,
    train_single_arch,
)
from model.registry.registry import ModelRegistry

logger = logging.getLogger("model")


@ModelRegistry.register
class ResidualBiGRUSeqModel(BaseSeqModel):
    family = "deep"
    name = "res_bigru"
    version = "v1"
    dataset_variant = "seq"
    arch = "res_bigru"
    lr = 1e-3
    weight_decay = 3e-2
    description = (
        "2-layer Bidirectional GRU + temporal attention + highway linear skip + "
        "exact 24h persistence skip on 72h seq_*.npz windows."
    )


@ModelRegistry.register
class ResidualPatchTSTSeqModel(BaseSeqModel):
    family = "deep"
    name = "patchtst_res"
    version = "v2"
    dataset_variant = "seq"
    arch = "patchtst_res"
    lr = 8e-4
    weight_decay = 3e-2
    description = (
        "Cross-channel PatchTST (6h overlapping patches, 2-layer Pre-LN Transformer) "
        "+ highway linear skip + exact 24h persistence skip on 72h seq_*.npz."
    )


@ModelRegistry.register
class ResidualITransformerSeqModel(BaseSeqModel):
    family = "deep"
    name = "itransformer_res"
    version = "v3"
    dataset_variant = "seq"
    arch = "itransformer_res"
    lr = 8e-4
    weight_decay = 3e-2
    description = (
        "Inverted Transformer (cross-variable self-attention across 154 weather/AQI "
        "tokens) + highway linear skip + exact 24h persistence skip on 72h seq_*.npz."
    )


@ModelRegistry.register
class ResidualDLinearGRNSeqModel(BaseSeqModel):
    family = "deep"
    name = "dlinear_grn"
    version = "v4"
    dataset_variant = "seq"
    arch = "dlinear_grn"
    lr = 1e-3
    weight_decay = 5e-2
    description = (
        "DLinear moving-average trend/seasonal decomposition + Gated Residual Network "
        "+ highway linear skip + exact 24h persistence skip on 72h seq_*.npz."
    )


@ModelRegistry.register
class DeepEnsembleSeqModel(BaseSeqModel):
    family = "deep"
    name = "deep_ensemble"
    version = "v5"
    dataset_variant = "seq"
    description = (
        "Validation-fitted convex ensemble of ResidualBiGRU, ResidualPatchTST, "
        "ResidualITransformer, and ResidualDLinearGRN on 72h seq_*.npz windows."
    )

    MEMBER_SPECS: tuple[tuple[str, float, float], ...] = (
        ("res_bigru", 1e-3, 3e-2),
        ("patchtst_res", 8e-4, 3e-2),
        ("itransformer_res", 8e-4, 3e-2),
        ("dlinear_grn", 1e-3, 5e-2),
    )

    def fit(
        self,
        train_df: Any,
        val_df: Any,
        feature_cols: list[str],
        cfg: dict[str, Any],
    ) -> dict[str, Any]:
        seq_fcols = (
            [str(c) for c in train_df["feature_cols"]]
            if "feature_cols" in train_df
            else list(feature_cols)
        )
        target_cols = (
            [str(c) for c in train_df["target_cols"]]
            if "target_cols" in train_df
            else list(FLOAT_LEVEL_TARGETS)
        )
        self.feature_cols = seq_fcols
        f_mean, f_std, t_mean, t_std, skip_idx = _resolve_scalers(
            cfg, train_df, seq_fcols, target_cols
        )
        deep_cfg = cfg.get("models", {}).get("deep", {})
        epochs = int(deep_cfg.get("epochs", self.epochs))
        patience = int(deep_cfg.get("patience", self.patience))
        batch_size = int(deep_cfg.get("batch_size", self.batch_size))

        members: list[dict[str, Any]] = []
        va_preds_list: list[dict[str, np.ndarray]] = []
        bounds = bounds_from_config(cfg)
        for idx, (arch, lr, wd) in enumerate(self.MEMBER_SPECS):
            started = time.monotonic()
            state, va_preds, val_gain = train_single_arch(
                arch=arch,
                train_seq=train_df,
                val_seq=val_df,
                skip_idx=skip_idx,
                f_mean=f_mean,
                f_std=f_std,
                t_mean=t_mean,
                t_std=t_std,
                target_cols=target_cols,
                cfg=cfg,
                epochs=epochs,
                lr=lr,
                weight_decay=wd,
                patience=patience,
                batch_size=batch_size,
                seed=42 + idx,
            )
            member_seconds = time.monotonic() - started
            logger.info(
                f"{self.registry_key()} member {arch} trained in "
                f"{member_seconds:.1f}s"
            )
            members.append(
                {"arch": arch, "state_dict": state, "val_gain_pct": round(val_gain, 4)}
            )
            clipped_va = (
                {k: clip_predictions(k, v, bounds) for k, v in va_preds.items()}
                if self.clip_bounds
                else va_preds
            )
            va_preds_list.append(clipped_va)

        va_truth = _truth_from_seq(val_df, target_cols)
        wet_mask = va_truth["y_raining"] > 0.5
        n_m = len(members)
        weights: dict[str, list[float]] = {}
        ens_va: dict[str, np.ndarray] = {}

        for k in KPI_TARGETS:
            mat = np.column_stack([vp[k] for vp in va_preds_list])
            y_true = va_truth[k]
            if k == "y_rain_wet_mm" and np.any(wet_mask):
                fit_m, fit_y = mat[wet_mask], y_true[wet_mask]
            else:
                fit_m, fit_y = mat, y_true

            def _obj(w: np.ndarray, fm: np.ndarray = fit_m, fy: np.ndarray = fit_y) -> float:
                return float(np.mean((fm @ w - fy) ** 2))

            res = minimize(
                _obj,
                np.ones(n_m) / n_m,
                bounds=[(0.0, 1.0)] * n_m,
                constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
            )
            w_opt = np.asarray(res.x, dtype=np.float64)
            w_opt = np.clip(w_opt, 0.0, 1.0)
            w_opt = w_opt / max(float(np.sum(w_opt)), 1e-12)
            weights[k] = [float(x) for x in w_opt]
            ens_va[k] = mat @ w_opt

        va_rain_true = va_truth["y_raining"].astype(np.int64)
        self.rain_threshold = tune_rain_threshold(va_rain_true, ens_va["y_raining"])
        self.rain_clf_metrics["val"] = rain_classification_metrics(
            va_rain_true, ens_va["y_raining"], self.rain_threshold
        )
        self.models = {
            "members": members,
            "weights": weights,
            "target_cols": target_cols,
            "skip_idx": skip_idx,
            "f_mean": f_mean,
            "f_std": f_std,
            "t_mean": t_mean,
            "t_std": t_std,
        }
        return {"n_members": n_m, "weights": weights}

    def predict(
        self,
        df: Any,
        feature_cols: list[str],
        cfg: dict[str, Any],
        raw_df: Any = None,
    ) -> dict[str, np.ndarray]:
        x_arr = np.asarray(df["X"], dtype=np.float32)
        t_mean = np.asarray(self.models["t_mean"], dtype=np.float32)
        t_std = np.asarray(self.models["t_std"], dtype=np.float32)
        p_scaled = _compute_p_scaled(
            x_arr,
            list(self.models["skip_idx"]),
            np.asarray(self.models["f_mean"], dtype=np.float32),
            np.asarray(self.models["f_std"], dtype=np.float32),
            t_mean,
            t_std,
        )
        target_cols = list(self.models["target_cols"])
        member_preds = [
            _predict_single_net(
                arch=str(m["arch"]),
                np_state=m["state_dict"],
                x_arr=x_arr,
                p_scaled=p_scaled,
                t_mean=t_mean,
                t_std=t_std,
                target_cols=target_cols,
                cfg=cfg,
            )
            for m in self.models["members"]
        ]
        weights = self.models["weights"]
        preds: dict[str, np.ndarray] = {}
        for k in KPI_TARGETS:
            w = np.asarray(weights[k], dtype=np.float64)
            mat = np.column_stack([mp[k] for mp in member_preds])
            preds[k] = mat @ w
        if self.clip_bounds:
            bounds = bounds_from_config(cfg)
            preds = {k: clip_predictions(k, v, bounds) for k, v in preds.items()}
        return preds


@ModelRegistry.register
class ResidualTSMixerSeqModel(BaseSeqModel):
    family = "deep"
    name = "tsmixer_res"
    version = "v6"
    dataset_variant = "seq"
    arch = "tsmixer_res"
    lr = 8e-4
    weight_decay = 4e-2
    description = (
        "TSMixer (3 alternating Time-Mix + Feature-Mix residual MLP blocks) "
        "+ Polyak EMA + highway linear skip + exact 24h persistence skip."
    )


@ModelRegistry.register
class ResidualTimeMixerSeqModel(BaseSeqModel):
    family = "deep"
    name = "timemixer_res"
    version = "v7"
    dataset_variant = "seq"
    arch = "timemixer_res"
    lr = 8e-4
    weight_decay = 4e-2
    description = (
        "TimeMixer (multi-scale 72h/36h/18h seasonal-trend mixing) "
        "+ Polyak EMA + highway linear skip + exact 24h persistence skip."
    )


@ModelRegistry.register
class DeepEnsembleV2SeqModel(DeepEnsembleSeqModel):
    family = "deep"
    name = "deep_ensemble"
    version = "v6"
    dataset_variant = "seq"
    description = (
        "Validation-fitted 7-architecture diverse ensemble (BiGRU, PatchTST, "
        "iTransformer, DLinear-GRN, TSMixer, ModernTCN, TimeMixer) with Polyak EMA, "
        "input noise regularization, and clipped validation weight optimization."
    )
    MEMBER_SPECS: tuple[tuple[str, float, float], ...] = (
        ("res_bigru", 1e-3, 3e-2),
        ("patchtst_res", 8e-4, 3e-2),
        ("itransformer_res", 8e-4, 3e-2),
        ("dlinear_grn", 1e-3, 5e-2),
        ("tsmixer_res", 8e-4, 4e-2),
        ("moderntcn_res", 1e-3, 3e-2),
        ("timemixer_res", 8e-4, 4e-2),
    )
