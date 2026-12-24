from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from common.config import PROJECT_ROOT
from model.core.base import BaseModel
from model.core.data import FLOAT_LEVEL_TARGETS, KPI_TARGETS
from model.core.metrics import (
    bounds_from_config,
    clip_predictions,
    rain_classification_metrics,
    regression_metrics,
    root_mean_squared_error,
    tune_rain_threshold,
)
from model.deep.architectures import build_sequence_net, require_torch


def _resolve_scalers(
    cfg: dict[str, Any],
    train_seq: dict[str, Any],
    feature_cols: list[str],
    target_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]:
    proc_rel = str(cfg.get("paths", {}).get("processed_dir", "dataset/processed"))
    proc_dir = Path(proc_rel)
    if not proc_dir.is_absolute():
        proc_dir = PROJECT_ROOT / proc_dir
    scaler_path = proc_dir / "scalers.json"

    missing_bases = [
        c.removeprefix("y_")
        for c in target_cols
        if c.removeprefix("y_") not in feature_cols
    ]
    if missing_bases:
        raise ValueError(
            f"Missing base persistence feature(s) in seq feature_cols: {missing_bases}"
        )
    skip_idx = [feature_cols.index(c.removeprefix("y_")) for c in target_cols]

    if scaler_path.is_file():
        scalers = json.loads(scaler_path.read_text(encoding="utf-8"))
        feat_map = scalers.get("features", {})
        tgt_map = scalers.get("targets", {})
        if all(c.removeprefix("y_") in feat_map for c in target_cols) and all(
            c in tgt_map for c in target_cols
        ):
            f_mean = np.array(
                [feat_map[c.removeprefix("y_")]["mean"] for c in target_cols],
                dtype=np.float32,
            )
            f_std = np.array(
                [feat_map[c.removeprefix("y_")]["std"] for c in target_cols],
                dtype=np.float32,
            )
            t_mean = np.array(
                [tgt_map[c]["mean"] for c in target_cols], dtype=np.float32
            )
            t_std = np.array(
                [tgt_map[c]["std"] for c in target_cols], dtype=np.float32
            )
            return f_mean, f_std, t_mean, t_std, skip_idx

    y_raw = np.asarray(train_seq["y_raw"], dtype=np.float32)
    t_mean = np.mean(y_raw, axis=0).astype(np.float32)
    t_std = np.where(np.std(y_raw, axis=0) > 1e-6, np.std(y_raw, axis=0), 1.0).astype(
        np.float32
    )
    return t_mean.copy(), t_std.copy(), t_mean, t_std, skip_idx


def _compute_p_scaled(
    x_arr: np.ndarray,
    skip_idx: list[int],
    f_mean: np.ndarray,
    f_std: np.ndarray,
    t_mean: np.ndarray,
    t_std: np.ndarray,
) -> np.ndarray:
    x_last = x_arr[:, -1, skip_idx]
    return ((x_last * f_std + f_mean - t_mean) / t_std).astype(np.float32)


def _truth_from_seq(seq: dict[str, Any], target_cols: list[str]) -> dict[str, np.ndarray]:
    y_raw = np.asarray(seq["y_raw"], dtype=np.float64)
    out = {c: y_raw[:, i] for i, c in enumerate(target_cols)}
    out["y_raining"] = np.asarray(seq["y_raining"], dtype=np.float64)
    out["y_rain_wet_mm"] = np.expm1(
        np.nan_to_num(np.asarray(seq["y_rain_wet"], dtype=np.float64), nan=0.0)
    )
    return out


def resolve_device(cfg: dict[str, Any], torch: Any) -> Any:
    """Resolve the torch device from ``models.deep.device`` (default: cpu).

    ``auto`` picks CUDA when available; explicit ``cpu``/``cuda`` pins it.
    CPU is the safe default for HuggingFace ZeroGPU Spaces where CUDA calls
    outside ``@spaces.GPU`` contexts fail.
    """
    deep_cfg = cfg.get("models", {}).get("deep", {})
    choice = str(deep_cfg.get("device", "cpu")).strip().lower()
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice in ("cpu", "cuda"):
        return torch.device(choice)
    raise ValueError(
        f"Unsupported models.deep.device '{choice}'; expected one of auto, cpu, cuda."
    )


def _state_to_numpy(state_dict: dict[str, Any]) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy() for k, v in state_dict.items()}


def _make_cpu_adamw(torch: Any) -> type[Any]:
    """AdamW that never probes the accelerator during step().

    PyTorch's optimizer.step() unconditionally calls
    ``_accelerator_graph_capture_health_check()``, which asks
    ``torch.accelerator.current_stream()`` and initializes CUDA even when
    parameters are on CPU. On HuggingFace ZeroGPU Spaces that init is gated
    outside ``@spaces.GPU`` and raises, so deep training must skip the probe.
    """

    class _CPUAdamW(torch.optim.AdamW):
        def _accelerator_graph_capture_health_check(self) -> None:
            return None

        def _cuda_graph_capture_health_check(self) -> None:
            return None

    return _CPUAdamW


def _numpy_to_state(np_state: dict[str, np.ndarray], device: Any) -> dict[str, Any]:
    torch, _, _ = require_torch()
    return {k: torch.from_numpy(v).to(device) for k, v in np_state.items()}


def _predict_single_net(
    arch: str,
    np_state: dict[str, np.ndarray],
    x_arr: np.ndarray,
    p_scaled: np.ndarray,
    t_mean: np.ndarray,
    t_std: np.ndarray,
    target_cols: list[str],
    batch_size: int = 256,
    cfg: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    torch, _, _ = require_torch()
    device = resolve_device(cfg or {}, torch)
    net = build_sequence_net(
        arch=arch,
        n_feat=int(x_arr.shape[2]),
        seq_len=int(x_arr.shape[1]),
        n_cont=len(target_cols),
    ).to(device)
    net.load_state_dict(_numpy_to_state(np_state, device))
    net.eval()

    t_mean_t = torch.tensor(t_mean, dtype=torch.float32, device=device)
    t_std_t = torch.tensor(t_std, dtype=torch.float32, device=device)
    c_list: list[np.ndarray] = []
    r_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(x_arr), batch_size):
            xb = torch.from_numpy(x_arr[start : start + batch_size]).to(device)
            pb = torch.from_numpy(p_scaled[start : start + batch_size]).to(device)
            yc, yr_logit, yw = net(xb, pb)
            c_list.append((yc * t_std_t + t_mean_t).cpu().numpy())
            r_list.append(torch.sigmoid(yr_logit).cpu().numpy())
            w_list.append(np.expm1(np.clip(yw.cpu().numpy(), 0.0, 6.0)))

    yc_all = np.concatenate(c_list, axis=0)
    preds: dict[str, np.ndarray] = {
        c: yc_all[:, i].astype(np.float64) for i, c in enumerate(target_cols)
    }
    preds["y_raining"] = np.concatenate(r_list, axis=0).astype(np.float64)
    preds["y_rain_wet_mm"] = np.concatenate(w_list, axis=0).astype(np.float64)
    return preds


def _seq_persistence_rmse(
    seq: dict[str, Any],
    skip_idx: list[int],
    f_mean: np.ndarray,
    f_std: np.ndarray,
    target_cols: list[str],
    feature_cols: list[str],
    cfg: dict[str, Any],
) -> dict[str, float]:
    x_arr = np.asarray(seq["X"], dtype=np.float32)
    truth = _truth_from_seq(seq, target_cols)
    p_raw = x_arr[:, -1, skip_idx] * f_std + f_mean
    wet = truth["y_raining"] > 0.5
    base: dict[str, float] = {}
    for i, c in enumerate(target_cols):
        base[c] = max(float(root_mean_squared_error(truth[c], p_raw[:, i])), 1e-4)

    proc_rel = str(cfg.get("paths", {}).get("processed_dir", "dataset/processed"))
    proc_dir = Path(proc_rel)
    if not proc_dir.is_absolute():
        proc_dir = PROJECT_ROOT / proc_dir
    scaler_path = proc_dir / "scalers.json"
    feat_map: dict[str, dict[str, float]] = {}
    if scaler_path.is_file():
        feat_map = json.loads(scaler_path.read_text(encoding="utf-8")).get("features", {})

    if "raining" in feature_cols and "raining" in feat_map:
        r_idx = feature_cols.index("raining")
        p_rain = np.clip(
            x_arr[:, -1, r_idx] * float(feat_map["raining"]["std"])
            + float(feat_map["raining"]["mean"]),
            0.0,
            1.0,
        )
        base["y_raining"] = max(
            float(root_mean_squared_error(truth["y_raining"], p_rain)), 1e-4
        )
    else:
        base["y_raining"] = max(float(np.std(truth["y_raining"])), 1e-4)

    if "rain_mm" in feature_cols and "rain_mm" in feat_map and np.any(wet):
        w_idx = feature_cols.index("rain_mm")
        p_mm = np.clip(
            x_arr[:, -1, w_idx] * float(feat_map["rain_mm"]["std"])
            + float(feat_map["rain_mm"]["mean"]),
            0.0,
            None,
        )
        base["y_rain_wet_mm"] = max(
            float(root_mean_squared_error(truth["y_rain_wet_mm"][wet], p_mm[wet])),
            1e-4,
        )
    else:
        base["y_rain_wet_mm"] = (
            max(float(np.std(truth["y_rain_wet_mm"][wet])), 1e-4)
            if np.any(wet)
            else 1.0
        )
    return base


def train_single_arch(
    arch: str,
    train_seq: dict[str, Any],
    val_seq: dict[str, Any],
    skip_idx: list[int],
    f_mean: np.ndarray,
    f_std: np.ndarray,
    t_mean: np.ndarray,
    t_std: np.ndarray,
    target_cols: list[str],
    cfg: dict[str, Any],
    epochs: int = 25,
    lr: float = 1e-3,
    weight_decay: float = 3e-2,
    patience: int = 6,
    batch_size: int = 128,
    seed: int = 42,
    use_ema: bool = True,
    ema_decay: float = 0.985,
    noise_std: float = 0.03,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], float]:
    torch, _, F = require_torch()
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = resolve_device(cfg, torch)

    x_tr = np.asarray(train_seq["X"], dtype=np.float32)
    x_va = np.asarray(val_seq["X"], dtype=np.float32)
    p_tr = _compute_p_scaled(x_tr, skip_idx, f_mean, f_std, t_mean, t_std)
    p_va = _compute_p_scaled(x_va, skip_idx, f_mean, f_std, t_mean, t_std)

    y_tr_s = np.asarray(train_seq["y_scaled"], dtype=np.float32)
    y_tr_r = np.asarray(train_seq["y_raining"], dtype=np.float32)
    y_tr_w = np.nan_to_num(
        np.asarray(train_seq["y_rain_wet"], dtype=np.float32), nan=0.0
    )

    fcols = (
        [str(c) for c in train_seq["feature_cols"]]
        if "feature_cols" in train_seq
        else []
    )
    tr_base_rmse = _seq_persistence_rmse(
        train_seq, skip_idx, f_mean, f_std, target_cols, fcols, cfg
    )
    va_base_rmse = _seq_persistence_rmse(
        val_seq, skip_idx, f_mean, f_std, target_cols, fcols, cfg
    )
    va_truth = _truth_from_seq(val_seq, target_cols)
    va_wet = va_truth["y_raining"] > 0.5

    b_tr_scaled = np.array(
        [tr_base_rmse[c] / max(float(t_std[i]), 1e-6) for i, c in enumerate(target_cols)],
        dtype=np.float32,
    )
    cont_weights = torch.tensor(
        1.0 / (b_tr_scaled**2), dtype=torch.float32, device=device
    )
    cont_weights = cont_weights / cont_weights.mean()

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_tr),
            torch.from_numpy(p_tr),
            torch.from_numpy(y_tr_s),
            torch.from_numpy(y_tr_r),
            torch.from_numpy(y_tr_w),
        ),
        batch_size=min(batch_size, max(16, len(x_tr))),
        shuffle=True,
    )

    net = build_sequence_net(
        arch=arch,
        n_feat=int(x_tr.shape[2]),
        seq_len=int(x_tr.shape[1]),
        n_cont=len(target_cols),
    ).to(device)
    ema_net = copy.deepcopy(net) if use_ema else None
    opt = _make_cpu_adamw(torch)(
        net.parameters(), lr=lr, weight_decay=weight_decay
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs), eta_min=1e-5
    )

    bounds = bounds_from_config(cfg)
    best_gain = float("-inf")
    best_state = _state_to_numpy(net.state_dict())
    wait = 0

    for _ in range(epochs):
        net.train()
        for xb, pb, ys, yr, yw in loader:
            xb = xb.to(device)
            pb = pb.to(device)
            ys = ys.to(device)
            yr = yr.to(device)
            yw = yw.to(device)
            if noise_std > 0.0:
                xb = xb + torch.randn_like(xb) * noise_std
            opt.zero_grad(set_to_none=True)
            yc, yr_logit, yw_hat = net(xb, pb)
            loss_cont = (((yc - ys) ** 2) * cont_weights).mean()
            p_rain = torch.sigmoid(yr_logit)
            loss_rain = 0.5 * F.binary_cross_entropy_with_logits(
                yr_logit, yr
            ) + 2.0 * F.mse_loss(p_rain, yr)
            wet_m = yr > 0.5
            if wet_m.any():
                loss_wet = F.smooth_l1_loss(yw_hat[wet_m], yw[wet_m])
            else:
                loss_wet = torch.tensor(0.0, device=device)
            loss = loss_cont + 0.6 * loss_rain + 0.35 * loss_wet
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if ema_net is not None:
                with torch.no_grad():
                    for p_ema, p in zip(
                        ema_net.parameters(), net.parameters(), strict=True
                    ):
                        p_ema.data.mul_(ema_decay).add_(p.data, alpha=1.0 - ema_decay)
                    for b_ema, b in zip(
                        ema_net.buffers(), net.buffers(), strict=True
                    ):
                        b_ema.data.copy_(b.data)
        sched.step()

        eval_net = ema_net if ema_net is not None else net
        cur_state = _state_to_numpy(eval_net.state_dict())
        va_preds = _predict_single_net(
            arch, cur_state, x_va, p_va, t_mean, t_std, target_cols, cfg=cfg
        )
        gains: list[float] = []
        for k in KPI_TARGETS:
            pred_k = clip_predictions(k, va_preds[k], bounds)
            if k == "y_rain_wet_mm":
                if not np.any(va_wet):
                    continue
                m = float(root_mean_squared_error(va_truth[k][va_wet], pred_k[va_wet]))
            else:
                m = float(root_mean_squared_error(va_truth[k], pred_k))
            b = va_base_rmse[k]
            gains.append(100.0 * (b - m) / b)
        mean_gain = float(np.mean(gains)) if gains else 0.0
        if mean_gain > best_gain:
            best_gain = mean_gain
            best_state = cur_state
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    best_va_preds = _predict_single_net(
        arch, best_state, x_va, p_va, t_mean, t_std, target_cols, cfg=cfg
    )
    return best_state, best_va_preds, best_gain


class BaseSeqModel(BaseModel):
    family: str = "deep"
    dataset_variant: str = "seq"
    arch: str = "res_bigru"
    epochs: int = 25
    lr: float = 1e-3
    weight_decay: float = 3e-2
    patience: int = 6
    batch_size: int = 128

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

        best_state, va_preds, best_gain = train_single_arch(
            arch=self.arch,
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
            lr=self.lr,
            weight_decay=self.weight_decay,
            patience=patience,
            batch_size=batch_size,
        )
        va_rain_true = np.asarray(val_df["y_raining"], dtype=np.int64)
        self.rain_threshold = tune_rain_threshold(va_rain_true, va_preds["y_raining"])
        self.rain_clf_metrics["val"] = rain_classification_metrics(
            va_rain_true, va_preds["y_raining"], self.rain_threshold
        )
        self.models = {
            "arch": self.arch,
            "state_dict": best_state,
            "target_cols": target_cols,
            "skip_idx": skip_idx,
            "f_mean": f_mean,
            "f_std": f_std,
            "t_mean": t_mean,
            "t_std": t_std,
        }
        return {"val_gain_pct": round(best_gain, 4)}

    def predict(
        self,
        df: Any,
        feature_cols: list[str],
        cfg: dict[str, Any],
        raw_df: Any = None,
    ) -> dict[str, np.ndarray]:
        x_arr = np.asarray(df["X"], dtype=np.float32)
        p_scaled = _compute_p_scaled(
            x_arr,
            list(self.models["skip_idx"]),
            np.asarray(self.models["f_mean"], dtype=np.float32),
            np.asarray(self.models["f_std"], dtype=np.float32),
            np.asarray(self.models["t_mean"], dtype=np.float32),
            np.asarray(self.models["t_std"], dtype=np.float32),
        )
        preds = _predict_single_net(
            arch=str(self.models["arch"]),
            np_state=self.models["state_dict"],
            x_arr=x_arr,
            p_scaled=p_scaled,
            t_mean=np.asarray(self.models["t_mean"], dtype=np.float32),
            t_std=np.asarray(self.models["t_std"], dtype=np.float32),
            target_cols=list(self.models["target_cols"]),
            cfg=cfg,
        )
        if self.clip_bounds:
            bounds = bounds_from_config(cfg)
            preds = {k: clip_predictions(k, v, bounds) for k, v in preds.items()}
        return preds

    def evaluate(
        self,
        splits: dict[str, Any],
        feature_cols: list[str],
        cfg: dict[str, Any],
        raw_splits: dict[str, Any] | None = None,
    ) -> dict[str, dict[str, dict[str, float]]]:
        target_cols = list(self.models.get("target_cols", FLOAT_LEVEL_TARGETS))
        out: dict[str, dict[str, dict[str, float]]] = {}
        for split_name, seq_obj in splits.items():
            preds = self.predict(seq_obj, feature_cols, cfg)
            truth = _truth_from_seq(seq_obj, target_cols)
            wet_mask = truth["y_raining"] > 0.5
            split_scores: dict[str, dict[str, float]] = {}
            for tgt in KPI_TARGETS:
                if tgt not in preds:
                    continue
                if tgt == "y_rain_wet_mm":
                    if not np.any(wet_mask):
                        continue
                    y_true = truth[tgt][wet_mask]
                    y_hat = preds[tgt][wet_mask]
                else:
                    y_true = truth[tgt]
                    y_hat = preds[tgt]
                split_scores[tgt] = regression_metrics(y_true, y_hat)
            out[split_name] = split_scores
            if split_name in ("val", "test") and "y_raining" in preds:
                thr = self.rain_threshold if self.rain_threshold is not None else 0.5
                self.rain_clf_metrics[split_name] = rain_classification_metrics(
                    truth["y_raining"].astype(np.int64), preds["y_raining"], thr
                )
        self.metrics = out
        return out

    def run_sanity_tests(
        self,
        test_df: Any,
        feature_cols: list[str],
        cfg: dict[str, Any],
        saved_path: Path | None = None,
        raw_test_df: Any = None,
    ) -> dict[str, bool]:
        preds = self.predict(test_df, feature_cols, cfg)
        finite_ok = all(bool(np.all(np.isfinite(arr))) for arr in preds.values())
        bounds = bounds_from_config(cfg)
        bounds_ok = True
        if self.clip_bounds:
            for tgt, (lo, hi) in bounds.items():
                if tgt in preds:
                    arr = preds[tgt]
                    if float(np.min(arr)) < lo - 1e-6 or float(np.max(arr)) > hi + 1e-6:
                        bounds_ok = False
        reload_ok = True
        if saved_path is not None and saved_path.is_file():
            reloaded_bundle = self.load_bundle(saved_path)
            clone = self.__class__()
            clone.models = reloaded_bundle["models"]
            clone.feature_cols = list(reloaded_bundle["feature_cols"])
            clone.rain_threshold = reloaded_bundle.get("rain_threshold")
            clone.clip_bounds = bool(reloaded_bundle.get("clip_bounds", True))
            sample = {"X": np.asarray(test_df["X"][:16], dtype=np.float32)}
            p1 = self.predict(sample, feature_cols, cfg)
            p2 = clone.predict(sample, feature_cols, cfg)
            reload_ok = all(
                bool(np.allclose(p1[k], p2[k], atol=1e-5)) for k in p1
            )
        return {
            "finite_predictions": finite_ok,
            "physical_bounds": bounds_ok,
            "pickle_reload_parity": reload_ok,
        }
