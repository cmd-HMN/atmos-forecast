from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from model.core.data import KPI_TARGETS


class ChampionSelector:
    def __init__(
        self,
        baseline_metrics: dict[str, dict[str, dict[str, float]]],
    ) -> None:
        self.baseline_val = baseline_metrics.get("val", {})
        self.baseline_test = baseline_metrics.get("test", {})
        self.last_promoted: bool = False

    @staticmethod
    def _skill_vs_persistence(
        split_metrics: dict[str, dict[str, float]],
        baseline_split: dict[str, dict[str, float]],
    ) -> tuple[float, int, int]:
        improvements: list[float] = []
        wins = 0
        total = 0
        for tgt in KPI_TARGETS:
            if tgt not in split_metrics or tgt not in baseline_split:
                continue
            b_rmse = float(baseline_split[tgt]["rmse"])
            m_rmse = float(split_metrics[tgt]["rmse"])
            if b_rmse <= 0.0:
                continue
            total += 1
            if m_rmse < b_rmse:
                wins += 1
            improvements.append(100.0 * (b_rmse - m_rmse) / b_rmse)
        mean_skill = round(float(np.mean(improvements)), 2) if improvements else 0.0
        return mean_skill, wins, total

    @staticmethod
    def should_promote(
        challenger: dict[str, Any],
        existing: dict[str, Any] | None,
    ) -> bool:
        if not bool(challenger.get("sanity_pass", False)):
            return False
        if existing is None:
            return True
        if "val_rmse_gain_pct" in challenger and "val_rmse_gain_pct" in existing:
            return float(challenger["val_rmse_gain_pct"]) > float(
                existing["val_rmse_gain_pct"]
            )
        return float(challenger.get("mean_rmse_gain_pct", 0.0)) > float(
            existing.get("mean_rmse_gain_pct", 0.0)
        )

    def build_leaderboard(
        self,
        candidates: list[dict[str, Any]],
    ) -> tuple[pl.DataFrame, dict[str, Any]]:
        rows: list[dict[str, Any]] = [
            {
                "model": "persistence_24h",
                "family": "reference",
                "dataset": "tab_raw",
                "mean_rmse_gain_pct": 0.0,
                "kpis_beaten": f"0/{len(KPI_TARGETS)}",
                "sanity_pass": True,
                **{
                    f"{t}_rmse": float(self.baseline_test[t]["rmse"])
                    for t in KPI_TARGETS
                    if t in self.baseline_test
                },
            }
        ]
        scored_candidates: list[dict[str, Any]] = []
        for cand in candidates:
            test_m = cand["metrics"].get("test", {})
            val_m = cand["metrics"].get("val", {})
            gain_pct, wins, total = self._skill_vs_persistence(
                test_m, self.baseline_test
            )
            val_gain_pct, val_wins, val_total = self._skill_vs_persistence(
                val_m, self.baseline_val
            )
            sanity = cand.get("sanity", {})
            sanity_pass = all(bool(v) for v in sanity.values()) if sanity else True
            row = {
                "model": cand["registry_key"],
                "family": cand["family"],
                "dataset": cand["dataset_variant"],
                "mean_rmse_gain_pct": gain_pct,
                "kpis_beaten": f"{wins}/{total}",
                "sanity_pass": sanity_pass,
                **{
                    f"{t}_rmse": float(test_m[t]["rmse"])
                    for t in KPI_TARGETS
                    if t in test_m
                },
            }
            rows.append(row)
            scored_candidates.append(
                {
                    **cand,
                    "mean_rmse_gain_pct": gain_pct,
                    "kpis_beaten": wins,
                    "kpis_total": total,
                    "val_rmse_gain_pct": val_gain_pct if val_total > 0 else gain_pct,
                    "val_kpis_beaten": val_wins if val_total > 0 else wins,
                    "val_kpis_total": val_total if val_total > 0 else total,
                    "sanity_pass": sanity_pass,
                }
            )

        eligible = [
            c for c in scored_candidates if c["sanity_pass"]
        ] or scored_candidates
        eligible.sort(
            key=lambda c: (c["val_kpis_beaten"], c["val_rmse_gain_pct"]),
            reverse=True,
        )
        best = eligible[0]

        per_target_best: dict[str, dict[str, Any]] = {}
        for tgt in KPI_TARGETS:
            best_c = min(
                scored_candidates,
                key=lambda c: float(c["metrics"]["test"][tgt]["rmse"]),
            )
            per_target_best[tgt] = {
                "model": best_c["registry_key"],
                "test_rmse": float(best_c["metrics"]["test"][tgt]["rmse"]),
                "persistence_rmse": float(self.baseline_test[tgt]["rmse"]),
            }

        champion = {
            "registry_key": best["registry_key"],
            "family": best["family"],
            "dataset_variant": best["dataset_variant"],
            "artifact_path": best["artifact_path"],
            "mean_rmse_gain_pct": best["mean_rmse_gain_pct"],
            "val_rmse_gain_pct": best["val_rmse_gain_pct"],
            "kpis_beaten": best["kpis_beaten"],
            "kpis_total": best["kpis_total"],
            "val_kpis_beaten": best["val_kpis_beaten"],
            "val_kpis_total": best["val_kpis_total"],
            "sanity": best.get("sanity", {}),
            "sanity_pass": best["sanity_pass"],
            "per_target_best": per_target_best,
        }
        return pl.DataFrame(rows), champion

    def save_reports(
        self,
        out_dir: Path,
        leaderboard_df: pl.DataFrame,
        champion: dict[str, Any],
        promote_only_if_better: bool = True,
    ) -> tuple[Path, Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        lb_path = out_dir / "leaderboard.json"
        ch_path = out_dir / "champion.json"
        lb_path.write_text(
            json.dumps(leaderboard_df.to_dicts(), indent=2),
            encoding="utf-8",
        )
        existing: dict[str, Any] | None = None
        if promote_only_if_better and ch_path.is_file():
            existing = json.loads(ch_path.read_text(encoding="utf-8"))
        promoted = (
            self.should_promote(champion, existing) if promote_only_if_better else True
        )
        self.last_promoted = promoted
        if promoted or not ch_path.is_file():
            ch_path.write_text(json.dumps(champion, indent=2), encoding="utf-8")
        return lb_path, ch_path
