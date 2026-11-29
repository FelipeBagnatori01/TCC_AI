"""ADR 0025 (exploratory): sensitivity of the local z-score reference window (30/60/120 min).

Reads only finished runs: the E4 baselines runs with each window, the compare-e5 tables of the
main LSTM run against each of them, and the E6 XAI ranks. The XAI-vs-local-z localization pairing
is the one E6 computes for 60 min (same keys, bootstrap and seed); at 60 min it must reproduce the
E6 table exactly, otherwise the run raises.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from tcc_rca.config import Config
from tcc_rca.evaluation.compare import as_row, paired_rank_difference

# reference window (minutes) -> E4 run name; 60 is the official protocol
RUNS: dict[int, str] = {30: "baselines_local30", 60: "baselines", 120: "baselines_local120"}
XAI = (("lstm_forecast", "shap"), ("lstm_forecast", "lime"))
JOIN_KEYS = ["fold", "onset_epoch", "component"]


def _table(tables_dir: Path, name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((tables_dir / name).read_text(encoding="utf-8"))
    return data


def paired_xai_vs_e4(
    xai_ranks: pl.DataFrame, e4_ranks: pl.DataFrame, metric: str, n_resamples: int, seed: int
) -> dict[str, Any]:
    """XAI minus E4 rank metric over the same failures (keys: fold, onset_epoch, component)."""
    joined = xai_ranks.join(
        e4_ranks.select(*JOIN_KEYS, pl.col("rank").alias("rb")), on=JOIN_KEYS, how="inner"
    )
    if joined.height != xai_ranks.height:
        raise ValueError("XAI and E4 ranks do not cover the same failures")
    e = paired_rank_difference(
        joined["rank"].to_numpy().astype(np.int64),
        joined["rb"].to_numpy().astype(np.int64),
        metric,
        n_resamples,
        seed,
    )
    return as_row("xai - zscore_local", e)


def run_local_sensitivity(config: Config, tables_dir: Path) -> dict[str, Any]:
    system = config.target_system
    b, seed = config.baselines, config.experiment.seed
    xai_table = _table(tables_dir, f"xai_{system}_xai.json")
    ranks = pl.read_csv(
        Path("experiments") / xai_table["run_dir"] / "artifacts" / "xai_ranks.csv"
    ).filter(pl.col("agg") == "sum")

    rows: list[dict[str, Any]] = []
    for minutes, name in RUNS.items():
        base = _table(tables_dir, f"baselines_{system}_{name}.json")
        det, loc = base["detection"]["zscore_local"], base["localization_local"]
        cmp_name = "lstm" if name == "baselines" else f"lstm__{name}"
        cmp = _table(tables_dir, f"lstm_vs_baselines_{system}_{cmp_name}.json")
        if cmp["baseline_run"] != Path(base["run_dir"]).name:
            raise ValueError(f"{cmp_name}: compare-e5 used another E4 run")
        lstm_det = next(
            r
            for r in cmp["summary"]
            if r["lstm"] == "lstm_forecast" and r["rival"] == "zscore_local"
        )
        e4 = pl.read_csv(
            Path("experiments") / base["run_dir"] / "artifacts" / "localization_ranks.csv",
            try_parse_dates=True,
        ).filter(pl.col("method") == "zscore_local")
        e4 = e4.with_columns(pl.col("onset_utc").dt.epoch("s").alias("onset_epoch"))
        row: dict[str, Any] = {
            "window_minutes": minutes,
            "baselines_run": name,
            "auc_pr": det["auc_pr"],
            "auc_pr_fold_mean": det["auc_pr_fold_mean"],
            "false_alarms_per_hour": det["false_alarms_per_hour"],
            "hr@1": loc["hr@1"],
            "mrr": loc["mrr"],
            "lstm_forecast_minus_zscore_local_auc_pr": {
                k: lstm_det[k]
                for k in (
                    "diff_mean",
                    "ci_low_mean",
                    "ci_high_mean",
                    "seeds_superior",
                    "seeds_empate",
                    "seeds_inferior",
                )
            },
            "xai_minus_zscore_local": {},
        }
        for model, explainer in XAI:
            mine = ranks.filter((pl.col("model") == model) & (pl.col("explainer") == explainer))
            for metric in ("hr@1", "mrr"):
                r = paired_xai_vs_e4(mine, e4, metric, b.bootstrap, seed)
                row["xai_minus_zscore_local"][f"{model}/{explainer}/{metric}"] = r
                if minutes == 60:
                    ref = next(
                        p
                        for p in xai_table["paired"]
                        if p["xai"] == f"{model}/{explainer}/sum"
                        and p["rival"] == "zscore_local"
                        and p["metric"] == metric
                    )
                    if (r["value"], r["ci_low"], r["ci_high"]) != (
                        ref["value"],
                        ref["ci_low"],
                        ref["ci_high"],
                    ):
                        raise ValueError(f"60 min does not reproduce the E6 table ({metric})")
        rows.append(row)

    out = tables_dir / f"sensibilidade_local_{system}"
    out.with_suffix(".json").write_text(
        json.dumps({"system": system, "rows": rows}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_markdown(out.with_suffix(".md"), system, rows)
    return {"system": system, "table": str(out.with_suffix(".md")), "windows": list(RUNS)}


def _ci(e: dict[str, Any]) -> str:
    return f"{e['value']:.2f} [{e['ci_low']:.2f}; {e['ci_high']:.2f}]"


def write_markdown(path: Path, system: str, rows: list[dict[str, Any]]) -> None:
    lines = [
        f"# Sensibilidade da referência do escore z local — {system} (ADR 0025, exploratório)",
        "",
        "Só o escore z local muda; a LSTM (normalização local de 60 min) e as explicações da E6 "
        "são as mesmas. 60 min é o protocolo oficial. IC de 95% por bootstrap.",
        "",
        "## Escore z local",
        "",
        "| Janela | AUC-PR agrupada | AUC-PR média por dobra | Alarmes falsos/h | HR@1 | MRR |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['window_minutes']} min | {_ci(r['auc_pr'])} | {_ci(r['auc_pr_fold_mean'])} "
            f"| {_ci(r['false_alarms_per_hour'])} | {_ci(r['hr@1'])} | {_ci(r['mrr'])} |"
        )
    lines += [
        "",
        "## Comparações pareadas contra o escore z local de cada janela",
        "",
        "Detecção: LSTM previsora menos escore z local (AUC-PR), média das 5 seeds e contagem "
        "superior/empate/inferior. Localização: XAI da previsora (seed explicada) menos escore z "
        "local, nas mesmas falhas (janelas-oráculo).",
        "",
        "| Janela | Detecção (AUC-PR) | SHAP HR@1 | SHAP MRR | LIME HR@1 | LIME MRR |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        d = r["lstm_forecast_minus_zscore_local_auc_pr"]
        x = r["xai_minus_zscore_local"]
        cells = [
            f"{x[f'lstm_forecast/{e}/{m}']['value']:+.2f} "
            f"[{x[f'lstm_forecast/{e}/{m}']['ci_low']:.2f}; "
            f"{x[f'lstm_forecast/{e}/{m}']['ci_high']:.2f}] "
            f"{x[f'lstm_forecast/{e}/{m}']['verdict']}"
            for e in ("shap", "lime")
            for m in ("hr@1", "mrr")
        ]
        lines.append(
            f"| {r['window_minutes']} min | {d['diff_mean']:+.2f} [{d['ci_low_mean']:.2f}; "
            f"{d['ci_high_mean']:.2f}] ({d['seeds_superior']}/{d['seeds_empate']}/"
            f"{d['seeds_inferior']}) | " + " | ".join(cells) + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
