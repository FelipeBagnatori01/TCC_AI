"""Training diagnostics of an E5 run, for the monograph (requested by the examining board).

Two things the E5 run did not record:

* **Accuracy per epoch** on the training and validation windows. The first seed of every fold is
  retrained with the E5 selection and seed (training is deterministic); after each epoch the
  current model is scored on every LABELLED training and validation window and the protocol
  threshold rule (``choose_threshold`` on validation, as in E5) turns scores into alarms. The
  retrained loss curves must equal the ones E5 saved in ``runs.json`` (the run raises otherwise),
  so the curves describe the very models E5 evaluated. Accuracy is dominated by normal windows:
  the accuracy of "always normal" (1 - positive rate) is stored next to it.
* **Confusion matrix** on the test windows, read from the E5 ``test_window_scores.parquet``
  (alarm vs. label, labelled windows of every fold pooled, per seed). Its precision and recall
  must equal the E5 table's (the run raises otherwise).

Reads ground truth (labels): evaluation code, never agent code. Nothing here selects a model.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
from torch import nn

from tcc_rca.config import Config
from tcc_rca.dataset.split import Fold
from tcc_rca.evaluation.lstm import MODELS, Experiment, _masks
from tcc_rca.models.baselines.detection import choose_threshold
from tcc_rca.models.lstm.model import ForecastLSTM
from tcc_rca.models.lstm.train import (
    ForecastScorer,
    classifier_scores,
    train_classifier,
    train_forecaster,
)
from tcc_rca.tracking import Run

FloatArray = npt.NDArray[np.float64]
LOSS_ATOL = 1e-6


def confusion(labels: npt.NDArray[np.int64], alarms: npt.NDArray[np.bool_]) -> dict[str, Any]:
    """Counts and rates of a binary alarm against 0/1 labels (positive = failure window)."""
    y, a = labels.astype(bool), alarms.astype(bool)
    tp, fp = int((y & a).sum()), int((~y & a).sum())
    fn, tn = int((y & ~a).sum()), int((~y & ~a).sum())
    n = tp + fp + fn + tn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n": n,
        "accuracy": (tp + tn) / n if n else float("nan"),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "accuracy_always_normal": (fp + tn) / n if n else float("nan"),
    }


def pooled_test_confusion(
    scores: pl.DataFrame, e5_table: dict[str, Any], seeds: list[int]
) -> dict[str, Any]:
    """Pooled test confusion matrix per model and seed; checked against the E5 table."""
    out: dict[str, Any] = {}
    for name in MODELS:
        per_seed = []
        for i, offset in enumerate(seeds):
            lab = scores.filter(
                (pl.col("method") == name)
                & (pl.col("seed") == offset)
                & pl.col("label").is_not_null()
            )
            c = confusion(lab["label"].to_numpy().astype(np.int64), lab["alarm"].to_numpy())
            ref = e5_table["detection"][name]["seeds"][i]
            for key in ("precision", "recall"):
                if abs(c[key] - ref[key]["value"]) > 1e-4:
                    raise ValueError(f"{name} seed {offset}: {key} differs from the E5 table")
            per_seed.append({"seed": offset, **c})
        out[name] = per_seed
    return out


def _epoch_metrics(
    y_train: npt.NDArray[np.int64],
    s_train: FloatArray,
    y_val: npt.NDArray[np.int64],
    s_val: FloatArray,
    fallback_quantile: float,
) -> dict[str, Any]:
    thr, rule = choose_threshold(y_val, s_val, fallback_quantile)
    tr, va = confusion(y_train, s_train >= thr), confusion(y_val, s_val >= thr)
    return {
        "threshold": float(thr),
        "rule": rule,
        "train_accuracy": tr["accuracy"],
        "val_accuracy": va["accuracy"],
        "train_always_normal": tr["accuracy_always_normal"],
        "val_always_normal": va["accuracy_always_normal"],
        "train_recall": tr["recall"],
        "val_recall": va["recall"],
    }


def _fold_curves(
    exp: Experiment, fold: Fold, selection: dict[str, Any], seed_offset: int
) -> list[dict[str, Any]]:
    lc = exp.config.lstm
    q = exp.config.baselines.val_fallback_quantile
    fc, cc = selection["forecaster"], selection["classifier"]
    seed = exp.config.experiment.seed + seed_offset
    fd = exp.fold_data(fold)
    m = _masks(fd)
    inputs = exp.inputs(fd, fc["normalization"])
    tr = exp.tensors(fd, inputs, m["train_normal"])
    vn = exp.tensors(fd, inputs, m["val_normal"])
    trl = exp.tensors(fd, inputs, m["train_labelled"])
    vl = exp.tensors(fd, inputs, m["val_labelled"])
    ytr, yv = fd.y[m["train_labelled"]], fd.y[m["val_labelled"]]
    epochs_f: list[dict[str, Any]] = []
    epochs_c: list[dict[str, Any]] = []

    def on_forecaster(epoch: int, model: nn.Module) -> None:
        assert isinstance(model, ForecastLSTM)
        scorer = ForecastScorer.fit(model, tr, lc.score_top_k, exp.t.score_minutes)
        metrics = _epoch_metrics(ytr, scorer.score_windows(trl), yv, scorer.score_windows(vl), q)
        epochs_f.append({"epoch": epoch, **metrics})

    def on_classifier(epoch: int, model: nn.Module) -> None:
        metrics = _epoch_metrics(
            ytr, classifier_scores(model, trl), yv, classifier_scores(model, vl), q
        )
        epochs_c.append({"epoch": epoch, **metrics})

    _, hist = train_forecaster(
        tr, vn, exp.settings(fc["hidden"], fc["layers"], seed), on_forecaster
    )
    _, hist_c = train_classifier(
        trl, ytr, vl, yv, exp.settings(cc["hidden"], cc["layers"], seed), on_classifier
    )
    out = []
    for name, h, eps in (("lstm_forecast", hist, epochs_f), ("lstm_classifier", hist_c, epochs_c)):
        for e, t_loss, v_loss in zip(eps, h.train_loss, h.val_loss, strict=True):
            e.update({"train_loss": t_loss, "val_loss": v_loss})
        out.append(
            {
                "fold": fold.index,
                "seed": seed_offset,
                "model": name,
                "best_epoch": h.best_epoch,
                "n_features": len(fd.kept),
                "train_labelled_windows": int(ytr.size),
                "train_normal_windows": int(tr.shape[0]),
                "val_labelled_windows": int(yv.size),
                "train_positive_rate": float(ytr.mean()),
                "val_positive_rate": float(yv.mean()),
                "epochs": eps,
            }
        )
    return out


def training_curves(
    exp: Experiment, selection: dict[str, Any], seed_offset: int, log: Callable[[str], None]
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for fold in exp.folds:
        rows = _fold_curves(exp, fold, selection, seed_offset)
        out.extend(rows)
        log(f"diagnostics: fold {fold.index} done ({[len(r['epochs']) for r in rows]} epochs)")
    return out


def check_against_e5(curves: list[dict[str, Any]], e5_runs: list[dict[str, Any]]) -> float:
    """Max |loss difference| between the retrained and the E5 histories (raises above atol)."""
    ref = {(r["fold"], r["seed"], r["model"]): r for r in e5_runs}
    worst = 0.0
    for c in curves:
        r = ref[(c["fold"], c["seed"], c["model"])]
        if r["best_epoch"] != c["best_epoch"] or len(r["train_loss"]) != len(c["epochs"]):
            raise ValueError(f"fold {c['fold']} {c['model']}: epochs differ from E5")
        for key in ("train_loss", "val_loss"):
            got = np.array([e[key] for e in c["epochs"]], dtype=np.float64)
            diff = float(np.max(np.abs(got - np.array(r[key], dtype=np.float64))))
            worst = max(worst, diff)
            if diff > LOSS_ATOL:
                raise ValueError(f"fold {c['fold']} {c['model']}: {key} differs from E5 ({diff})")
    return worst


def run_lstm_diagnostics(config: Config, tables_dir: Path) -> dict[str, Any]:
    system, source = config.target_system, config.experiment.name
    e5_path = tables_dir / f"lstm_{system}_{source}.json"
    e5 = json.loads(e5_path.read_text(encoding="utf-8"))
    run_dir = config.paths.experiments_dir / str(e5["run_dir"]) / "artifacts"
    e5_runs = json.loads((run_dir / "runs.json").read_text(encoding="utf-8"))["runs"]
    seeds = list(config.lstm.seeds)
    if e5["seeds"] != seeds or e5["score_minutes"] != config.tasks.score_minutes:
        raise ValueError("config differs from the E5 run (seeds or score_minutes)")
    diag = config.model_copy(
        update={
            "experiment": config.experiment.model_copy(update={"name": f"{source}_diagnostico"})
        }
    )
    with Run(diag) as run:
        exp = Experiment(config, tables_dir)
        curves = training_curves(exp, e5["selection"], seeds[0], run.logger.info)
        worst = check_against_e5(curves, e5_runs)
        cm = pooled_test_confusion(
            pl.read_parquet(run_dir / "test_window_scores.parquet"), e5, seeds
        )
        result = {
            "system": system,
            "source_table": e5_path.name,
            "source_run": e5["run_dir"],
            "curves_seed": seeds[0],
            "series_rows": exp.values.height,
            "series_days": exp.values["day"].n_unique(),
            "catalog_features": len(exp.features),
            "max_loss_difference_vs_e5": worst,
            "curves": curves,
            "test_confusion": cm,
        }
        run.log_metrics({k: v for k, v in result.items() if k != "curves"})
        table = {**result, "run_dir": run.dir.name}
        out = tables_dir / f"lstm_diagnostico_{system}_{source}.json"
        out.write_text(json.dumps(table, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return {"table": str(out), "max_loss_difference_vs_e5": worst, "run_dir": str(run.dir)}
