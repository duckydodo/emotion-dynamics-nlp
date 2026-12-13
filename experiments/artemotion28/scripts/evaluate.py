#!/usr/bin/env python3
"""Exact Codabench evaluation metrics for ArtEmotion-28 Subtask 3 and Subtask 2.

Matches:
  - benchmark/scorers/st3/scoring.py
  - benchmark/scorers/st2/scoring.py
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EPSILON = 0.01
ST3_MIN_LANGUAGES = 3
ST3_MIN_LANGUAGE_PAIRS = 20
ST2_MIN_ELIGIBLE_PAIRS = 5
ST2_MIN_TARGET_PAINTINGS = 3


def _clip_prob(p: float) -> float:
    return min(1.0 - EPSILON, max(EPSILON, float(p)))


def _log_loss_bits(predicted: float, n_positive: int, n_annotators: int) -> float:
    """Negative log-likelihood of annotator counts in bits per annotator."""
    q = _clip_prob(predicted)
    n_negative = n_annotators - n_positive
    return -(
        n_positive * math.log(q, 2) + n_negative * math.log(1.0 - q, 2)
    ) / n_annotators


def _pearson(xs: list[float], ys: list[float]) -> float:
    """Pearson correlation; returns 0.0 when predictions or gold do not vary."""
    n = len(xs)
    if n < 2:
        return 0.0
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x == 0.0 or var_y == 0.0:
        return 0.0
    return cov / math.sqrt(var_x * var_y)


def _normalize_gold_df(gold_df: pd.DataFrame) -> pd.DataFrame:
    df = gold_df.copy()
    df["painting"] = df["painting"].astype(str).str.strip()
    if "language" in df.columns:
        df["language"] = df["language"].astype(str).str.strip()
    if "n_positive" not in df.columns and "k_pos" in df.columns:
        df["n_positive"] = df["k_pos"]
    return df


def score_st3(
    pred_df: pd.DataFrame, gold_df: pd.DataFrame, mode: str = "dev"
) -> dict[str, Any]:
    """Score ST3 predictions against gold reference.

    pred_df columns: painting, language, p_positive
    gold_df columns: painting, language, p_positive, n_annotators, n_positive (or k_pos)
    """
    preds = pred_df.copy()
    preds["painting"] = preds["painting"].astype(str).str.strip()
    if "language" not in preds.columns and "target_language" in preds.columns:
        preds["language"] = preds["target_language"]
    preds["language"] = preds["language"].astype(str).str.strip()

    gold = _normalize_gold_df(gold_df)

    merged = gold.merge(
        preds[["painting", "language", "p_positive"]].rename(
            columns={"p_positive": "pred_p_positive"}
        ),
        on=["painting", "language"],
        how="inner",
    )
    if len(merged) != len(gold):
        raise ValueError(
            f"ST3 predictions cover {len(merged)}/{len(gold)} gold (painting, language) pairs"
        )

    # Primary metric: within-painting cultural contrast
    contrasts: list[float] = []
    for _painting, grp in merged.groupby("painting", sort=True):
        if len(grp) < ST3_MIN_LANGUAGES:
            continue
        obs = grp["p_positive"].astype(float).tolist()
        if max(obs) == min(obs):
            continue
        prd = grp["pred_p_positive"].astype(float).tolist()
        contrasts.append(_pearson(prd, obs))

    if not contrasts:
        raise ValueError("No painting has >= 3 languages with differing gold p_positive")
    contrast = sum(contrasts) / len(contrasts)

    # Secondary metric: clipped log loss (bits/annotator), macro-averaged across languages >= 20 pairs
    loss_by_lang: dict[str, list[float]] = {}
    for row in merged.itertuples(index=False):
        ll = _log_loss_bits(
            float(row.pred_p_positive), int(row.n_positive), int(row.n_annotators)
        )
        loss_by_lang.setdefault(row.language, []).append(ll)

    per_lang = {lang: sum(vals) / len(vals) for lang, vals in loss_by_lang.items()}
    ranked_langs = [
        lang for lang, vals in loss_by_lang.items() if len(vals) >= ST3_MIN_LANGUAGE_PAIRS
    ]
    if not ranked_langs:
        raise ValueError(f"No language has >= {ST3_MIN_LANGUAGE_PAIRS} evaluation pairs")
    macro_loss = sum(per_lang[lang] for lang in ranked_langs) / len(ranked_langs)

    return {
        "contrast": round(contrast, 6),
        "log_loss": round(macro_loss, 6),
        "n_paintings": len(contrasts),
        "n_ranked_languages": len(ranked_langs),
        "n_pairs": len(merged),
    }


def score_st2(
    pred_df: pd.DataFrame, gold_df: pd.DataFrame, mode: str = "dev"
) -> dict[str, Any]:
    """Score ST2 predictions against gold reference.

    pred_df columns: painting, source_language, target_language, p_positive
    gold_df columns: either reference.csv format (painting, language, p_positive, n_annotators, n_positive)
                     or triples format (painting, source_language, target_language, target_n_annotators, target_k_pos)
    """
    preds = pred_df.copy()
    preds["painting"] = preds["painting"].astype(str).str.strip()
    preds["source_language"] = preds["source_language"].astype(str).str.strip()
    preds["target_language"] = preds["target_language"].astype(str).str.strip()

    gold = _normalize_gold_df(gold_df)
    if {"language", "n_annotators", "n_positive"}.issubset(gold.columns):
        merged = preds.merge(
            gold[["painting", "language", "n_annotators", "n_positive"]].rename(
                columns={"language": "target_language"}
            ),
            on=["painting", "target_language"],
            how="inner",
        )
    elif {"target_language", "target_n_annotators", "target_k_pos"}.issubset(
        gold.columns
    ):
        merged = preds.merge(
            gold[
                [
                    "painting",
                    "source_language",
                    "target_language",
                    "target_n_annotators",
                    "target_k_pos",
                ]
            ].rename(
                columns={
                    "target_n_annotators": "n_annotators",
                    "target_k_pos": "n_positive",
                }
            ),
            on=["painting", "source_language", "target_language"],
            how="inner",
        )
    else:
        raise ValueError("Unrecognized gold_df schema for score_st2")

    if len(merged) != len(preds):
        raise ValueError(
            f"ST2 merged {len(merged)}/{len(preds)} prediction rows against gold"
        )

    by_pair: dict[tuple[str, str], list[float]] = {}
    paintings_of: dict[str, set[str]] = {}
    for row in merged.itertuples(index=False):
        ll = _log_loss_bits(
            float(row.p_positive), int(row.n_positive), int(row.n_annotators)
        )
        by_pair.setdefault((row.source_language, row.target_language), []).append(ll)
        paintings_of.setdefault(row.target_language, set()).add(row.painting)

    by_target: dict[str, list[float]] = {}
    for (_src, tgt), vals in by_pair.items():
        by_target.setdefault(tgt, []).append(sum(vals) / len(vals))

    all_targets = {tgt: sum(vals) / len(vals) for tgt, vals in by_target.items()}
    ranked_targets = {
        tgt: val
        for tgt, val in all_targets.items()
        if len(by_target[tgt]) >= ST2_MIN_ELIGIBLE_PAIRS
        and len(paintings_of[tgt]) >= ST2_MIN_TARGET_PAINTINGS
    }
    if not ranked_targets:
        raise ValueError("No target language met ST2 eligibility thresholds")

    macro_loss = sum(ranked_targets.values()) / len(ranked_targets)
    return {
        "log_loss": round(macro_loss, 6),
        "n_ranked_targets": len(ranked_targets),
        "n_total_targets": len(all_targets),
        "n_triples": len(merged),
    }


def main() -> None:
    base = Path(__file__).resolve().parent.parent
    raw_dir = base / "data" / "raw"

    # Sanity check 1: ST3 uniform 0.5 baseline on dev
    st3_test = pd.read_csv(raw_dir / "phase_inputs" / "dev" / "st3_test.csv")
    st3_ref = pd.read_csv(raw_dir / "benchmark" / "dev_reference" / "st3" / "reference.csv")
    st3_dummy = st3_test[["painting", "language"]].copy()
    st3_dummy["p_positive"] = 0.5
    st3_scores = score_st3(st3_dummy, st3_ref)
    print("ST3 Uniform 0.5 Sanity Check:", st3_scores)

    # Sanity check 2: ST2 uniform 0.5 baseline on dev
    st2_test = pd.read_csv(raw_dir / "phase_inputs" / "dev" / "st2_test.csv")
    st2_ref = pd.read_csv(raw_dir / "benchmark" / "dev_reference" / "st2" / "reference.csv")
    st2_dummy = st2_test[["painting", "source_language", "target_language"]].copy()
    st2_dummy["p_positive"] = 0.5
    st2_scores = score_st2(st2_dummy, st2_ref)
    print("ST2 Uniform 0.5 Sanity Check:", st2_scores)

    assert np.isclose(st3_scores["contrast"], 0.0, atol=1e-6), "Expected 0.0 ST3 contrast"
    assert np.isclose(st2_scores["log_loss"], 1.0, atol=1e-6), "Expected 1.0 ST2 log loss"
    print("All sanity checks passed!")


if __name__ == "__main__":
    main()
