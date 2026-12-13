#!/usr/bin/env python3
"""Train ST2 (Cross-Cultural Sentiment Divergence) Bayesian/logistic calibrator on CPU.

Features:
  - Leak-free revealed source count |S(p)| and mean painting sentiment shift delta_bar_p
    computed strictly from train-fold language means mu_s (excluding target_language from S(p)).
  - Precision-weighted latent painting score theta_hat_p combining revealed sources S(p)
    and optional ST3 visual prior (st3_oof.parquet / st3_val.parquet).
  - Metric-weighted L2-regularized logistic regression tuned via 5-fold GroupKFold(painting).
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
SUBMISSIONS_DIR = BASE_DIR / "submissions"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import evaluate  # noqa: E402


def _safe_logit(p: np.ndarray | float, eps: float = 0.02) -> np.ndarray | float:
    return logit(np.clip(p, eps, 1.0 - eps))


def estimate_language_means(
    train_pairs: pd.DataFrame, shrink_n: float = 20.0
) -> tuple[dict[str, float], float]:
    """Estimate language means in logit space from training-fold pairs only."""
    p_smooth = (train_pairs["k_pos"] + 0.5) / (train_pairs["n_annotators"] + 1.0)
    logits = logit(np.clip(p_smooth.to_numpy(dtype=np.float64), 0.01, 0.99))
    weights = train_pairs["n_annotators"].to_numpy(dtype=np.float64)
    global_mu = float(np.average(logits, weights=weights))

    tmp = pd.DataFrame(
        {
            "language": train_pairs["language"].to_numpy(),
            "w_logit": logits * weights,
            "w": weights,
        }
    )
    agg = tmp.groupby("language", as_index=False).sum()
    mu_map: dict[str, float] = {}
    for row in agg.itertuples(index=False):
        mu_map[row.language] = float(
            (row.w_logit + shrink_n * global_mu) / (row.w + shrink_n)
        )
    return mu_map, global_mu


def build_triple_features(
    triples_df: pd.DataFrame,
    mu_map: dict[str, float],
    global_mu: float,
    st3_prior_map: dict[tuple[str, str], float] | None = None,
    tau_prior: float = 1.0,
    tau_obs: float = 1.0,
    alpha_0: float = 5.0,
    n_obs_nominal: float = 5.0,
) -> np.ndarray:
    """Build leak-free multi-source features for a table of ST2 triples.

    Applies Beta-binomial smoothing (prior strength alpha_0=5.0 toward expit(mu_s))
    to source_p_positive before logit transforms, and excludes target_language from S(p).
    """
    # Collect unique revealed sources per painting from triples_df
    src_dedup = triples_df[
        ["painting", "source_language", "source_p_positive"]
    ].drop_duplicates(subset=["painting", "source_language"])

    sources_by_painting: dict[str, list[tuple[str, float]]] = {}
    for row in src_dedup.itertuples(index=False):
        mu_s = mu_map.get(row.source_language, global_mu)
        p_prior_s = float(expit(mu_s))
        p_smooth_s = (n_obs_nominal * float(row.source_p_positive) + alpha_0 * p_prior_s) / (
            n_obs_nominal + alpha_0
        )
        shift_s = float(_safe_logit(p_smooth_s)) - mu_s
        sources_by_painting.setdefault(row.painting, []).append(
            (row.source_language, shift_s)
        )

    n = len(triples_df)
    feats = np.zeros((n, 9), dtype=np.float64)

    for i, row in enumerate(triples_df.itertuples(index=False)):
        p = row.painting
        src = row.source_language
        tgt = row.target_language
        src_p_raw = float(row.source_p_positive)

        mu_s = mu_map.get(src, global_mu)
        mu_t = mu_map.get(tgt, global_mu)
        p_prior_s = float(expit(mu_s))
        src_p = (n_obs_nominal * src_p_raw + alpha_0 * p_prior_s) / (
            n_obs_nominal + alpha_0
        )
        src_logit = float(_safe_logit(src_p))
        src_shift = src_logit - mu_s

        # Exclude target_language from revealed source pool S(p)
        pool = [sh for lang, sh in sources_by_painting.get(p, []) if lang != tgt]
        n_sources = len(pool)
        sum_shift = float(sum(pool))
        mean_shift = sum_shift / n_sources if n_sources > 0 else 0.0

        # Optional ST3 visual prior
        if st3_prior_map is not None and (p, tgt) in st3_prior_map:
            st3_logit = float(_safe_logit(st3_prior_map[(p, tgt)]))
            st3_shift = st3_logit - mu_t
            has_st3 = 1.0
        else:
            st3_logit = mu_t
            st3_shift = 0.0
            has_st3 = 0.0

        # Precision-weighted latent painting score theta_p
        denom = (tau_prior if has_st3 else 0.25) + n_sources * tau_obs
        num = (tau_prior * st3_shift if has_st3 else 0.0) + tau_obs * sum_shift
        theta_p = num / denom

        feats[i, 0] = mu_t
        feats[i, 1] = mu_s
        feats[i, 2] = src_p
        feats[i, 3] = src_logit
        feats[i, 4] = src_shift
        feats[i, 5] = float(n_sources)
        feats[i, 6] = mean_shift
        feats[i, 7] = theta_p
        feats[i, 8] = st3_logit - mu_t

    return feats


def fit_weighted_logistic(
    X: np.ndarray, k_pos: np.ndarray, n_ann: np.ndarray, lam: float
) -> tuple[float, np.ndarray]:
    """Fit L2-regularized binomial logistic regression minimizing weighted NLL."""
    d = X.shape[1]
    theta0 = np.zeros(d + 1, dtype=np.float64)

    # Normalize total weight so lam has consistent scale across folds
    total_w = float(np.sum(n_ann))

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        b = theta[0]
        w = theta[1:]
        eta = b + X @ w
        softplus = np.logaddexp(0.0, eta)
        nll = np.sum(n_ann * softplus - k_pos * eta) / total_w
        loss = float(nll + 0.5 * lam * np.dot(w, w))
        p = expit(eta)
        err = (n_ann * p - k_pos) / total_w
        grad_b = float(np.sum(err))
        grad_w = X.T @ err + lam * w
        return loss, np.concatenate([[grad_b], grad_w])

    res = minimize(obj_and_grad, theta0, jac=True, method="L-BFGS-B")
    return float(res.x[0]), res.x[1:]


def load_st3_prior(filename: str) -> dict[tuple[str, str], float] | None:
    path = PROCESSED_DIR / filename
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    return {
        (str(r.painting).strip(), str(r.language).strip()): float(r.st3_p_positive)
        for r in df.itertuples(index=False)
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--make-submission", action="store_true")
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=RAW_DIR / "phase_inputs" / "dev" / "st2_test.csv",
    )
    parser.add_argument("--out-zip", type=Path, default=None)
    args = parser.parse_args()

    st2_train = pd.read_parquet(PROCESSED_DIR / "st2_train_triples.parquet")
    pairs_train = pd.read_parquet(PROCESSED_DIR / "pairs_train.parquet")
    st2_test = pd.read_csv(args.test_csv)
    st2_ref_path = RAW_DIR / "benchmark" / "dev_reference" / "st2" / "reference.csv"

    st3_oof_map = load_st3_prior("st3_oof.parquet")
    st3_val_map = load_st3_prior("st3_val.parquet")
    print(
        f"Loaded ST3 priors: oof={'YES' if st3_oof_map else 'NO'}, "
        f"val={'YES' if st3_val_map else 'NO'}"
    )

    # 5-fold GroupKFold on painting
    gkf = GroupKFold(n_splits=5)
    lam_grid = [0.01, 0.1, 1.0, 5.0, 20.0]
    best_lam = lam_grid[0]
    best_loss = float("inf")

    # Precompute fold features once (leak-free: mu_map from train fold pairs only)
    fold_cache = []
    for tr_idx, va_idx in gkf.split(st2_train, groups=st2_train["painting"]):
        tr_triples = st2_train.iloc[tr_idx]
        va_triples = st2_train.iloc[va_idx]
        tr_paintings = set(tr_triples["painting"].unique())
        tr_pairs_fold = pairs_train[pairs_train["painting"].isin(tr_paintings)]

        mu_map, global_mu = estimate_language_means(tr_pairs_fold)
        X_tr = build_triple_features(tr_triples, mu_map, global_mu, st3_oof_map)
        X_va = build_triple_features(va_triples, mu_map, global_mu, st3_oof_map)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)

        fold_cache.append(
            (
                va_idx,
                X_tr_s,
                tr_triples["target_k_pos"].to_numpy(dtype=np.float64),
                tr_triples["target_n_annotators"].to_numpy(dtype=np.float64),
                X_va_s,
            )
        )

    print("\n=== 5-Fold GroupKFold (groups=painting) Tuning ===")
    for lam in lam_grid:
        oof_preds = np.zeros(len(st2_train), dtype=np.float64)
        for va_idx, X_tr_s, k_tr, n_tr, X_va_s in fold_cache:
            b, w = fit_weighted_logistic(X_tr_s, k_tr, n_tr, lam=lam)
            oof_preds[va_idx] = expit(b + X_va_s @ w)

        oof_pred_df = st2_train[
            ["painting", "source_language", "target_language"]
        ].copy()
        oof_pred_df["p_positive"] = oof_preds
        scores = evaluate.score_st2(oof_pred_df, st2_train, mode="dev")
        print(f"  lam={lam:7.4f} | OOF log_loss={scores['log_loss']:.4f}")
        if scores["log_loss"] < best_loss:
            best_loss = scores["log_loss"]
            best_lam = lam

    print(f"\nSelected best lam={best_lam} (OOF log_loss={best_loss:.4f})")

    # Fit on full st2_train and predict on args.test_csv
    mu_full, global_mu_full = estimate_language_means(pairs_train)
    X_full_tr = build_triple_features(st2_train, mu_full, global_mu_full, st3_oof_map)
    X_dev_te = build_triple_features(st2_test, mu_full, global_mu_full, st3_val_map)

    scaler_full = StandardScaler()
    X_full_tr_s = scaler_full.fit_transform(X_full_tr)
    X_dev_te_s = scaler_full.transform(X_dev_te)

    b_full, w_full = fit_weighted_logistic(
        X_full_tr_s,
        st2_train["target_k_pos"].to_numpy(dtype=np.float64),
        st2_train["target_n_annotators"].to_numpy(dtype=np.float64),
        lam=best_lam,
    )
    dev_preds = np.clip(expit(b_full + X_dev_te_s @ w_full), 1e-6, 1.0 - 1e-6)

    dev_pred_df = st2_test[["painting", "source_language", "target_language"]].copy()
    dev_pred_df["p_positive"] = dev_preds

    if st2_ref_path.exists():
        st2_ref = pd.read_csv(st2_ref_path)
        ref_keys = set(zip(st2_ref["painting"].str.strip(), st2_ref["language"].str.strip()))
        test_keys = set(
            zip(dev_pred_df["painting"].str.strip(), dev_pred_df["target_language"].str.strip())
        )
        if test_keys <= ref_keys:
            val_scores = evaluate.score_st2(dev_pred_df, st2_ref, mode="dev")
            print(
                f"Val Score: log_loss={val_scores['log_loss']:.4f} "
                f"(ranked_targets={val_scores['n_ranked_targets']}, triples={val_scores['n_triples']})"
            )

    if args.make_submission or args.out_zip is not None:
        zip_path = args.out_zip if args.out_zip is not None else SUBMISSIONS_DIR / "st2_dev.zip"
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        assert list(dev_pred_df.columns) == [
            "painting",
            "source_language",
            "target_language",
            "p_positive",
        ]
        assert len(dev_pred_df) == len(st2_test)
        assert dev_pred_df["p_positive"].isna().sum() == 0
        assert (dev_pred_df["p_positive"] >= 0.0).all() and (
            dev_pred_df["p_positive"] <= 1.0
        ).all()

        csv_bytes = dev_pred_df.to_csv(index=False).encode("utf-8")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("predictions.csv", csv_bytes)
        print(
            f"Wrote {zip_path} | rows={len(dev_pred_df)} | NaNs={dev_pred_df['p_positive'].isna().sum()} "
            f"| range=[{dev_pred_df['p_positive'].min():.4f}, {dev_pred_df['p_positive'].max():.4f}]"
        )


if __name__ == "__main__":
    main()
