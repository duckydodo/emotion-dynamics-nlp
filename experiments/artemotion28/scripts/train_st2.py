#!/usr/bin/env python3
"""Train ST2 (Cross-Cultural Sentiment Divergence) on CPU with:
  - K=5 deterministic 50/50 masked-source partitions (matching st2_test.csv density)
  - Fold-strict 25x25 empirical cross-cultural covariance CF projection
  - ST3 8-emotion auxiliary probabilities + ST3 visual prior
  - Metric-weighted Binomial LR + shallow LightGBM ensemble + OOF temperature scaling
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
SUBMISSIONS_DIR = BASE_DIR / "submissions"
RESULTS_DIR = BASE_DIR / "results"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import evaluate  # noqa: E402

ALL_EMOTIONS = [
    "amusement",
    "awe",
    "contentment",
    "excitement",
    "anger",
    "disgust",
    "fear",
    "sadness",
]


def _safe_logit(p: np.ndarray | float, eps: float = 0.02) -> np.ndarray | float:
    return logit(np.clip(p, eps, 1.0 - eps))


def generate_masked_triples(pairs_df: pd.DataFrame, k_partitions: int = 5) -> pd.DataFrame:
    """Create K=5 deterministic 50/50 source/target language partitions per painting."""
    rows: list[dict[str, object]] = []
    grouped = pairs_df.sort_values(["painting", "language"]).groupby("painting", sort=True)

    for p_idx, (painting, grp) in enumerate(grouped):
        langs = grp["language"].tolist()
        if len(langs) < 2:
            continue
        p_map = {r.language: (float(r.p_positive), int(r.k_pos), int(r.n_annotators)) for r in grp.itertuples(index=False)}

        for k in range(k_partitions):
            rng = np.random.default_rng(10000 * k + p_idx)
            perm = list(rng.permutation(langs))
            mid = len(perm) // 2
            src_pool = perm[:mid]
            tgt_pool = perm[mid:]
            for s in src_pool:
                s_p, _, _ = p_map[s]
                for t in tgt_pool:
                    t_p, t_k, t_n = p_map[t]
                    rows.append(
                        {
                            "painting": painting,
                            "partition_id": k,
                            "source_language": s,
                            "target_language": t,
                            "source_p_positive": s_p,
                            "target_p_positive": t_p,
                            "target_k_pos": t_k,
                            "target_n_annotators": t_n,
                        }
                    )
    return pd.DataFrame(rows)


def estimate_language_means(
    train_pairs: pd.DataFrame, shrink_n: float = 20.0
) -> tuple[dict[str, float], float]:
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
    mu_map = {
        row.language: float((row.w_logit + shrink_n * global_mu) / (row.w + shrink_n))
        for row in agg.itertuples(index=False)
    }
    return mu_map, global_mu


def estimate_language_covariance(
    train_pairs: pd.DataFrame,
    mu_map: dict[str, float],
    global_mu: float,
    languages: list[str],
    alpha_0: float = 5.0,
    n_obs_nominal: float = 5.0,
    shrinkage: float = 0.25,
) -> tuple[np.ndarray, dict[str, int]]:
    """Compute shrinkage-regularized 25x25 language covariance over centered Beta-binomial logits."""
    lang_to_idx = {l: i for i, l in enumerate(languages)}
    paintings = sorted(train_pairs["painting"].unique().tolist())
    p_to_idx = {p: i for i, p in enumerate(paintings)}

    mat = np.full((len(paintings), len(languages)), np.nan, dtype=np.float64)
    for r in train_pairs.itertuples(index=False):
        if r.language not in lang_to_idx:
            continue
        mu_l = mu_map.get(r.language, global_mu)
        p_prior = float(expit(mu_l))
        p_sm = (n_obs_nominal * float(r.p_positive) + alpha_0 * p_prior) / (
            n_obs_nominal + alpha_0
        )
        mat[p_to_idx[r.painting], lang_to_idx[r.language]] = float(_safe_logit(p_sm)) - mu_l

    # Pairwise complete covariance
    df_mat = pd.DataFrame(mat, columns=languages)
    cov_raw = df_mat.cov(min_periods=10).to_numpy(dtype=np.float64)
    diag_vars = np.nanvar(mat, axis=0)
    diag_vars = np.where(np.isnan(diag_vars) | (diag_vars < 1e-4), 0.25, diag_vars)
    cov_raw = np.where(np.isnan(cov_raw), 0.0, cov_raw)
    np.fill_diagonal(cov_raw, diag_vars)

    diag_mat = np.diag(np.diag(cov_raw))
    cov_shrunk = (1.0 - shrinkage) * cov_raw + shrinkage * diag_mat + 1e-3 * np.eye(len(languages))
    return cov_shrunk, lang_to_idx


def build_triple_features(
    triples_df: pd.DataFrame,
    mu_map: dict[str, float],
    global_mu: float,
    cov_mat: np.ndarray,
    lang_to_idx: dict[str, int],
    st3_prior_map: dict[tuple[str, str], float] | None = None,
    st3_8emo_map: dict[tuple[str, str], np.ndarray] | None = None,
    tau_cf: float = 0.35,
    alpha_0: float = 5.0,
    n_obs_nominal: float = 5.0,
) -> np.ndarray:
    has_part = "partition_id" in triples_df.columns
    key_cols = ["painting", "partition_id"] if has_part else ["painting"]

    src_dedup = triples_df[key_cols + ["source_language", "source_p_positive"]].drop_duplicates(
        subset=key_cols + ["source_language"]
    )

    pools: dict[tuple[object, ...], list[tuple[str, float]]] = {}
    for row in src_dedup.itertuples(index=False):
        k_key = (row.painting, row.partition_id) if has_part else (row.painting,)
        mu_s = mu_map.get(row.source_language, global_mu)
        p_prior_s = float(expit(mu_s))
        p_sm = (n_obs_nominal * float(row.source_p_positive) + alpha_0 * p_prior_s) / (
            n_obs_nominal + alpha_0
        )
        d_s = float(_safe_logit(p_sm)) - mu_s
        pools.setdefault(k_key, []).append((row.source_language, d_s))

    # Cache CF conditional expectation per (pool_key, target_language)
    cf_cache: dict[tuple[tuple[object, ...], str], float] = {}
    stats_cache: dict[tuple[tuple[object, ...], str], tuple[float, float, float, float, float]] = {}

    n = len(triples_df)
    feats = np.zeros((n, 18), dtype=np.float64)

    for i, row in enumerate(triples_df.itertuples(index=False)):
        p = row.painting
        k_key = (p, row.partition_id) if has_part else (p,)
        src = row.source_language
        tgt = row.target_language

        mu_s = mu_map.get(src, global_mu)
        mu_t = mu_map.get(tgt, global_mu)
        p_prior_s = float(expit(mu_s))
        src_p_sm = (n_obs_nominal * float(row.source_p_positive) + alpha_0 * p_prior_s) / (
            n_obs_nominal + alpha_0
        )
        direct_src_logit = float(_safe_logit(src_p_sm))
        direct_src_shift = direct_src_logit - mu_s

        cache_id = (k_key, tgt)
        if cache_id not in stats_cache:
            pool = [(l, sh) for l, sh in pools.get(k_key, []) if l != tgt]
            if pool:
                vals = np.array([sh for _, sh in pool], dtype=np.float64)
                stats_cache[cache_id] = (
                    float(np.mean(vals)),
                    float(np.std(vals)),
                    float(np.min(vals)),
                    float(np.max(vals)),
                    float(len(pool)),
                )
            else:
                stats_cache[cache_id] = (0.0, 0.0, 0.0, 0.0, 0.0)

            if pool and tgt in lang_to_idx:
                s_indices = [lang_to_idx[l] for l, _ in pool if l in lang_to_idx]
                d_s_vec = np.array([sh for l, sh in pool if l in lang_to_idx], dtype=np.float64)
                if s_indices:
                    t_idx = lang_to_idx[tgt]
                    sigma_ts = cov_mat[t_idx, s_indices]
                    sigma_ss = cov_mat[np.ix_(s_indices, s_indices)] + tau_cf * np.eye(len(s_indices))
                    cf_cache[cache_id] = float(sigma_ts @ np.linalg.solve(sigma_ss, d_s_vec))
                else:
                    cf_cache[cache_id] = stats_cache[cache_id][0]
            else:
                cf_cache[cache_id] = stats_cache[cache_id][0]

        mean_sh, std_sh, min_sh, max_sh, n_src = stats_cache[cache_id]
        cf_shift = cf_cache[cache_id]

        st3_logit = (
            float(_safe_logit(st3_prior_map[(p, tgt)]))
            if (st3_prior_map is not None and (p, tgt) in st3_prior_map)
            else mu_t
        )
        emo8 = (
            st3_8emo_map[(p, tgt)]
            if (st3_8emo_map is not None and (p, tgt) in st3_8emo_map)
            else np.full(8, 0.125, dtype=np.float64)
        )

        feats[i, 0] = mu_t
        feats[i, 1] = mu_s
        feats[i, 2] = direct_src_logit
        feats[i, 3] = direct_src_shift
        feats[i, 4] = cf_shift
        feats[i, 5] = mean_sh
        feats[i, 6] = std_sh
        feats[i, 7] = min_sh
        feats[i, 8] = max_sh
        feats[i, 9] = n_src
        feats[i, 10:18] = emo8
        # Store st3_pred_logit in extra slot? Let's make feats 19 cols!
    return feats


def build_triple_features_v2(
    triples_df: pd.DataFrame,
    mu_map: dict[str, float],
    global_mu: float,
    cov_mat: np.ndarray,
    lang_to_idx: dict[str, int],
    st3_prior_map: dict[tuple[str, str], float] | None = None,
    st3_8emo_map: dict[tuple[str, str], np.ndarray] | None = None,
    tau_cf: float = 0.35,
    alpha_0: float = 5.0,
    n_obs_nominal: float = 5.0,
) -> np.ndarray:
    """19 features: 11 tabular/CF features + 8 st3_8emo_probs."""
    base = build_triple_features(
        triples_df, mu_map, global_mu, cov_mat, lang_to_idx,
        st3_prior_map, st3_8emo_map, tau_cf, alpha_0, n_obs_nominal
    )
    st3_logits = np.array(
        [
            float(_safe_logit(st3_prior_map[(r.painting, r.target_language)]))
            if (st3_prior_map is not None and (r.painting, r.target_language) in st3_prior_map)
            else mu_map.get(r.target_language, global_mu)
            for r in triples_df.itertuples(index=False)
        ],
        dtype=np.float64,
    ).reshape(-1, 1)
    return np.hstack([base[:, :10], st3_logits, base[:, 10:18]])


def compute_hierarchical_weights(df: pd.DataFrame) -> np.ndarray:
    pair_counts = df.groupby(["source_language", "target_language"])["painting"].transform("count")
    n_partners = df.groupby("target_language")["source_language"].transform("nunique")
    w = 1.0 / np.maximum(pair_counts.to_numpy(dtype=np.float64) * n_partners.to_numpy(dtype=np.float64), 1.0)
    return w / np.mean(w)


def fit_weighted_logistic(
    X: np.ndarray, k_pos: np.ndarray, n_ann: np.ndarray, metric_w: np.ndarray, lam: float
) -> tuple[float, np.ndarray]:
    d = X.shape[1]
    theta0 = np.zeros(d + 1, dtype=np.float64)
    w_eff = metric_w
    total_w = float(np.sum(w_eff * n_ann))

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        b = theta[0]
        w = theta[1:]
        eta = b + X @ w
        softplus = np.logaddexp(0.0, eta)
        nll = np.sum(w_eff * (n_ann * softplus - k_pos * eta)) / total_w
        loss = float(nll + 0.5 * lam * np.dot(w, w))
        p = expit(eta)
        err = w_eff * (n_ann * p - k_pos) / total_w
        grad_b = float(np.sum(err))
        grad_w = X.T @ err + lam * w
        return loss, np.concatenate([[grad_b], grad_w])

    res = minimize(obj_and_grad, theta0, jac=True, method="L-BFGS-B")
    return float(res.x[0]), res.x[1:]


def fit_predict_lgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    w_va: np.ndarray,
    X_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    dtrain = lgb.Dataset(X_tr, label=y_tr, weight=w_tr)
    dval = lgb.Dataset(X_va, label=y_va, weight=w_va, reference=dtrain)
    params = {
        "objective": "cross_entropy",
        "metric": "cross_entropy",
        "max_depth": 4,
        "num_leaves": 15,
        "min_child_samples": 50,
        "colsample_bytree": 0.7,
        "learning_rate": 0.03,
        "verbosity": -1,
        "seed": 42,
        "n_jobs": 4,
    }
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=1000,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    return (
        np.clip(booster.predict(X_va), 1e-6, 1.0 - 1e-6),
        np.clip(booster.predict(X_te), 1e-6, 1.0 - 1e-6),
    )


def load_st3_maps(
    prior_file: str, emo_file: str
) -> tuple[dict[tuple[str, str], float] | None, dict[tuple[str, str], np.ndarray] | None]:
    prior_map = None
    p_path = PROCESSED_DIR / prior_file
    if p_path.exists():
        df = pd.read_parquet(p_path)
        prior_map = {
            (str(r.painting).strip(), str(r.language).strip()): float(r.st3_p_positive)
            for r in df.itertuples(index=False)
        }

    emo_map = None
    e_path = PROCESSED_DIR / emo_file
    if e_path.exists():
        df = pd.read_parquet(e_path)
        cols = [f"p_{e}" for e in ALL_EMOTIONS]
        vals = df[cols].to_numpy(dtype=np.float64)
        emo_map = {
            (str(p).strip(), str(l).strip()): vals[i]
            for i, (p, l) in enumerate(zip(df["painting"], df["language"]))
        }
    return prior_map, emo_map


class MaskedScorer:
    """Exact, vectorized hierarchical ST2 scorer across K masked partitions."""

    def __init__(self, masked_triples: pd.DataFrame) -> None:
        self.k_pos = masked_triples["target_k_pos"].to_numpy(dtype=np.float64)
        self.n_ann = masked_triples["target_n_annotators"].to_numpy(dtype=np.float64)
        self.n_neg = self.n_ann - self.k_pos
        self.partitions: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

        for _pid, grp in masked_triples.groupby("partition_id", sort=True):
            idx = grp.index.to_numpy()
            # Filter eligible target languages (>=5 partners, >=3 paintings)
            n_partners = grp.groupby("target_language")["source_language"].nunique()
            n_paintings = grp.groupby("target_language")["painting"].nunique()
            elig_targets = sorted(
                t for t in n_partners.index
                if n_partners[t] >= 5 and n_paintings[t] >= 3
            )
            tgt_map = {t: i for i, t in enumerate(elig_targets)}
            mask = grp["target_language"].isin(tgt_map).to_numpy()
            idx_e = idx[mask]
            sub = grp.iloc[mask]
            pair_codes, _ = pd.MultiIndex.from_arrays(
                [sub["source_language"], sub["target_language"]]
            ).factorize(sort=False)
            # Map each unique pair_code to its target_idx
            n_pairs = pair_codes.max() + 1
            pair_counts = np.bincount(pair_codes, minlength=n_pairs).astype(np.float64)
            pair_to_tgt = np.zeros(n_pairs, dtype=np.int64)
            for pc, t in zip(pair_codes, sub["target_language"]):
                pair_to_tgt[pc] = tgt_map[t]
            tgt_counts = np.bincount(pair_to_tgt, minlength=len(elig_targets)).astype(np.float64)
            self.partitions.append((idx_e, pair_codes, pair_counts, pair_to_tgt, tgt_counts))

    def score(self, preds: np.ndarray) -> float:
        q = np.clip(preds, 0.01, 0.99)
        ll = -(self.k_pos * np.log2(q) + self.n_neg * np.log2(1.0 - q)) / self.n_ann
        part_losses = []
        for idx_e, pair_codes, pair_counts, pair_to_tgt, tgt_counts in self.partitions:
            pair_means = np.bincount(pair_codes, weights=ll[idx_e], minlength=len(pair_counts)) / pair_counts
            tgt_means = np.bincount(pair_to_tgt, weights=pair_means, minlength=len(tgt_counts)) / tgt_counts
            part_losses.append(float(np.mean(tgt_means)))
        return float(np.mean(part_losses))


def score_masked_oof(
    masked_triples: pd.DataFrame, oof_preds: np.ndarray, scorer: MaskedScorer | None = None
) -> float:
    if scorer is None:
        scorer = MaskedScorer(masked_triples)
    return scorer.score(oof_preds)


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

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pairs_train = pd.read_parquet(PROCESSED_DIR / "pairs_train.parquet")
    st2_test = pd.read_csv(args.test_csv)
    st2_ref_path = RAW_DIR / "benchmark" / "dev_reference" / "st2" / "reference.csv"

    st3_oof_map, emo_oof_map = load_st3_maps("st3_oof.parquet", "st3_8emo_oof.parquet")
    st3_val_map, emo_val_map = load_st3_maps("st3_val.parquet", "st3_8emo_val.parquet")
    print(
        f"Loaded ST3 priors: oof={'YES' if st3_oof_map else 'NO'}, val={'YES' if st3_val_map else 'NO'} | "
        f"8-emo: oof={'YES' if emo_oof_map else 'NO'}, val={'YES' if emo_val_map else 'NO'}"
    )

    masked_triples = generate_masked_triples(pairs_train, k_partitions=5)
    scorer = MaskedScorer(masked_triples)
    languages = sorted(pairs_train["language"].unique().tolist())
    print(f"Generated K=5 masked 50/50 triples: {len(masked_triples)} rows")

    gkf = GroupKFold(n_splits=5)
    lam_grid = [0.01, 0.1, 1.0, 5.0, 20.0]

    fold_data = []
    for tr_idx, va_idx in gkf.split(masked_triples, groups=masked_triples["painting"]):
        tr_df = masked_triples.iloc[tr_idx]
        va_df = masked_triples.iloc[va_idx]
        tr_paintings = set(tr_df["painting"].unique())
        tr_pairs_fold = pairs_train[pairs_train["painting"].isin(tr_paintings)]

        mu_map, global_mu = estimate_language_means(tr_pairs_fold)
        cov_mat, l2i = estimate_language_covariance(tr_pairs_fold, mu_map, global_mu, languages)

        X_tr = build_triple_features_v2(tr_df, mu_map, global_mu, cov_mat, l2i, st3_oof_map, emo_oof_map)
        X_va = build_triple_features_v2(va_df, mu_map, global_mu, cov_mat, l2i, st3_oof_map, emo_oof_map)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)

        w_tr_metric = compute_hierarchical_weights(tr_df)
        w_va_metric = compute_hierarchical_weights(va_df)
        fold_data.append((tr_df, va_df, va_idx, X_tr, X_va, X_tr_s, X_va_s, w_tr_metric, w_va_metric))

    # Tune LR lambda on masked-source OOF
    best_lam = lam_grid[0]
    best_lr_loss = float("inf")
    lr_oof = np.zeros(len(masked_triples), dtype=np.float64)

    print("\n=== ST2 Masked-Source 5-Fold GroupKFold (LR) ===")
    for lam in lam_grid:
        oof = np.zeros(len(masked_triples), dtype=np.float64)
        for tr_df, _va_df, va_idx, _X_tr, _X_va, X_tr_s, X_va_s, w_tr_m, _w_va_m in fold_data:
            b, w = fit_weighted_logistic(
                X_tr_s,
                tr_df["target_k_pos"].to_numpy(dtype=np.float64),
                tr_df["target_n_annotators"].to_numpy(dtype=np.float64),
                w_tr_m,
                lam=lam,
            )
            oof[va_idx] = np.clip(expit(b + X_va_s @ w), 1e-6, 1.0 - 1e-6)
        oof_loss = scorer.score(oof)
        print(f"  lam={lam:6.2f} | OOF log_loss={oof_loss:.4f}")
        if oof_loss < best_lr_loss:
            best_lr_loss = oof_loss
            best_lam = lam
            lr_oof = oof

    # Train shallow regularized LightGBM per fold
    print("\n=== ST2 Masked-Source 5-Fold GroupKFold (LightGBM) ===")
    lgb_oof = np.zeros(len(masked_triples), dtype=np.float64)
    for tr_df, va_df, va_idx, X_tr, X_va, _X_tr_s, _X_va_s, w_tr_m, w_va_m in fold_data:
        y_tr = tr_df["target_p_positive"].to_numpy(dtype=np.float64)
        y_va = va_df["target_p_positive"].to_numpy(dtype=np.float64)
        w_tr_lgb = w_tr_m * tr_df["target_n_annotators"].to_numpy(dtype=np.float64)
        w_va_lgb = w_va_m * va_df["target_n_annotators"].to_numpy(dtype=np.float64)
        va_pred, _ = fit_predict_lgb(X_tr, y_tr, w_tr_lgb, X_va, y_va, w_va_lgb, X_va)
        lgb_oof[va_idx] = va_pred

    lgb_oof_loss = scorer.score(lgb_oof)
    print(f"  LightGBM OOF log_loss={lgb_oof_loss:.4f}")

    # Tune blend weight alpha & temperature T on masked OOF
    best_alpha = 1.0
    best_temp = 1.0
    best_oof_loss = float("inf")
    logit_lr = logit(lr_oof)
    logit_lgb = logit(lgb_oof)

    for a_int in range(0, 21):
        alpha = a_int / 20.0
        blended_logit = alpha * logit_lr + (1.0 - alpha) * logit_lgb
        for t_int in range(50, 155, 10):
            temp = t_int / 100.0
            cand = np.clip(expit(blended_logit / temp), 1e-6, 1.0 - 1e-6)
            loss_cand = scorer.score(cand)
            if loss_cand < best_oof_loss:
                best_oof_loss = loss_cand
                best_alpha = alpha
                best_temp = temp

    print(
        f"\nSelected blend alpha_LR={best_alpha:.2f}, temp={best_temp:.2f} "
        f"| Masked OOF log_loss={best_oof_loss:.4f} (LR={best_lr_loss:.4f}, LGB={lgb_oof_loss:.4f})"
    )

    # Full-train fit -> predict on args.test_csv
    mu_full, global_mu_full = estimate_language_means(pairs_train)
    cov_full, l2i_full = estimate_language_covariance(pairs_train, mu_full, global_mu_full, languages)

    X_full_tr = build_triple_features_v2(masked_triples, mu_full, global_mu_full, cov_full, l2i_full, st3_oof_map, emo_oof_map)
    X_dev_te = build_triple_features_v2(st2_test, mu_full, global_mu_full, cov_full, l2i_full, st3_val_map, emo_val_map)

    scaler_full = StandardScaler()
    X_full_tr_s = scaler_full.fit_transform(X_full_tr)
    X_dev_te_s = scaler_full.transform(X_dev_te)
    w_full_m = compute_hierarchical_weights(masked_triples)

    b_full, w_full = fit_weighted_logistic(
        X_full_tr_s,
        masked_triples["target_k_pos"].to_numpy(dtype=np.float64),
        masked_triples["target_n_annotators"].to_numpy(dtype=np.float64),
        w_full_m,
        lam=best_lam,
    )
    te_lr = np.clip(expit(b_full + X_dev_te_s @ w_full), 1e-6, 1.0 - 1e-6)

    y_full = masked_triples["target_p_positive"].to_numpy(dtype=np.float64)
    w_full_lgb = w_full_m * masked_triples["target_n_annotators"].to_numpy(dtype=np.float64)
    _, te_lgb = fit_predict_lgb(X_full_tr, y_full, w_full_lgb, X_full_tr, y_full, w_full_lgb, X_dev_te)

    te_logit = best_alpha * logit(te_lr) + (1.0 - best_alpha) * logit(te_lgb)
    te_preds = np.clip(expit(te_logit / best_temp), 1e-6, 1.0 - 1e-6)

    dev_pred_df = st2_test[["painting", "source_language", "target_language"]].copy()
    dev_pred_df["p_positive"] = te_preds

    val_scores = None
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

    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "subtask": "st2",
        "best_lam": best_lam,
        "alpha_lr": best_alpha,
        "temperature": best_temp,
        "oof_lr_log_loss": best_lr_loss,
        "oof_lgb_log_loss": lgb_oof_loss,
        "oof_blend_log_loss": best_oof_loss,
        "val_scores": val_scores,
    }
    with (RESULTS_DIR / "ablation_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry) + "\n")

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

        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("predictions.csv", dev_pred_df.to_csv(index=False).encode("utf-8"))
        print(
            f"Wrote {zip_path} | rows={len(dev_pred_df)} | NaNs={dev_pred_df['p_positive'].isna().sum()} "
            f"| range=[{dev_pred_df['p_positive'].min():.4f}, {dev_pred_df['p_positive'].max():.4f}]"
        )


if __name__ == "__main__":
    main()
