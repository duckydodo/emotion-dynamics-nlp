#!/usr/bin/env python3
"""Train ST3 (Image-Only Cross-Cultural Sentiment) two-stage decomposed model on CPU.

Stage 1: Global language intercepts + shared visual/metadata weights (LogisticRegression).
Stage 2: Language-specific residual heads (L2-regularized binomial NLL with Stage 1 logit offset).
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
SUBMISSIONS_DIR = BASE_DIR / "submissions"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import evaluate  # noqa: E402


def load_painting_metadata() -> pd.DataFrame:
    ann_path = RAW_DIR / "annotations" / "artelingo28_train_val.csv"
    df = pd.read_csv(ann_path, usecols=["painting", "art_style", "genre"])
    df["painting"] = df["painting"].astype(str).str.strip()
    df["art_style"] = df["art_style"].astype(str).str.strip()
    df["genre"] = df["genre"].astype(str).str.strip()
    return df.groupby("painting", as_index=False).first()


def load_embeddings(paintings: list[str]) -> np.ndarray | None:
    index_path = PROCESSED_DIR / "painting_index.json"
    clip_path = PROCESSED_DIR / "clip_vit_b32.npy"
    if not (index_path.exists() and clip_path.exists()):
        return None

    idx_data = json.loads(index_path.read_text())
    p2i: dict[str, int] = idx_data["painting_to_idx"]
    row_ids = [p2i[p] for p in paintings]

    parts = []
    clip_emb = np.load(clip_path).astype(np.float32)[row_ids]
    clip_norms = np.linalg.norm(clip_emb, axis=1, keepdims=True)
    parts.append(clip_emb / np.maximum(clip_norms, 1e-8))

    siglip_path = PROCESSED_DIR / "siglip_base_p16.npy"
    if siglip_path.exists():
        sig_emb = np.load(siglip_path).astype(np.float32)[row_ids]
        sig_norms = np.linalg.norm(sig_emb, axis=1, keepdims=True)
        parts.append(sig_emb / np.maximum(sig_norms, 1e-8))

    return np.hstack(parts)


def build_feature_matrix(
    paintings: list[str],
    meta_df: pd.DataFrame,
    ohe: OneHotEncoder,
    emb_matrix: np.ndarray | None,
) -> np.ndarray:
    meta_indexed = meta_df.set_index("painting").loc[paintings, ["art_style", "genre"]]
    cat_feats = ohe.transform(meta_indexed)
    if emb_matrix is None:
        return cat_feats.astype(np.float32)
    return np.hstack([emb_matrix, cat_feats]).astype(np.float32)


def expand_weighted_binary(
    X: np.ndarray, k_pos: np.ndarray, n_ann: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand (k_pos, n_ann) into weighted binary rows (y=1, w=k_pos) and (y=0, w=n_neg)."""
    n_neg = n_ann - k_pos
    pos_mask = k_pos > 0
    neg_mask = n_neg > 0

    X_exp = np.vstack([X[pos_mask], X[neg_mask]])
    y_exp = np.concatenate(
        [np.ones(pos_mask.sum(), dtype=np.int32), np.zeros(neg_mask.sum(), dtype=np.int32)]
    )
    w_exp = np.concatenate([k_pos[pos_mask], n_neg[neg_mask]]).astype(np.float64)
    return X_exp, y_exp, w_exp


def fit_residual_head(
    X: np.ndarray,
    k_pos: np.ndarray,
    n_ann: np.ndarray,
    offset_logit: np.ndarray,
    lam: float,
) -> tuple[float, np.ndarray]:
    """Fit L2-regularized residual logistic head (delta_b, delta_w) given Stage 1 logit offset."""
    d = X.shape[1]
    theta0 = np.zeros(d + 1, dtype=np.float64)

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        db = theta[0]
        dw = theta[1:]
        eta = offset_logit + db + X @ dw
        # Stable log(1 + exp(eta))
        softplus = np.logaddexp(0.0, eta)
        loss = float(np.sum(n_ann * softplus - k_pos * eta) + 0.5 * lam * np.dot(dw, dw))
        p = expit(eta)
        err = n_ann * p - k_pos
        grad_b = float(np.sum(err))
        grad_w = X.T @ err + lam * dw
        return loss, np.concatenate([[grad_b], grad_w])

    res = minimize(
        obj_and_grad,
        theta0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 60, "ftol": 1e-5},
    )
    return float(res.x[0]), res.x[1:].astype(np.float32)


def fit_stage1(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    X_by_painting: dict[str, np.ndarray],
    languages: list[str],
    lam1: float,
) -> dict[str, object]:
    lang_to_idx = {l: i for i, l in enumerate(languages)}
    n_langs = len(languages)

    def make_design(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X_vis = np.vstack([X_by_painting[p] for p in df["painting"]])
        L_oh = np.zeros((len(df), n_langs), dtype=np.float32)
        for row_i, lang in enumerate(df["language"]):
            if lang in lang_to_idx:
                L_oh[row_i, lang_to_idx[lang]] = 1.0
        return X_vis, np.hstack([L_oh, X_vis])

    X_tr_vis, X_tr_full = make_design(train_df)
    X_ev_vis, X_ev_full = make_design(eval_df)

    k_tr = train_df["k_pos"].to_numpy(dtype=np.float64)
    n_tr = train_df["n_annotators"].to_numpy(dtype=np.float64)

    X_exp, y_exp, w_exp = expand_weighted_binary(X_tr_full, k_tr, n_tr)
    stage1 = LogisticRegression(
        C=1.0 / lam1, fit_intercept=False, max_iter=500, solver="lbfgs"
    )
    stage1.fit(X_exp, y_exp, sample_weight=w_exp)

    w_full = stage1.coef_[0]
    return {
        "X_tr_vis": X_tr_vis,
        "X_ev_vis": X_ev_vis,
        "k_tr": k_tr,
        "n_tr": n_tr,
        "tr_langs": train_df["language"].to_numpy(),
        "ev_langs": eval_df["language"].to_numpy(),
        "eta1_tr": X_tr_full @ w_full,
        "eta1_ev": X_ev_full @ w_full,
    }


def predict_stage2(
    stage1_cache: dict[str, object],
    languages: list[str],
    lam2: float,
) -> np.ndarray:
    X_tr_vis: np.ndarray = stage1_cache["X_tr_vis"]  # type: ignore[assignment]
    X_ev_vis: np.ndarray = stage1_cache["X_ev_vis"]  # type: ignore[assignment]
    k_tr: np.ndarray = stage1_cache["k_tr"]  # type: ignore[assignment]
    n_tr: np.ndarray = stage1_cache["n_tr"]  # type: ignore[assignment]
    tr_langs: np.ndarray = stage1_cache["tr_langs"]  # type: ignore[assignment]
    ev_langs: np.ndarray = stage1_cache["ev_langs"]  # type: ignore[assignment]
    eta1_tr: np.ndarray = stage1_cache["eta1_tr"]  # type: ignore[assignment]
    eta1_ev: np.ndarray = stage1_cache["eta1_ev"]  # type: ignore[assignment]

    eta2_ev = eta1_ev.copy()
    for lang in languages:
        tr_mask = tr_langs == lang
        ev_mask = ev_langs == lang
        if not np.any(tr_mask) or not np.any(ev_mask):
            continue
        db, dw = fit_residual_head(
            X_tr_vis[tr_mask],
            k_tr[tr_mask],
            n_tr[tr_mask],
            eta1_tr[tr_mask],
            lam=lam2,
        )
        eta2_ev[ev_mask] = eta1_ev[ev_mask] + db + X_ev_vis[ev_mask] @ dw

    return np.clip(expit(eta2_ev), 1e-6, 1.0 - 1e-6)


def main() -> None:
    import warnings

    warnings.filterwarnings("ignore", category=FutureWarning)
    parser = argparse.ArgumentParser()
    parser.add_argument("--make-submission", action="store_true")
    parser.add_argument("--lam1", type=float, default=10.0)
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=RAW_DIR / "phase_inputs" / "dev" / "st3_test.csv",
    )
    parser.add_argument("--out-zip", type=Path, default=None)
    args = parser.parse_args()

    pairs_train = pd.read_parquet(PROCESSED_DIR / "pairs_train.parquet")
    pairs_val = pd.read_parquet(PROCESSED_DIR / "pairs_val.parquet")
    unique_paintings = pd.read_csv(PROCESSED_DIR / "unique_paintings.csv")
    meta_df = load_painting_metadata()

    all_paintings = unique_paintings["painting"].tolist()
    train_paintings = unique_paintings[unique_paintings["split"] == "train"][
        "painting"
    ].tolist()

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    ohe.fit(meta_df.set_index("painting").loc[train_paintings, ["art_style", "genre"]])

    emb_matrix = load_embeddings(all_paintings)
    has_emb = emb_matrix is not None
    print(
        f"Loaded features: embeddings={'YES ' + str(emb_matrix.shape) if has_emb else 'NO (metadata-only)'}"
    )

    X_all = build_feature_matrix(all_paintings, meta_df, ohe, emb_matrix)
    X_by_painting = {p: X_all[i] for i, p in enumerate(all_paintings)}
    languages = sorted(pairs_train["language"].unique().tolist())

    # 5-fold GroupKFold on pairs_train: fit Stage 1 once per fold, then sweep lam2
    gkf = GroupKFold(n_splits=5)
    fold_caches = []
    for tr_idx, va_idx in gkf.split(pairs_train, groups=pairs_train["painting"]):
        cache = fit_stage1(
            pairs_train.iloc[tr_idx],
            pairs_train.iloc[va_idx],
            X_by_painting,
            languages,
            lam1=args.lam1,
        )
        fold_caches.append((va_idx, cache))

    lam2_grid = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
    best_lam2 = lam2_grid[0]
    best_contrast = -1.0
    best_oof_preds = None

    print("\n=== 5-Fold GroupKFold (groups=painting) Tuning ===")
    for lam2 in lam2_grid:
        oof_preds = np.zeros(len(pairs_train), dtype=np.float64)
        for va_idx, cache in fold_caches:
            oof_preds[va_idx] = predict_stage2(cache, languages, lam2=lam2)
        oof_df = pairs_train[["painting", "language"]].copy()
        oof_df["p_positive"] = oof_preds
        scores = evaluate.score_st3(oof_df, pairs_train, mode="dev")
        print(
            f"  lam2={lam2:6.1f} | OOF contrast={scores['contrast']:.4f} | OOF log_loss={scores['log_loss']:.4f}"
        )
        if scores["contrast"] > best_contrast:
            best_contrast = scores["contrast"]
            best_lam2 = lam2
            best_oof_preds = oof_preds

    print(f"\nSelected best lam2={best_lam2} (OOF contrast={best_contrast:.4f})")

    # Fit on full train and evaluate on val
    full_cache = fit_stage1(
        pairs_train, pairs_val, X_by_painting, languages, lam1=args.lam1
    )
    val_preds = predict_stage2(full_cache, languages, lam2=best_lam2)
    val_pred_df = pairs_val[["painting", "language"]].copy()
    val_pred_df["p_positive"] = val_preds
    val_scores = evaluate.score_st3(val_pred_df, pairs_val, mode="dev")
    print(
        f"Val Score: contrast={val_scores['contrast']:.4f} | log_loss={val_scores['log_loss']:.4f} "
        f"(paintings={val_scores['n_paintings']}, langs={val_scores['n_ranked_languages']})"
    )

    # Save OOF & Val predictions for ST2
    oof_out = pairs_train[["painting", "language", "p_positive"]].copy()
    oof_out["st3_p_positive"] = best_oof_preds
    oof_out.to_parquet(PROCESSED_DIR / "st3_oof.parquet", index=False)

    val_out = pairs_val[["painting", "language", "p_positive"]].copy()
    val_out["st3_p_positive"] = val_preds
    val_out.to_parquet(PROCESSED_DIR / "st3_val.parquet", index=False)

    if args.make_submission or args.out_zip is not None:
        zip_path = args.out_zip if args.out_zip is not None else SUBMISSIONS_DIR / "st3_dev.zip"
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        st3_test = pd.read_csv(args.test_csv)
        test_cache = fit_stage1(
            pairs_train, st3_test, X_by_painting, languages, lam1=args.lam1
        )
        test_preds = predict_stage2(test_cache, languages, lam2=best_lam2)
        sub_df = st3_test[["painting", "language"]].copy()
        sub_df["p_positive"] = test_preds

        assert list(sub_df.columns) == ["painting", "language", "p_positive"]
        assert len(sub_df) == len(st3_test)
        assert sub_df["p_positive"].isna().sum() == 0
        assert (sub_df["p_positive"] >= 0.0).all() and (sub_df["p_positive"] <= 1.0).all()

        csv_bytes = sub_df.to_csv(index=False).encode("utf-8")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("predictions.csv", csv_bytes)
        print(
            f"Wrote {zip_path} | rows={len(sub_df)} | NaNs={sub_df['p_positive'].isna().sum()} "
            f"| range=[{sub_df['p_positive'].min():.4f}, {sub_df['p_positive'].max():.4f}]"
        )


if __name__ == "__main__":
    main()
