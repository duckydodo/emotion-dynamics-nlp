#!/usr/bin/env python3
"""Train ST3 (Image-Only Cross-Cultural Sentiment) 3-head ensemble on CPU.

Heads:
  1. Calibrated Binary: Two-stage decomposed binomial LR.
  2. 8-Emotion Auxiliary: Two-stage decomposed binomial LR per emotion -> p_pos_8emo = sum(pos_4)/sum(all_8).
  3. Direct Within-Painting Contrast: Painting-centered residual Ridge on per-fold SVD(64) visual features.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore", category=FutureWarning)

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
SUBMISSIONS_DIR = BASE_DIR / "submissions"
RESULTS_DIR = BASE_DIR / "results"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import evaluate  # noqa: E402

BACKBONE_FILES = [
    ("clip_b32", "clip_vit_b32.npy"),
    ("siglip_b16", "siglip_base_p16.npy"),
    ("siglip_so400m", "siglip_so400m_p14_384.npy"),
    ("dinov2_large", "dinov2_large.npy"),
]

POS_EMOTIONS = ["amusement", "awe", "contentment", "excitement"]
NEG_EMOTIONS = ["anger", "disgust", "fear", "sadness"]
ALL_EMOTIONS = POS_EMOTIONS + NEG_EMOTIONS


def load_painting_metadata() -> pd.DataFrame:
    ann_path = RAW_DIR / "annotations" / "artelingo28_train_val.csv"
    df = pd.read_csv(ann_path, usecols=["painting", "art_style", "genre"])
    df["painting"] = df["painting"].astype(str).str.strip()
    df["art_style"] = df["art_style"].astype(str).str.strip()
    df["genre"] = df["genre"].astype(str).str.strip()
    return df.groupby("painting", as_index=False).first()


def load_embeddings(paintings: list[str]) -> tuple[np.ndarray | None, list[str]]:
    index_path = PROCESSED_DIR / "painting_index.json"
    if not index_path.exists():
        return None, []

    idx_data = json.loads(index_path.read_text())
    p2i: dict[str, int] = idx_data["painting_to_idx"]
    row_ids = [p2i[p] for p in paintings]

    parts: list[np.ndarray] = []
    loaded_names: list[str] = []
    for name, fname in BACKBONE_FILES:
        fpath = PROCESSED_DIR / fname
        if fpath.exists():
            emb = np.load(fpath).astype(np.float32)[row_ids]
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            parts.append(emb / np.maximum(norms, 1e-8))
            loaded_names.append(name)

    if not parts:
        return None, []
    return np.hstack(parts), loaded_names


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
    maxiter: int = 50,
) -> tuple[float, np.ndarray]:
    d = X.shape[1]
    theta0 = np.zeros(d + 1, dtype=np.float64)

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        db = theta[0]
        dw = theta[1:]
        eta = offset_logit + db + X @ dw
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
        options={"maxiter": maxiter, "ftol": 1e-5},
    )
    return float(res.x[0]), res.x[1:].astype(np.float32)


def make_design_matrices(
    df: pd.DataFrame,
    X_by_painting: dict[str, np.ndarray],
    languages: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    lang_to_idx = {l: i for i, l in enumerate(languages)}
    n_langs = len(languages)
    X_vis = np.vstack([X_by_painting[p] for p in df["painting"]])
    L_oh = np.zeros((len(df), n_langs), dtype=np.float32)
    for row_i, lang in enumerate(df["language"]):
        if lang in lang_to_idx:
            L_oh[row_i, lang_to_idx[lang]] = 1.0
    return X_vis, np.hstack([L_oh, X_vis])


def fit_two_stage_target(
    X_tr_vis: np.ndarray,
    X_tr_full: np.ndarray,
    X_ev_vis: np.ndarray,
    X_ev_full: np.ndarray,
    tr_langs: np.ndarray,
    ev_langs: np.ndarray,
    k_tr: np.ndarray,
    n_tr: np.ndarray,
    languages: list[str],
    lam1: float,
    lam2: float,
    maxiter: int = 50,
) -> np.ndarray:
    X_exp, y_exp, w_exp = expand_weighted_binary(X_tr_full, k_tr, n_tr)
    stage1 = LogisticRegression(
        C=1.0 / lam1, fit_intercept=False, max_iter=400, solver="lbfgs"
    )
    stage1.fit(X_exp, y_exp, sample_weight=w_exp)
    w_full = stage1.coef_[0]
    eta1_tr = X_tr_full @ w_full
    eta1_ev = X_ev_full @ w_full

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
            maxiter=maxiter,
        )
        eta2_ev[ev_mask] = eta1_ev[ev_mask] + db + X_ev_vis[ev_mask] @ dw
    return np.clip(expit(eta2_ev), 1e-6, 1.0 - 1e-6)


def fit_predict_contrast_head(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    X_by_painting: dict[str, np.ndarray],
    languages: list[str],
    svd_dim: int = 64,
    alpha: float = 50.0,
) -> np.ndarray:
    """Head 3: Painting-centered residual Ridge on per-fold SVD(64) visual features."""
    tr_paintings = sorted(train_df["painting"].unique().tolist())
    ev_paintings = sorted(eval_df["painting"].unique().tolist())

    X_tr_p = np.vstack([X_by_painting[p] for p in tr_paintings])
    n_comp = min(svd_dim, X_tr_p.shape[1] - 1, X_tr_p.shape[0] - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    Z_tr_p = svd.fit_transform(X_tr_p)
    z_map = {p: Z_tr_p[i] for i, p in enumerate(tr_paintings)}

    X_ev_p = np.vstack([X_by_painting[p] for p in ev_paintings])
    Z_ev_p = svd.transform(X_ev_p)
    for i, p in enumerate(ev_paintings):
        z_map[p] = Z_ev_p[i]

    # Painting-centered residuals r_{p, l} = y_{p, l} - y_bar_p
    p_means = train_df.groupby("painting")["p_positive"].transform("mean")
    r_tr = (train_df["p_positive"] - p_means).to_numpy(dtype=np.float64)
    w_tr = train_df["n_annotators"].to_numpy(dtype=np.float64)

    Z_tr = np.vstack([z_map[p] for p in train_df["painting"]])
    Z_ev = np.vstack([z_map[p] for p in eval_df["painting"]])

    tr_langs = train_df["language"].to_numpy()
    ev_langs = eval_df["language"].to_numpy()

    r_pred = np.zeros(len(eval_df), dtype=np.float64)
    for lang in languages:
        tr_mask = tr_langs == lang
        ev_mask = ev_langs == lang
        if not np.any(tr_mask) or not np.any(ev_mask):
            continue
        reg = Ridge(alpha=alpha, fit_intercept=True)
        reg.fit(Z_tr[tr_mask], r_tr[tr_mask], sample_weight=w_tr[tr_mask])
        r_pred[ev_mask] = reg.predict(Z_ev[ev_mask])

    return r_pred


def anchor_contrast_to_probs(
    eval_df: pd.DataFrame, head1_preds: np.ndarray, r_pred: np.ndarray
) -> np.ndarray:
    """Anchor centered contrast predictions to Head 1 painting-level means."""
    tmp = pd.DataFrame(
        {"painting": eval_df["painting"].to_numpy(), "p1": head1_preds}
    )
    p1_bar = tmp.groupby("painting")["p1"].transform("mean").to_numpy()
    return np.clip(p1_bar + r_pred, 0.01, 0.99)


def run_cv_and_eval(
    pairs_train: pd.DataFrame,
    pairs_val: pd.DataFrame,
    X_by_painting: dict[str, np.ndarray],
    languages: list[str],
    lam1: float,
) -> dict[str, object]:
    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(pairs_train, groups=pairs_train["painting"]))

    # --- Head 1: Calibrated Binary (tune lam2) ---
    fold_stage1 = []
    for tr_idx, va_idx in folds:
        tr_df = pairs_train.iloc[tr_idx]
        va_df = pairs_train.iloc[va_idx]
        X_tr_vis, X_tr_full = make_design_matrices(tr_df, X_by_painting, languages)
        X_va_vis, X_va_full = make_design_matrices(va_df, X_by_painting, languages)
        k_tr = tr_df["k_pos"].to_numpy(dtype=np.float64)
        n_tr = tr_df["n_annotators"].to_numpy(dtype=np.float64)

        X_exp, y_exp, w_exp = expand_weighted_binary(X_tr_full, k_tr, n_tr)
        s1 = LogisticRegression(C=1.0 / lam1, fit_intercept=False, max_iter=400, solver="lbfgs")
        s1.fit(X_exp, y_exp, sample_weight=w_exp)
        w_full = s1.coef_[0]
        fold_stage1.append(
            {
                "va_idx": va_idx,
                "X_tr_vis": X_tr_vis,
                "X_va_vis": X_va_vis,
                "k_tr": k_tr,
                "n_tr": n_tr,
                "tr_langs": tr_df["language"].to_numpy(),
                "va_langs": va_df["language"].to_numpy(),
                "eta1_tr": X_tr_full @ w_full,
                "eta1_va": X_va_full @ w_full,
            }
        )

    lam2_grid = [3.0, 10.0, 30.0]
    best_lam2 = lam2_grid[0]
    best_h1_contrast = -1.0
    h1_oof = np.zeros(len(pairs_train), dtype=np.float64)

    print("\n=== Head 1 (Calibrated Binary) 5-Fold Tuning ===")
    for lam2 in lam2_grid:
        oof = np.zeros(len(pairs_train), dtype=np.float64)
        for fc in fold_stage1:
            eta2_va = fc["eta1_va"].copy()
            for lang in languages:
                tr_m = fc["tr_langs"] == lang
                va_m = fc["va_langs"] == lang
                if not np.any(tr_m) or not np.any(va_m):
                    continue
                db, dw = fit_residual_head(
                    fc["X_tr_vis"][tr_m], fc["k_tr"][tr_m], fc["n_tr"][tr_m],
                    fc["eta1_tr"][tr_m], lam=lam2, maxiter=50,
                )
                eta2_va[va_m] = fc["eta1_va"][va_m] + db + fc["X_va_vis"][va_m] @ dw
            oof[fc["va_idx"]] = np.clip(expit(eta2_va), 1e-6, 1.0 - 1e-6)
        sc = evaluate.score_st3(
            pairs_train[["painting", "language"]].assign(p_positive=oof), pairs_train
        )
        print(f"  lam2={lam2:5.1f} | OOF contrast={sc['contrast']:.4f} | log_loss={sc['log_loss']:.4f}")
        if sc["contrast"] > best_h1_contrast:
            best_h1_contrast = sc["contrast"]
            best_lam2 = lam2
            h1_oof = oof

    # Full train -> val for Head 1
    X_tr_vis_f, X_tr_full_f = make_design_matrices(pairs_train, X_by_painting, languages)
    X_va_vis_f, X_va_full_f = make_design_matrices(pairs_val, X_by_painting, languages)
    h1_val = fit_two_stage_target(
        X_tr_vis_f, X_tr_full_f, X_va_vis_f, X_va_full_f,
        pairs_train["language"].to_numpy(), pairs_val["language"].to_numpy(),
        pairs_train["k_pos"].to_numpy(dtype=np.float64),
        pairs_train["n_annotators"].to_numpy(dtype=np.float64),
        languages, lam1=lam1, lam2=best_lam2, maxiter=50,
    )

    # --- Head 2: 8-Emotion Auxiliary ---
    print("\n=== Head 2 (8-Emotion Auxiliary) ===")
    emo_oof = np.zeros((len(pairs_train), len(ALL_EMOTIONS)), dtype=np.float64)
    emo_val = np.zeros((len(pairs_val), len(ALL_EMOTIONS)), dtype=np.float64)
    for e_i, emo in enumerate(ALL_EMOTIONS):
        col = f"n_{emo}"
        for tr_idx, va_idx in folds:
            tr_df = pairs_train.iloc[tr_idx]
            va_df = pairs_train.iloc[va_idx]
            X_tv, X_tf = make_design_matrices(tr_df, X_by_painting, languages)
            X_vv, X_vf = make_design_matrices(va_df, X_by_painting, languages)
            emo_oof[va_idx, e_i] = fit_two_stage_target(
                X_tv, X_tf, X_vv, X_vf,
                tr_df["language"].to_numpy(), va_df["language"].to_numpy(),
                tr_df[col].to_numpy(dtype=np.float64),
                tr_df["n_annotators"].to_numpy(dtype=np.float64),
                languages, lam1=lam1, lam2=best_lam2, maxiter=35,
            )
        emo_val[:, e_i] = fit_two_stage_target(
            X_tr_vis_f, X_tr_full_f, X_va_vis_f, X_va_full_f,
            pairs_train["language"].to_numpy(), pairs_val["language"].to_numpy(),
            pairs_train[col].to_numpy(dtype=np.float64),
            pairs_train["n_annotators"].to_numpy(dtype=np.float64),
            languages, lam1=lam1, lam2=best_lam2, maxiter=35,
        )

    h2_oof = np.clip(emo_oof[:, :4].sum(axis=1) / np.maximum(emo_oof.sum(axis=1), 1e-8), 1e-6, 1.0 - 1e-6)
    h2_val = np.clip(emo_val[:, :4].sum(axis=1) / np.maximum(emo_val.sum(axis=1), 1e-8), 1e-6, 1.0 - 1e-6)
    sc_h2_oof = evaluate.score_st3(pairs_train[["painting", "language"]].assign(p_positive=h2_oof), pairs_train)
    sc_h2_val = evaluate.score_st3(pairs_val[["painting", "language"]].assign(p_positive=h2_val), pairs_val)
    print(f"  Head 2 OOF: contrast={sc_h2_oof['contrast']:.4f} | log_loss={sc_h2_oof['log_loss']:.4f}")
    print(f"  Head 2 Val: contrast={sc_h2_val['contrast']:.4f} | log_loss={sc_h2_val['log_loss']:.4f}")

    # --- Head 3: Direct Within-Painting Contrast ---
    print("\n=== Head 3 (Direct Within-Painting Contrast, SVD=64) ===")
    r3_oof = np.zeros(len(pairs_train), dtype=np.float64)
    for tr_idx, va_idx in folds:
        r3_oof[va_idx] = fit_predict_contrast_head(
            pairs_train.iloc[tr_idx], pairs_train.iloc[va_idx], X_by_painting, languages
        )
    r3_val = fit_predict_contrast_head(pairs_train, pairs_val, X_by_painting, languages)
    h3_oof = anchor_contrast_to_probs(pairs_train, h1_oof, r3_oof)
    h3_val = anchor_contrast_to_probs(pairs_val, h1_val, r3_val)
    sc_h3_oof = evaluate.score_st3(pairs_train[["painting", "language"]].assign(p_positive=h3_oof), pairs_train)
    sc_h3_val = evaluate.score_st3(pairs_val[["painting", "language"]].assign(p_positive=h3_val), pairs_val)
    print(f"  Head 3 OOF: contrast={sc_h3_oof['contrast']:.4f} | log_loss={sc_h3_oof['log_loss']:.4f}")
    print(f"  Head 3 Val: contrast={sc_h3_val['contrast']:.4f} | log_loss={sc_h3_val['log_loss']:.4f}")

    # --- Blend Grid Search on OOF ---
    sc_h1_oof = evaluate.score_st3(pairs_train[["painting", "language"]].assign(p_positive=h1_oof), pairs_train)
    max_allowed_loss = sc_h1_oof["log_loss"] + 0.02
    best_weights = (1.0, 0.0, 0.0)
    best_blend_contrast = sc_h1_oof["contrast"]
    best_blend_oof = h1_oof

    for w1_int in range(0, 11):
        for w2_int in range(0, 11 - w1_int):
            w3_int = 10 - w1_int - w2_int
            w1, w2, w3 = w1_int / 10.0, w2_int / 10.0, w3_int / 10.0
            cand = np.clip(w1 * h1_oof + w2 * h2_oof + w3 * h3_oof, 1e-6, 1.0 - 1e-6)
            sc = evaluate.score_st3(pairs_train[["painting", "language"]].assign(p_positive=cand), pairs_train)
            if sc["log_loss"] <= max_allowed_loss and sc["contrast"] > best_blend_contrast:
                best_blend_contrast = sc["contrast"]
                best_weights = (w1, w2, w3)
                best_blend_oof = cand

    w1, w2, w3 = best_weights
    blend_val = np.clip(w1 * h1_val + w2 * h2_val + w3 * h3_val, 1e-6, 1.0 - 1e-6)
    sc_blend_oof = evaluate.score_st3(pairs_train[["painting", "language"]].assign(p_positive=best_blend_oof), pairs_train)
    sc_blend_val = evaluate.score_st3(pairs_val[["painting", "language"]].assign(p_positive=blend_val), pairs_val)
    sc_h1_val = evaluate.score_st3(pairs_val[["painting", "language"]].assign(p_positive=h1_val), pairs_val)

    print(f"\n=== Blend Weights w=(h1={w1:.1f}, h2={w2:.1f}, h3={w3:.1f}) ===")
    print(f"  Head 1 Val: contrast={sc_h1_val['contrast']:.4f} | log_loss={sc_h1_val['log_loss']:.4f}")
    print(f"  Blend  OOF: contrast={sc_blend_oof['contrast']:.4f} | log_loss={sc_blend_oof['log_loss']:.4f}")
    print(f"  Blend  Val: contrast={sc_blend_val['contrast']:.4f} | log_loss={sc_blend_val['log_loss']:.4f}")

    return {
        "best_lam2": best_lam2,
        "weights": best_weights,
        "oof_preds": best_blend_oof,
        "val_preds": blend_val,
        "emo_oof": emo_oof,
        "emo_val": emo_val,
        "h2_oof": h2_oof,
        "h2_val": h2_val,
        "metrics": {
            "head1_oof": sc_h1_oof,
            "head1_val": sc_h1_val,
            "head2_oof": sc_h2_oof,
            "head2_val": sc_h2_val,
            "head3_oof": sc_h3_oof,
            "head3_val": sc_h3_val,
            "blend_oof": sc_blend_oof,
            "blend_val": sc_blend_val,
        },
    }


def main() -> None:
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

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pairs_train = pd.read_parquet(PROCESSED_DIR / "pairs_train.parquet")
    pairs_val = pd.read_parquet(PROCESSED_DIR / "pairs_val.parquet")
    unique_paintings = pd.read_csv(PROCESSED_DIR / "unique_paintings.csv")
    meta_df = load_painting_metadata()

    all_paintings = unique_paintings["painting"].tolist()
    train_paintings = unique_paintings[unique_paintings["split"] == "train"]["painting"].tolist()

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    ohe.fit(meta_df.set_index("painting").loc[train_paintings, ["art_style", "genre"]])

    emb_matrix, loaded_backbones = load_embeddings(all_paintings)
    print(f"Loaded backbones={loaded_backbones}, emb_shape={emb_matrix.shape if emb_matrix is not None else None}")

    X_all = build_feature_matrix(all_paintings, meta_df, ohe, emb_matrix)
    X_by_painting = {p: X_all[i] for i, p in enumerate(all_paintings)}
    languages = sorted(pairs_train["language"].unique().tolist())

    res = run_cv_and_eval(pairs_train, pairs_val, X_by_painting, languages, lam1=args.lam1)

    # Save OOF/Val predictions and 8-emotion auxiliary probabilities for ST2
    oof_out = pairs_train[["painting", "language", "p_positive"]].copy()
    oof_out["st3_p_positive"] = res["oof_preds"]
    oof_out.to_parquet(PROCESSED_DIR / "st3_oof.parquet", index=False)

    val_out = pairs_val[["painting", "language", "p_positive"]].copy()
    val_out["st3_p_positive"] = res["val_preds"]
    val_out.to_parquet(PROCESSED_DIR / "st3_val.parquet", index=False)

    emo_cols = [f"p_{e}" for e in ALL_EMOTIONS]
    emo_oof_df = pd.DataFrame(res["emo_oof"], columns=emo_cols)
    emo_oof_df.insert(0, "language", pairs_train["language"].to_numpy())
    emo_oof_df.insert(0, "painting", pairs_train["painting"].to_numpy())
    emo_oof_df["p_pos_8emo"] = res["h2_oof"]
    emo_oof_df.to_parquet(PROCESSED_DIR / "st3_8emo_oof.parquet", index=False)

    emo_val_df = pd.DataFrame(res["emo_val"], columns=emo_cols)
    emo_val_df.insert(0, "language", pairs_val["language"].to_numpy())
    emo_val_df.insert(0, "painting", pairs_val["painting"].to_numpy())
    emo_val_df["p_pos_8emo"] = res["h2_val"]
    emo_val_df.to_parquet(PROCESSED_DIR / "st3_8emo_val.parquet", index=False)

    # Log to results/ablation_log.jsonl
    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "subtask": "st3",
        "backbones": loaded_backbones,
        "lam1": args.lam1,
        "best_lam2": res["best_lam2"],
        "blend_weights": list(res["weights"]),
        "metrics": res["metrics"],
    }
    with (RESULTS_DIR / "ablation_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry) + "\n")

    if args.make_submission or args.out_zip is not None:
        zip_path = args.out_zip if args.out_zip is not None else SUBMISSIONS_DIR / "st3_dev.zip"
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        st3_test = pd.read_csv(args.test_csv)

        X_tr_vis_f, X_tr_full_f = make_design_matrices(pairs_train, X_by_painting, languages)
        X_te_vis_f, X_te_full_f = make_design_matrices(st3_test, X_by_painting, languages)
        w1, w2, w3 = res["weights"]

        p1_test = fit_two_stage_target(
            X_tr_vis_f, X_tr_full_f, X_te_vis_f, X_te_full_f,
            pairs_train["language"].to_numpy(), st3_test["language"].to_numpy(),
            pairs_train["k_pos"].to_numpy(dtype=np.float64),
            pairs_train["n_annotators"].to_numpy(dtype=np.float64),
            languages, lam1=args.lam1, lam2=res["best_lam2"], maxiter=50,
        )
        if w2 > 0:
            emo_te = np.zeros((len(st3_test), len(ALL_EMOTIONS)), dtype=np.float64)
            for e_i, emo in enumerate(ALL_EMOTIONS):
                emo_te[:, e_i] = fit_two_stage_target(
                    X_tr_vis_f, X_tr_full_f, X_te_vis_f, X_te_full_f,
                    pairs_train["language"].to_numpy(), st3_test["language"].to_numpy(),
                    pairs_train[f"n_{emo}"].to_numpy(dtype=np.float64),
                    pairs_train["n_annotators"].to_numpy(dtype=np.float64),
                    languages, lam1=args.lam1, lam2=res["best_lam2"], maxiter=35,
                )
            p2_test = np.clip(emo_te[:, :4].sum(axis=1) / np.maximum(emo_te.sum(axis=1), 1e-8), 1e-6, 1.0 - 1e-6)
        else:
            p2_test = p1_test

        if w3 > 0:
            r3_test = fit_predict_contrast_head(pairs_train, st3_test, X_by_painting, languages)
            p3_test = anchor_contrast_to_probs(st3_test, p1_test, r3_test)
        else:
            p3_test = p1_test

        sub_df = st3_test[["painting", "language"]].copy()
        sub_df["p_positive"] = np.clip(w1 * p1_test + w2 * p2_test + w3 * p3_test, 1e-6, 1.0 - 1e-6)

        assert list(sub_df.columns) == ["painting", "language", "p_positive"]
        assert len(sub_df) == len(st3_test)
        assert sub_df["p_positive"].isna().sum() == 0
        assert (sub_df["p_positive"] >= 0.0).all() and (sub_df["p_positive"] <= 1.0).all()

        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("predictions.csv", sub_df.to_csv(index=False).encode("utf-8"))
        print(
            f"Wrote {zip_path} | rows={len(sub_df)} | NaNs={sub_df['p_positive'].isna().sum()} "
            f"| range=[{sub_df['p_positive'].min():.4f}, {sub_df['p_positive'].max():.4f}]"
        )


if __name__ == "__main__":
    main()
