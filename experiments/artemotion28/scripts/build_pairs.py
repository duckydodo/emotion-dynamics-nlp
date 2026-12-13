#!/usr/bin/env python3
"""Build aggregated (painting, language) pair tables (with 8-emotion counts),
ST2 training triples, and the deduplicated painting index for single-pass GPU extraction.
"""

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"

POS_EMOTIONS = {"amusement", "awe", "contentment", "excitement"}
NEG_EMOTIONS = {"anger", "disgust", "fear", "sadness"}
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
MIN_ANNOTATORS = 5


def build_st2_triples(pairs_df: pd.DataFrame) -> pd.DataFrame:
    """Create all ordered (source_language != target_language) triples within
    each painting, mirroring st2_test.csv plus gold target counts.
    """
    src = pairs_df[["painting", "language", "p_positive"]].rename(
        columns={"language": "source_language", "p_positive": "source_p_positive"}
    )
    tgt = pairs_df[
        ["painting", "language", "p_positive", "k_pos", "n_annotators"]
    ].rename(
        columns={
            "language": "target_language",
            "p_positive": "target_p_positive",
            "k_pos": "target_k_pos",
            "n_annotators": "target_n_annotators",
        }
    )
    triples = src.merge(tgt, on="painting", how="inner")
    triples = triples[triples["source_language"] != triples["target_language"]].copy()
    triples = triples.sort_values(
        ["painting", "source_language", "target_language"]
    ).reset_index(drop=True)
    return triples


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ann_path = RAW_DIR / "annotations" / "artelingo28_train_val.csv"
    if not ann_path.exists():
        raise FileNotFoundError(f"Missing {ann_path}")

    df = pd.read_csv(ann_path)
    df["painting"] = df["painting"].astype(str).str.strip()
    df["language"] = (
        df["language"]
        .astype(str)
        .str.strip()
        .replace({"arabic": "Arabic", "chinese": "Chinese", "english": "English"})
    )
    df["art_style"] = df["art_style"].astype(str).str.strip()
    df["image_name"] = df["image_name"].astype(str).str.strip()
    df["split"] = df["split"].astype(str).str.strip()
    df["emotion_clean"] = df["emotion"].astype(str).str.strip().str.lower()

    # Deduplicated painting list across all raw annotations
    unique_paintings = (
        df.groupby("painting", as_index=False)
        .agg(split=("split", "first"), image_rel_path=("image_name", "first"))
        .sort_values(["split", "painting"])
        .reset_index(drop=True)
    )
    img_dir = RAW_DIR / "images"
    missing_imgs = [
        p
        for p in unique_paintings["image_rel_path"]
        if not (img_dir / p).is_file()
    ]
    if missing_imgs:
        raise FileNotFoundError(
            f"Missing {len(missing_imgs)} images under {img_dir}, e.g. {missing_imgs[:3]}"
        )
    unique_paintings.to_csv(PROCESSED_DIR / "unique_paintings.csv", index=False)

    # Binary valence + 8-emotion indicator columns
    valid = df[df["emotion_clean"].isin(POS_EMOTIONS | NEG_EMOTIONS)].copy()
    valid["is_pos"] = valid["emotion_clean"].isin(POS_EMOTIONS).astype(int)
    for emo in ALL_EMOTIONS:
        valid[f"n_{emo}"] = (valid["emotion_clean"] == emo).astype(int)

    agg_dict: dict[str, tuple[str, str]] = {
        "n_annotators": ("is_pos", "count"),
        "k_pos": ("is_pos", "sum"),
    }
    for emo in ALL_EMOTIONS:
        agg_dict[f"n_{emo}"] = (f"n_{emo}", "sum")

    grouped = valid.groupby(
        ["split", "painting", "art_style", "image_name", "language"], as_index=False
    ).agg(**agg_dict)
    grouped["p_positive"] = grouped["k_pos"] / grouped["n_annotators"]

    eligible = grouped[grouped["n_annotators"] >= MIN_ANNOTATORS].copy()
    pairs_train = (
        eligible[eligible["split"] == "train"]
        .sort_values(["painting", "language"])
        .reset_index(drop=True)
    )
    pairs_val = (
        eligible[eligible["split"] == "val"]
        .sort_values(["painting", "language"])
        .reset_index(drop=True)
    )

    pairs_train.to_parquet(PROCESSED_DIR / "pairs_train.parquet", index=False)
    pairs_val.to_parquet(PROCESSED_DIR / "pairs_val.parquet", index=False)

    st2_train_triples = build_st2_triples(pairs_train)
    st2_train_triples.to_parquet(
        PROCESSED_DIR / "st2_train_triples.parquet", index=False
    )

    print(
        f"unique_paintings.csv: {len(unique_paintings)} rows "
        f"(train={(unique_paintings['split'] == 'train').sum()}, "
        f"val={(unique_paintings['split'] == 'val').sum()})"
    )
    print(f"pairs_train.parquet: {len(pairs_train)} rows, cols={list(pairs_train.columns)}")
    print(f"pairs_val.parquet: {len(pairs_val)} rows")
    print(f"st2_train_triples.parquet: {len(st2_train_triples)} rows")


if __name__ == "__main__":
    main()
