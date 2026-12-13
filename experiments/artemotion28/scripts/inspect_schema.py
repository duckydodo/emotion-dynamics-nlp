import json
from pathlib import Path
import pandas as pd

RAW_DIR = Path("experiments/artemotion28/data/raw")
SAMPLE_DIR = Path("experiments/artemotion28/data/sample")

POS_EMOTIONS = {"amusement", "awe", "contentment", "excitement"}
NEG_EMOTIONS = {"anger", "disgust", "fear", "sadness"}


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    ann_path = RAW_DIR / "annotations" / "artelingo28_train_val.csv"
    if not ann_path.exists():
        raise FileNotFoundError(
            f"Missing {ann_path}. Clone artemotion-28 repo into {RAW_DIR} first."
        )

    df = pd.read_csv(ann_path)
    print("=== RAW ANNOTATIONS SCHEMA ===")
    print("Shape:", df.shape)
    print("Columns & Dtypes:\n", df.dtypes)
    print("\nMissing values:\n", df.isna().sum())
    print("\nUnique emotions:", df["emotion"].value_counts(dropna=False).to_dict())

    if "split" in df.columns:
        print("\nSplit distribution:\n", df["split"].value_counts())
        # Verify zero painting leakage across splits
        overlap = set(df[df["split"] == "train"]["painting"]) & set(
            df[df["split"] == "val"]["painting"]
        )
        print("Train/Val painting overlap (must be 0):", len(overlap))

    # Filter to binary valence emotions
    df["emotion_clean"] = df["emotion"].str.strip().str.lower()
    valid = df[df["emotion_clean"].isin(POS_EMOTIONS | NEG_EMOTIONS)].copy()
    valid["is_pos"] = valid["emotion_clean"].isin(POS_EMOTIONS).astype(int)

    # Aggregate to (painting, language) level
    grouped = valid.groupby(["split", "painting", "language"], as_index=False).agg(
        n_annotators=("is_pos", "count"), k_pos=("is_pos", "sum")
    )
    grouped["p_positive"] = grouped["k_pos"] / grouped["n_annotators"]
    eligible = grouped[grouped["n_annotators"] >= 5]

    print("\n=== ELIGIBLE (>=5 ANNOTATORS) SUMMARY ===")
    for split_name, sub in eligible.groupby("split"):
        print(
            f"Split={split_name}: {len(sub)} (painting, lang) pairs | "
            f"{sub['painting'].nunique()} paintings | "
            f"{sub['language'].nunique()} languages | "
            f"mean p_pos={sub['p_positive'].mean():.3f}"
        )

    # Inspect dev phase test inputs if present
    for sub_file in ["phase_inputs/dev/st2_test.csv", "phase_inputs/dev/st3_test.csv"]:
        p = RAW_DIR / sub_file
        if p.exists():
            sub_df = pd.read_csv(p)
            print(f"\n=== {sub_file} ===")
            print("Shape:", sub_df.shape, "| Columns:", list(sub_df.columns))
            print(sub_df.head(2).to_dict(orient="records"))
            sub_df.head(20).to_csv(SAMPLE_DIR / p.name, index=False)

    # Save tiny tracked sample for offline schema reference
    df.head(30).to_csv(SAMPLE_DIR / "annotations_sample.csv", index=False)
    schema_meta = {
        "raw_columns": list(df.columns),
        "languages": sorted(eligible["language"].unique().tolist()),
        "eligible_train_pairs": int((eligible["split"] == "train").sum()),
        "eligible_val_pairs": int((eligible["split"] == "val").sum()),
    }
    (SAMPLE_DIR / "schema_summary.json").write_text(json.dumps(schema_meta, indent=2))
    print(f"\nSaved sample slices and schema_summary.json to {SAMPLE_DIR}")


if __name__ == "__main__":
    main()
