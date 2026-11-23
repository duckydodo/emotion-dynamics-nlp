#!/usr/bin/env python3
"""
Ingest Kaggle V2 experiment results and synchronize the V2 Ablation Ledger.

Workflow:
1. Ingest Kaggle bundles (v2_stage1_results_bundle.zip, v2_stage2_results_bundle.zip,
   v2_stage3_results_bundle.zip) into outputs/experiments/v2/stage1/, stage2/, stage3/.
2. Parse summaries, comparisons, and prediction outputs.
3. Upsert Cohort A (N=2,328) metrics into outputs/experiments/v2/v2_ablation_ledger.csv.
4. Generate publication-grade figure outputs/figures/v2_ablation_progression.png.
5. Print clean Markdown ablation table to stdout.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple, Union
import zipfile

import numpy as np
import pandas as pd

# Headless matplotlib configuration
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Import repository evaluation harness
from src.evaluation.cohort_a import (

    DEFAULT_LEDGER_PATH,
    LEDGER_COLUMNS,
    append_to_v2_ledger,
    init_v2_ledger,
)


CANONICAL_MODEL_SPECS: Dict[str, Dict[str, str]] = {
    "Standalone_DeBERTa_LoRA": {
        "experiment_id": "v2_s1_deberta_standalone",
        "stage": "v2_stage1",
        "model_architecture": "DeBERTa-v3-large (LoRA)",
        "modalities": "text",
        "notes": "Stage 1 Standalone DeBERTa-v3-large LoRA on Cohort A",
    },
    "V2_S1_DeBERTa_DialogueRNN": {
        "experiment_id": "v2_s1_deberta_dialoguernn",
        "stage": "v2_stage1",
        "model_architecture": "DialogueRNN",
        "modalities": "text",
        "notes": "Stage 1 DeBERTa-v3-large LoRA + DialogueRNN on Cohort A",
    },
    "V2_S1_DeBERTa_DialogueGCN": {
        "experiment_id": "v2_s1_deberta_dialoguegcn",
        "stage": "v2_stage1",
        "model_architecture": "DialogueGCN",
        "modalities": "text",
        "notes": "Stage 1 DeBERTa-v3-large LoRA + DialogueGCN on Cohort A",
    },
    "V2_S2A_Trimodal_DialogueRNN": {
        "experiment_id": "v2_s2a_trimodal_dialoguernn",
        "stage": "v2_stage2a",
        "model_architecture": "DialogueRNN",
        "modalities": "text+audio+video",
        "notes": "Stage 2A DistilBERT + WavLM + Active-Speaker Face CLIP on Cohort A",
    },
    "V2_S2A_Trimodal_DialogueGCN": {
        "experiment_id": "v2_s2a_trimodal_dialoguegcn",
        "stage": "v2_stage2a",
        "model_architecture": "DialogueGCN",
        "modalities": "text+audio+video",
        "notes": "Stage 2A DistilBERT + WavLM + Active-Speaker Face CLIP on Cohort A",
    },
    "V2_S2B_Trimodal_DialogueRNN": {
        "experiment_id": "v2_s2b_trimodal_dialoguernn",
        "stage": "v2_stage2b",
        "model_architecture": "DialogueRNN",
        "modalities": "text+audio+video",
        "notes": "Stage 2B Cumulative DeBERTa-v3-L + WavLM + Face CLIP on Cohort A",
    },
    "V2_S2B_Trimodal_DialogueGCN": {
        "experiment_id": "v2_s2b_trimodal_dialoguegcn",
        "stage": "v2_stage2b",
        "model_architecture": "DialogueGCN",
        "modalities": "text+audio+video",
        "notes": "Stage 2B Cumulative DeBERTa-v3-L + WavLM + Face CLIP on Cohort A",
    },
    "V2_S3_CrossModal_DialogueRNN": {
        "experiment_id": "v2_s3_crossmodal_dialoguernn",
        "stage": "v2_stage3",
        "model_architecture": "DialogueRNN",
        "modalities": "text+audio+video",
        "notes": "Stage 3 Token-to-Frame Cross-Modal Attention DialogueRNN on Cohort A",
    },
    "V2_S3_CrossModal_DialogueGCN": {
        "experiment_id": "v2_s3_crossmodal_dialoguegcn",
        "stage": "v2_stage3",
        "model_architecture": "DialogueGCN",
        "modalities": "text+audio+video",
        "notes": "Stage 3 Token-to-Frame Cross-Modal Attention DialogueGCN on Cohort A",
    },
}


def parse_args(args_list: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest Kaggle V2 results and synchronize the V2 Ablation Ledger."
    )
    home_dir = Path.home()
    default_s1 = home_dir / "Downloads" / "v2_stage1_results_bundle.zip"
    default_s2 = home_dir / "Downloads" / "v2_stage2_results_bundle.zip"
    default_s3 = home_dir / "Downloads" / "v2_stage3_results_bundle.zip"

    parser.add_argument(
        "--stage1",
        type=str,
        default=str(default_s1),
        help=f"Path to Stage 1 zip bundle (default: {default_s1})",
    )
    parser.add_argument(
        "--stage2",
        type=str,
        default=str(default_s2),
        help=f"Path to Stage 2 zip bundle (default: {default_s2})",
    )
    parser.add_argument(
        "--stage3",
        type=str,
        default=str(default_s3),
        help=f"Path to Stage 3 zip bundle (default: {default_s3})",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/experiments/v2",
        help="Root directory for V2 experiments (default: outputs/experiments/v2)",
    )
    parser.add_argument(
        "--ledger-path",
        type=str,
        default=DEFAULT_LEDGER_PATH,
        help=f"Path to V2 ablation ledger CSV (default: {DEFAULT_LEDGER_PATH})",
    )
    parser.add_argument(
        "--figure-path",
        type=str,
        default="outputs/figures/v2_ablation_progression.png",
        help="Path for progression figure (default: outputs/figures/v2_ablation_progression.png)",
    )
    parser.add_argument(
        "--extract-weights",
        action="store_true",
        default=False,
        help="Extract .pt and .npz weight/feature files if present in the bundle (default: False)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        default=False,
        help="Skip figure generation (default: False)",
    )
    return parser.parse_args(args_list)


def extract_stage_bundle(
    zip_path: Union[str, Path],
    target_dir: Union[str, Path],
    extract_weights: bool = False,
) -> List[Path]:
    """
    Extract a result zip bundle into target_dir, optionally skipping heavy weights.
    """
    zpath = Path(zip_path)
    tdir = Path(target_dir)

    if not zpath.exists():
        return []

    tdir.mkdir(parents=True, exist_ok=True)
    extracted_files: List[Path] = []

    print(f"\n[INGEST] Extracting bundle '{zpath.name}' -> {tdir}...")
    with zipfile.ZipFile(zpath, "r") as zf:
        for member in zf.infolist():
            filename = member.filename
            is_weight = filename.endswith((".pt", ".pth", ".bin", ".safetensors", ".npz"))
            if is_weight and not extract_weights:
                print(f"  [SKIP] Skipping large weight/cache file: {filename}")
                continue

            extracted_path = zf.extract(member, path=tdir)
            extracted_files.append(Path(extracted_path))
            print(f"  [OK] Extracted: {filename}")

    return extracted_files


def infer_model_specs(model_name: str, stage_fallback: str) -> Dict[str, str]:
    """Infer experiment_id, stage, model_architecture, and modalities for unmapped models."""
    if model_name in CANONICAL_MODEL_SPECS:
        return CANONICAL_MODEL_SPECS[model_name]

    lower = model_name.lower()
    if "rnn" in lower:
        arch = "DialogueRNN"
    elif "gcn" in lower:
        arch = "DialogueGCN"
    elif "deberta" in lower:
        arch = "DeBERTa-v3-large (LoRA)"
    else:
        arch = model_name

    if "s1" in lower or "stage1" in lower:
        stage = "v2_stage1"
        modalities = "text"
    elif "s2a" in lower or "stage2a" in lower:
        stage = "v2_stage2a"
        modalities = "text+audio+video"
    elif "s2b" in lower or "stage2b" in lower:
        stage = "v2_stage2b"
        modalities = "text+audio+video"
    elif "s3" in lower or "stage3" in lower:
        stage = "v2_stage3"
        modalities = "text+audio+video"
    else:
        stage = stage_fallback
        modalities = "text+audio+video" if "trimodal" in lower or "crossmodal" in lower else "text"

    exp_id = lower.replace("-", "_").replace(" ", "_")
    if not exp_id.startswith("v2_"):
        exp_id = f"v2_{exp_id}"

    return {
        "experiment_id": exp_id,
        "stage": stage,
        "model_architecture": arch,
        "modalities": modalities,
        "notes": f"{stage.upper()} {arch} on Cohort A",
    }


def parse_metric_float(val: Any, default: float = 0.0) -> float:
    """Parse float from numerical value or string percentage (e.g. '60.95%')."""
    if val is None:
        return default
    if isinstance(val, (int, float, np.floating)):
        return float(val)
    if isinstance(val, str):
        clean = val.replace("%", "").strip()
        try:
            num = float(clean)
            if "%" in val:
                num = num / 100.0
            return num
        except ValueError:
            return default
    return default


def parse_recovered_count(val: Any, default: int = 0) -> int:
    """Parse recovered count from int or formatted string (e.g. '120 / 737')."""
    if val is None:
        return default
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, str):
        match = re.search(r"(\d+)", val)
        if match:
            return int(match.group(1))
    return default


def parse_stage_directory(stage_dir: Union[str, Path], stage_name: str) -> List[Dict[str, Any]]:
    """
    Parse model metrics from a stage directory containing summary JSON or comparison CSV.
    """
    sdir = Path(stage_dir)
    if not sdir.exists():
        return []

    rows: List[Dict[str, Any]] = []

    # Priority 1: Summary JSON (contains complete per_class_f1 dict)
    summary_files = list(sdir.glob("*summary*.json"))
    if summary_files:
        summary_path = summary_files[0]
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            models_dict = data.get("models", {})
            for m_name, m_info in models_dict.items():
                specs = infer_model_specs(m_name, stage_name)
                acc = parse_metric_float(m_info.get("accuracy", m_info.get("cohort_a_accuracy")))
                mf1 = parse_metric_float(m_info.get("macro_f1", m_info.get("cohort_a_macro_f1")))
                wf1 = parse_metric_float(m_info.get("weighted_f1", m_info.get("cohort_a_weighted_f1")))
                rec = parse_recovered_count(
                    m_info.get("recovered_universal_errors", m_info.get("universal_errors_recovered"))
                )

                per_class = m_info.get("per_class_f1", {})
                fear_f1 = parse_metric_float(per_class.get("fear"))
                disgust_f1 = parse_metric_float(per_class.get("disgust"))

                rows.append({
                    "experiment_id": specs["experiment_id"],
                    "stage": specs["stage"],
                    "model_architecture": specs["model_architecture"],
                    "modalities": specs["modalities"],
                    "accuracy": acc,
                    "macro_f1": mf1,
                    "weighted_f1": wf1,
                    "universal_errors_recovered": rec,
                    "fear_f1": fear_f1,
                    "disgust_f1": disgust_f1,
                    "notes": specs["notes"],
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
            return rows
        except Exception as e:
            print(f"  [WARN] Failed parsing {summary_path.name}: {e}. Falling back to CSV.")

    # Priority 2: Comparison CSV
    comparison_files = list(sdir.glob("*comparison*.csv"))
    if comparison_files:
        csv_path = comparison_files[0]
        try:
            df = pd.read_csv(csv_path)
            for _, r in df.iterrows():
                m_name = str(r.get("Model", r.get("model", "")))
                if not m_name:
                    continue
                specs = infer_model_specs(m_name, stage_name)
                acc = parse_metric_float(r.get("Accuracy", r.get("accuracy", r.get("CohortA_Accuracy"))))
                mf1 = parse_metric_float(r.get("Macro F1", r.get("macro_f1", r.get("CohortA_Macro_F1"))))
                wf1 = parse_metric_float(r.get("Weighted F1", r.get("weighted_f1", r.get("CohortA_Weighted_F1"))))
                rec = parse_recovered_count(
                    r.get("Recovered Universal Errors", r.get("universal_errors_recovered", r.get("recovered_universal_errors")))
                )
                fear_f1 = parse_metric_float(r.get("Fear F1", r.get("fear_f1")))
                disgust_f1 = parse_metric_float(r.get("Disgust F1", r.get("disgust_f1")))

                rows.append({
                    "experiment_id": specs["experiment_id"],
                    "stage": specs["stage"],
                    "model_architecture": specs["model_architecture"],
                    "modalities": specs["modalities"],
                    "accuracy": acc,
                    "macro_f1": mf1,
                    "weighted_f1": wf1,
                    "universal_errors_recovered": rec,
                    "fear_f1": fear_f1,
                    "disgust_f1": disgust_f1,
                    "notes": specs["notes"],
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
            return rows
        except Exception as e:
            print(f"  [WARN] Failed parsing {csv_path.name}: {e}.")

    return rows


def generate_progression_figure(
    df: pd.DataFrame,
    figure_path: Union[str, Path],
) -> Path:
    """
    Generate a 3-panel publication-grade figure comparing V1 baselines and V2 stages:
      1. Macro F1 (%) progression across stages.
      2. Universal Text Errors Recovered (out of 737).
      3. Minority Class F1 (Fear & Disgust %).
    """
    fig_path = Path(figure_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)

    # Order stages logically
    stage_order = [
        "v1_baseline",
        "v2_stage1",
        "v2_stage2a",
        "v2_stage2b",
        "v2_stage3",
    ]
    stage_labels = {
        "v1_baseline": "V1 Baseline",
        "v2_stage1": "Stage 1\n(DeBERTa-v3-L)",
        "v2_stage2a": "Stage 2A\n(Face CLIP)",
        "v2_stage2b": "Stage 2B\n(Cumulative)",
        "v2_stage3": "Stage 3\n(Cross-Attn)",
    }

    # Filter to known stages present in DataFrame
    present_stages = [s for s in stage_order if s in df["stage"].values]
    if not present_stages:
        present_stages = list(df["stage"].unique())

    # Build plotting dataframe
    records = []
    for s in present_stages:
        s_df = df[df["stage"] == s]
        for _, r in s_df.iterrows():
            records.append({
                "stage": s,
                "stage_label": stage_labels.get(s, s),
                "model_architecture": r.get("model_architecture", "Model"),
                "experiment_id": r.get("experiment_id", ""),
                "macro_f1": float(r.get("macro_f1", 0.0)) * 100.0,
                "accuracy": float(r.get("accuracy", 0.0)) * 100.0,
                "weighted_f1": float(r.get("weighted_f1", 0.0)) * 100.0,
                "universal_errors_recovered": int(r.get("universal_errors_recovered", 0)),
                "fear_f1": float(r.get("fear_f1", 0.0)) * 100.0,
                "disgust_f1": float(r.get("disgust_f1", 0.0)) * 100.0,
            })

    plot_df = pd.DataFrame(records)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=300)
    plt.subplots_adjust(wspace=0.28)

    # Architecture color palette
    color_gcn = "#1f78b4"  # deep blue
    color_rnn = "#e66101"  # warm orange
    color_stand = "#33a02c" # emerald green

    def get_color(arch: str) -> str:
        if "GCN" in arch:
            return color_gcn
        if "RNN" in arch:
            return color_rnn
        return color_stand

    # -------------------------------------------------------------------------
    # Panel 1: Macro F1 Progression
    # -------------------------------------------------------------------------
    ax1 = axes[0]
    ax1.set_title("Cohort A Macro F1 (%) Progression", fontsize=12, fontweight="bold", pad=12)
    ax1.grid(True, linestyle="--", alpha=0.5, axis="y")

    # Aggregate by stage & architecture
    x_positions = {s: i for i, s in enumerate(present_stages)}
    for arch, marker, offset in [("DialogueGCN", "o", -0.15), ("DialogueRNN", "s", 0.15)]:
        sub = plot_df[plot_df["model_architecture"] == arch]
        if not sub.empty:
            xs = [x_positions[s] + offset for s in sub["stage"]]
            ys = sub["macro_f1"].values
            ax1.plot(xs, ys, marker=marker, markersize=8, linewidth=2, color=get_color(arch), label=arch, alpha=0.9)
            for x, y in zip(xs, ys):
                ax1.annotate(
                    f"{y:.2f}%",
                    (x, y),
                    textcoords="offset points",
                    xytext=(0, 8),
                    ha="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color=get_color(arch),
                )

    ax1.set_xticks(range(len(present_stages)))
    ax1.set_xticklabels([stage_labels.get(s, s) for s in present_stages], fontsize=9)
    ax1.set_ylabel("Macro F1 (%)", fontsize=10, fontweight="bold")
    ax1.set_ylim(bottom=max(35.0, plot_df["macro_f1"].min() - 4.0), top=min(100.0, plot_df["macro_f1"].max() + 5.0))
    ax1.legend(loc="lower right", framealpha=0.9, fontsize=9)

    # -------------------------------------------------------------------------
    # Panel 2: Universal Text Errors Recovered
    # -------------------------------------------------------------------------
    ax2 = axes[1]
    ax2.set_title("Universal Errors Recovered (out of 737)", fontsize=12, fontweight="bold", pad=12)
    ax2.grid(True, linestyle="--", alpha=0.5, axis="y")

    bar_width = 0.35
    for i, s in enumerate(present_stages):
        sub = plot_df[plot_df["stage"] == s]
        gcn_row = sub[sub["model_architecture"] == "DialogueGCN"]
        rnn_row = sub[sub["model_architecture"] == "DialogueRNN"]

        v_gcn = gcn_row["universal_errors_recovered"].values[0] if not gcn_row.empty else 0
        v_rnn = rnn_row["universal_errors_recovered"].values[0] if not rnn_row.empty else 0

        bar1 = ax2.bar(i - bar_width / 2, v_gcn, width=bar_width, color=color_gcn, alpha=0.85, label="DialogueGCN" if i == 0 else "")
        bar2 = ax2.bar(i + bar_width / 2, v_rnn, width=bar_width, color=color_rnn, alpha=0.85, label="DialogueRNN" if i == 0 else "")

        if v_gcn > 0:
            pct_gcn = v_gcn / 737 * 100.0
            ax2.annotate(f"{v_gcn}\n({pct_gcn:.1f}%)", (i - bar_width / 2, v_gcn), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7.5, fontweight="bold")
        if v_rnn > 0:
            pct_rnn = v_rnn / 737 * 100.0
            ax2.annotate(f"{v_rnn}\n({pct_rnn:.1f}%)", (i + bar_width / 2, v_rnn), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7.5, fontweight="bold")

    ax2.set_xticks(range(len(present_stages)))
    ax2.set_xticklabels([stage_labels.get(s, s) for s in present_stages], fontsize=9)
    ax2.set_ylabel("Recovered Turns (Count & %)", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, max(50, plot_df["universal_errors_recovered"].max() * 1.35))
    ax2.legend(loc="upper left", framealpha=0.9, fontsize=9)

    # -------------------------------------------------------------------------
    # Panel 3: Minority Class F1 (Fear & Disgust)
    # -------------------------------------------------------------------------
    ax3 = axes[2]
    ax3.set_title("Minority Emotion F1 (Fear & Disgust %)", fontsize=12, fontweight="bold", pad=12)
    ax3.grid(True, linestyle="--", alpha=0.5, axis="y")

    fear_color = "#7570b3"     # purple
    disgust_color = "#1b9e77"  # teal

    # Average or peak across architectures per stage
    stage_fear = [plot_df[plot_df["stage"] == s]["fear_f1"].max() for s in present_stages]
    stage_disgust = [plot_df[plot_df["stage"] == s]["disgust_f1"].max() for s in present_stages]

    xs = range(len(present_stages))
    ax3.plot(xs, stage_fear, marker="^", markersize=8, linewidth=2, color=fear_color, label="Fear F1 (Peak)", alpha=0.9)
    ax3.plot(xs, stage_disgust, marker="v", markersize=8, linewidth=2, color=disgust_color, label="Disgust F1 (Peak)", alpha=0.9)

    for x, yf, yd in zip(xs, stage_fear, stage_disgust):
        ax3.annotate(f"{yf:.1f}%", (x, yf), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, fontweight="bold", color=fear_color)
        ax3.annotate(f"{yd:.1f}%", (x, yd), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=8, fontweight="bold", color=disgust_color)

    ax3.set_xticks(range(len(present_stages)))
    ax3.set_xticklabels([stage_labels.get(s, s) for s in present_stages], fontsize=9)
    ax3.set_ylabel("Class F1 Score (%)", fontsize=10, fontweight="bold")
    ax3.set_ylim(0, max(40.0, max(stage_fear + stage_disgust) + 10.0))
    ax3.legend(loc="upper left", framealpha=0.9, fontsize=9)

    fig.suptitle(
        "V1 Baseline vs. V2 Multimodal Ablation Progression on Canonical Cohort A (N=2,328)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[OK] Progression figure saved: {fig_path}")
    return fig_path


def format_markdown_table(df: pd.DataFrame) -> str:
    """Format the V2 ablation ledger as a clean GitHub-flavored markdown table."""
    headers = [
        "Stage",
        "Experiment ID",
        "Architecture",
        "Modalities",
        "Accuracy",
        "Macro F1",
        "Weighted F1",
        "Universal Errors Recovered",
        "Fear F1",
        "Disgust F1",
    ]
    alignments = [":---", ":---", ":---", ":---", ":---:", ":---:", ":---:", ":---:", ":---:", ":---:"]

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(alignments) + " |",
    ]

    for _, r in df.iterrows():
        stage = str(r.get("stage", ""))
        exp_id = str(r.get("experiment_id", ""))
        arch = str(r.get("model_architecture", ""))
        mods = str(r.get("modalities", ""))

        acc = float(r.get("accuracy", 0.0)) * 100.0
        mf1 = float(r.get("macro_f1", 0.0)) * 100.0
        wf1 = float(r.get("weighted_f1", 0.0)) * 100.0
        rec = int(r.get("universal_errors_recovered", 0))
        rec_pct = rec / 737 * 100.0
        fear = float(r.get("fear_f1", 0.0)) * 100.0
        disgust = float(r.get("disgust_f1", 0.0)) * 100.0

        rec_str = f"{rec} / 737 ({rec_pct:.1f}%)" if rec > 0 else "0 / 737"

        row = [
            f"`{stage}`",
            f"`{exp_id}`",
            arch,
            mods,
            f"{acc:.2f}%",
            f"**{mf1:.2f}%**" if mf1 >= 43.5 else f"{mf1:.2f}%",
            f"{wf1:.2f}%",
            rec_str,
            f"{fear:.2f}%",
            f"{disgust:.2f}%",
        ]
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def run_ingestion(
    stage1_zip: Optional[Union[str, Path]] = None,
    stage2_zip: Optional[Union[str, Path]] = None,
    stage3_zip: Optional[Union[str, Path]] = None,
    output_dir: Union[str, Path] = "outputs/experiments/v2",
    ledger_path: Union[str, Path] = DEFAULT_LEDGER_PATH,
    figure_path: Union[str, Path] = "outputs/figures/v2_ablation_progression.png",
    extract_weights: bool = False,
    no_plot: bool = False,
) -> Tuple[pd.DataFrame, Optional[Path]]:
    """
    Core ingestion routine.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    l_path = Path(ledger_path)

    # Initialize ledger if not present
    ledger_df = init_v2_ledger(l_path, overwrite=False)

    stages_config = [
        ("v2_stage1", stage1_zip, out_dir / "stage1"),
        ("v2_stage2", stage2_zip, out_dir / "stage2"),
        ("v2_stage3", stage3_zip, out_dir / "stage3"),
    ]

    total_ingested = 0

    for stage_name, zip_p, stage_target_dir in stages_config:
        if zip_p is None:
            continue
        p = Path(zip_p)
        if not p.exists():
            print(f"[INFO] {stage_name} bundle not found at {p}. Skipping gracefully.")
            # Check if extracted dir already exists from prior run
            if stage_target_dir.exists():
                print(f"       Found pre-extracted directory at {stage_target_dir}. Ingesting...")
                stage_rows = parse_stage_directory(stage_target_dir, stage_name)
                for row in stage_rows:
                    ledger_df = append_to_v2_ledger(row, ledger_path=l_path)
                    total_ingested += 1
            continue

        extract_stage_bundle(p, stage_target_dir, extract_weights=extract_weights)
        stage_rows = parse_stage_directory(stage_target_dir, stage_name)
        for row in stage_rows:
            ledger_df = append_to_v2_ledger(row, ledger_path=l_path)
            total_ingested += 1

    print(f"\n[OK] Upserted {total_ingested} model records into {l_path}.")

    fig_out: Optional[Path] = None
    if not no_plot:
        fig_out = generate_progression_figure(ledger_df, figure_path)

    table_md = format_markdown_table(ledger_df)
    print("\n" + "=" * 80)
    print("V2 EMPIRICAL ABLATION LEDGER (COHORT A, N=2,328)")
    print("=" * 80)
    print(table_md)
    print("=" * 80 + "\n")

    return ledger_df, fig_out


def main() -> None:
    args = parse_args()
    run_ingestion(
        stage1_zip=args.stage1,
        stage2_zip=args.stage2,
        stage3_zip=args.stage3,
        output_dir=args.output_dir,
        ledger_path=args.ledger_path,
        figure_path=args.figure_path,
        extract_weights=args.extract_weights,
        no_plot=args.no_plot,
    )


if __name__ == "__main__":
    main()
