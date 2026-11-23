"""
Unit tests for Kaggle V2 result bundle ingestion and ledger synchronization.

Verifies:
1. Extraction of mock Stage 1, Stage 2, and Stage 3 result zip bundles.
2. Weight file filtering (large .pt / .npz files are skipped by default).
3. Upsertion into the unified V2 ablation ledger (v2_ablation_ledger.csv).
4. Graceful handling of missing bundles.
5. Generation of publication-grade progression figure (v2_ablation_progression.png).
6. End-to-end CLI execution via subprocess.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd

from scripts.ingest_v2_results import (
    extract_stage_bundle,
    parse_stage_directory,
    run_ingestion,
)
from src.evaluation.cohort_a import (
    COHORT_A_N_TURNS,
    UNIVERSAL_ERROR_COUNT,
    get_v1_baseline_rows,
    init_v2_ledger,
)


class TestV2IngestionPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="v2_ingest_test_")
        self.temp_path = Path(self.temp_dir)

        self.bundle_dir = self.temp_path / "bundles"
        self.bundle_dir.mkdir(parents=True, exist_ok=True)

        self.output_dir = self.temp_path / "experiments_v2"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.ledger_path = self.output_dir / "v2_ablation_ledger.csv"
        self.figure_path = self.temp_path / "figures" / "v2_ablation_progression.png"

        # Initialize test ledger with 3 verified V1 rows
        init_v2_ledger(self.ledger_path, overwrite=True)

        # Create synthetic bundles
        self.stage1_zip = self._create_mock_stage1_bundle()
        self.stage2_zip = self._create_mock_stage2_bundle()
        self.stage3_zip = self._create_mock_stage3_bundle()

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_mock_stage1_bundle(self) -> Path:
        zip_path = self.bundle_dir / "v2_stage1_results_bundle.zip"
        summary_data = {
            "cohort_a_total_turns": COHORT_A_N_TURNS,
            "universal_text_errors": UNIVERSAL_ERROR_COUNT,
            "models": {
                "Standalone_DeBERTa_LoRA": {
                    "accuracy": 0.625,
                    "macro_f1": 0.450,
                    "weighted_f1": 0.615,
                    "recovered_universal_errors": 60,
                    "per_class_f1": {
                        "anger": 0.50,
                        "disgust": 0.28,
                        "fear": 0.25,
                        "joy": 0.60,
                        "neutral": 0.72,
                        "sadness": 0.42,
                        "surprise": 0.55,
                    },
                },
                "V2_S1_DeBERTa_DialogueRNN": {
                    "accuracy": 0.632,
                    "macro_f1": 0.462,
                    "weighted_f1": 0.624,
                    "recovered_universal_errors": 85,
                    "per_class_f1": {
                        "anger": 0.52,
                        "disgust": 0.30,
                        "fear": 0.28,
                        "joy": 0.62,
                        "neutral": 0.73,
                        "sadness": 0.44,
                        "surprise": 0.57,
                    },
                },
                "V2_S1_DeBERTa_DialogueGCN": {
                    "accuracy": 0.638,
                    "macro_f1": 0.468,
                    "weighted_f1": 0.629,
                    "recovered_universal_errors": 92,
                    "per_class_f1": {
                        "anger": 0.54,
                        "disgust": 0.32,
                        "fear": 0.29,
                        "joy": 0.63,
                        "neutral": 0.74,
                        "sadness": 0.45,
                        "surprise": 0.58,
                    },
                },
            },
        }

        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("v2_stage1_summary.json", json.dumps(summary_data, indent=2))
            zf.writestr("v2_stage1_comparison.csv", "Model,Accuracy,Macro F1\nTest,0.6,0.4\n")
            zf.writestr("v2_stage1_confusion_matrices.png", b"\x89PNG\r\n\x1a\nfakeimage")
            # Include dummy weight file to test weight filtering
            zf.writestr("deberta_lora_weights.pt", b"DUMMY_PT_WEIGHTS")

        return zip_path

    def _create_mock_stage2_bundle(self) -> Path:
        zip_path = self.bundle_dir / "v2_stage2_results_bundle.zip"
        summary_data = {
            "cohort_a_total_turns": COHORT_A_N_TURNS,
            "universal_text_errors": UNIVERSAL_ERROR_COUNT,
            "models": {
                "V2_S2A_Trimodal_DialogueRNN": {
                    "accuracy": 0.635,
                    "macro_f1": 0.458,
                    "weighted_f1": 0.625,
                    "recovered_universal_errors": 78,
                    "per_class_f1": {
                        "anger": 0.51,
                        "disgust": 0.31,
                        "fear": 0.27,
                        "joy": 0.61,
                        "neutral": 0.72,
                        "sadness": 0.43,
                        "surprise": 0.56,
                    },
                },
                "V2_S2A_Trimodal_DialogueGCN": {
                    "accuracy": 0.641,
                    "macro_f1": 0.465,
                    "weighted_f1": 0.631,
                    "recovered_universal_errors": 88,
                    "per_class_f1": {
                        "anger": 0.53,
                        "disgust": 0.33,
                        "fear": 0.30,
                        "joy": 0.62,
                        "neutral": 0.73,
                        "sadness": 0.44,
                        "surprise": 0.57,
                    },
                },
                "V2_S2B_Trimodal_DialogueRNN": {
                    "accuracy": 0.648,
                    "macro_f1": 0.475,
                    "weighted_f1": 0.638,
                    "recovered_universal_errors": 110,
                    "per_class_f1": {
                        "anger": 0.55,
                        "disgust": 0.34,
                        "fear": 0.31,
                        "joy": 0.64,
                        "neutral": 0.74,
                        "sadness": 0.46,
                        "surprise": 0.59,
                    },
                },
                "V2_S2B_Trimodal_DialogueGCN": {
                    "accuracy": 0.655,
                    "macro_f1": 0.482,
                    "weighted_f1": 0.645,
                    "recovered_universal_errors": 124,
                    "per_class_f1": {
                        "anger": 0.57,
                        "disgust": 0.36,
                        "fear": 0.33,
                        "joy": 0.65,
                        "neutral": 0.75,
                        "sadness": 0.47,
                        "surprise": 0.60,
                    },
                },
            },
        }

        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("v2_stage2_summary.json", json.dumps(summary_data, indent=2))
            zf.writestr("v2_stage2_comparison.csv", "Model,Accuracy,Macro F1\nTest2,0.64,0.46\n")
            zf.writestr("v2_stage2_confusion_matrices.png", b"\x89PNG\r\n\x1a\nfakeimage")
            zf.writestr("s2_checkpoint.pt", b"DUMMY_PT_WEIGHTS")

        return zip_path

    def _create_mock_stage3_bundle(self) -> Path:
        zip_path = self.bundle_dir / "v2_stage3_results_bundle.zip"
        summary_data = {
            "cohort_a_total_turns": COHORT_A_N_TURNS,
            "universal_text_errors": UNIVERSAL_ERROR_COUNT,
            "models": {
                "V2_S3_CrossModal_DialogueRNN": {
                    "accuracy": 0.658,
                    "macro_f1": 0.485,
                    "weighted_f1": 0.649,
                    "recovered_universal_errors": 135,
                    "per_class_f1": {
                        "anger": 0.58,
                        "disgust": 0.37,
                        "fear": 0.34,
                        "joy": 0.66,
                        "neutral": 0.75,
                        "sadness": 0.48,
                        "surprise": 0.61,
                    },
                },
                "V2_S3_CrossModal_DialogueGCN": {
                    "accuracy": 0.665,
                    "macro_f1": 0.495,
                    "weighted_f1": 0.658,
                    "recovered_universal_errors": 152,
                    "per_class_f1": {
                        "anger": 0.60,
                        "disgust": 0.39,
                        "fear": 0.36,
                        "joy": 0.67,
                        "neutral": 0.76,
                        "sadness": 0.49,
                        "surprise": 0.62,
                    },
                },
            },
        }

        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("v2_stage3_summary.json", json.dumps(summary_data, indent=2))
            zf.writestr("v2_stage3_comparison.csv", "Model,Accuracy,Macro F1\nTest3,0.66,0.49\n")
            zf.writestr("v2_stage3_sarcasm_cross_attention_heatmaps.png", b"\x89PNG\r\n\x1a\nfakeimage")
            zf.writestr("v2_stage3_recovered_sarcasm_cases.json", json.dumps([{"turn": 1}], indent=2))
            zf.writestr("s3_checkpoint.pt", b"DUMMY_PT_WEIGHTS")

        return zip_path

    def test_weight_file_filtering_during_extraction(self) -> None:
        """Verify that .pt weight files are skipped when extract_weights=False."""
        stage1_out = self.output_dir / "stage1"
        extracted = extract_stage_bundle(self.stage1_zip, stage1_out, extract_weights=False)

        extracted_names = [p.name for p in extracted]
        self.assertIn("v2_stage1_summary.json", extracted_names)
        self.assertIn("v2_stage1_confusion_matrices.png", extracted_names)
        self.assertNotIn("deberta_lora_weights.pt", extracted_names)
        self.assertFalse((stage1_out / "deberta_lora_weights.pt").exists())

    def test_end_to_end_ingestion_and_ledger_upsert(self) -> None:
        """Run full ingestion and verify that all 12 models are present with accurate metrics."""
        df_ledger, fig_path = run_ingestion(
            stage1_zip=self.stage1_zip,
            stage2_zip=self.stage2_zip,
            stage3_zip=self.stage3_zip,
            output_dir=self.output_dir,
            ledger_path=self.ledger_path,
            figure_path=self.figure_path,
            extract_weights=False,
            no_plot=False,
        )

        self.assertIsNotNone(df_ledger)
        self.assertTrue(self.ledger_path.exists())

        # Check total rows: 3 V1 baselines + 3 Stage 1 + 4 Stage 2 + 2 Stage 3 = 12
        self.assertEqual(len(df_ledger), 12)

        # Verify key expected experiment IDs
        exp_ids = list(df_ledger["experiment_id"].values)
        expected_ids = [
            "v1_text_gcn",
            "v1_bimodal_rnn",
            "v1_trimodal_gcn",
            "v2_s1_deberta_standalone",
            "v2_s1_deberta_dialoguernn",
            "v2_s1_deberta_dialoguegcn",
            "v2_s2a_trimodal_dialoguernn",
            "v2_s2a_trimodal_dialoguegcn",
            "v2_s2b_trimodal_dialoguernn",
            "v2_s2b_trimodal_dialoguegcn",
            "v2_s3_crossmodal_dialoguernn",
            "v2_s3_crossmodal_dialoguegcn",
        ]
        for exp in expected_ids:
            self.assertIn(exp, exp_ids)

        # Check Stage 3 GCN metrics
        s3_gcn = df_ledger[df_ledger["experiment_id"] == "v2_s3_crossmodal_dialoguegcn"].iloc[0]
        self.assertAlmostEqual(float(s3_gcn["macro_f1"]), 0.495, places=3)
        self.assertAlmostEqual(float(s3_gcn["accuracy"]), 0.665, places=3)
        self.assertEqual(int(s3_gcn["universal_errors_recovered"]), 152)
        self.assertAlmostEqual(float(s3_gcn["fear_f1"]), 0.36, places=2)
        self.assertAlmostEqual(float(s3_gcn["disgust_f1"]), 0.39, places=2)

        # Check progression figure generation
        self.assertTrue(fig_path.exists())
        self.assertTrue(fig_path.stat().st_size > 10000, "Figure file should be non-empty (>10 KB)")

    def test_graceful_missing_bundle_handling(self) -> None:
        """Verify that missing zip paths do not crash ingestion."""
        non_existent_zip = self.temp_path / "does_not_exist.zip"
        df_ledger, fig_path = run_ingestion(
            stage1_zip=non_existent_zip,
            stage2_zip=None,
            stage3_zip=None,
            output_dir=self.output_dir,
            ledger_path=self.ledger_path,
            figure_path=self.figure_path,
            extract_weights=False,
            no_plot=False,
        )
        self.assertEqual(len(df_ledger), 3)  # Only V1 baselines
        self.assertTrue(fig_path.exists())

    def test_csv_fallback_parsing(self) -> None:
        """Verify fallback parsing from comparison CSV when summary JSON is missing."""
        mock_stage_dir = self.temp_path / "mock_stage_csv_only"
        mock_stage_dir.mkdir(parents=True, exist_ok=True)

        csv_content = (
            "Model,Cohort,Accuracy,Macro F1,Weighted F1,Fear F1,Disgust F1,Recovered Universal Errors\n"
            "V2_S1_DeBERTa_DialogueRNN,Cohort A,63.2%,46.2%,62.4%,28.0%,30.0%,85 / 737\n"
        )
        (mock_stage_dir / "v2_stage1_comparison.csv").write_text(csv_content)

        parsed_rows = parse_stage_directory(mock_stage_dir, "v2_stage1")
        self.assertEqual(len(parsed_rows), 1)
        row = parsed_rows[0]
        self.assertEqual(row["experiment_id"], "v2_s1_deberta_dialoguernn")
        self.assertAlmostEqual(row["macro_f1"], 0.462, places=3)
        self.assertAlmostEqual(row["accuracy"], 0.632, places=3)
        self.assertEqual(row["universal_errors_recovered"], 85)
        self.assertAlmostEqual(row["fear_f1"], 0.28, places=2)

    def test_cli_execution(self) -> None:
        """Verify CLI execution via subprocess."""
        cmd = [
            sys.executable,
            "scripts/ingest_v2_results.py",
            "--stage1", str(self.stage1_zip),
            "--stage2", str(self.stage2_zip),
            "--stage3", str(self.stage3_zip),
            "--output-dir", str(self.output_dir),
            "--ledger-path", str(self.ledger_path),
            "--figure-path", str(self.figure_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"CLI failed with stderr:\n{res.stderr}")
        self.assertIn("V2 EMPIRICAL ABLATION LEDGER", res.stdout)
        self.assertIn("v2_s3_crossmodal_dialoguegcn", res.stdout)
        self.assertTrue(self.figure_path.exists())


if __name__ == "__main__":
    unittest.main()
