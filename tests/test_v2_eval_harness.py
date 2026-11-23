"""
Unit tests for the Shared Cohort A Evaluation and V2 Ledger Harness.

Covers:
  1. Cohort A filtering (initial turn dropping, gap dropping, contiguity validation).
  2. Universal error recovery tracking and RecoveredErrors int/unpacking semantics.
  3. Metric calculations across all 7 Ekman classes with int/string normalization.
  4. Idempotent ledger initialization and upsert behavior.
"""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.evaluation.cohort_a import (
    EMOTIONS,
    COHORT_A_N_TURNS,
    UNIVERSAL_ERROR_COUNT,
    RecoveredErrors,
    append_to_v2_ledger,
    compute_cohort_a_metrics,
    filter_cohort_a_indices,
    get_cohort_a_mask,
    get_v1_baseline_rows,
    init_v2_ledger,
    load_canonical_universal_error_mask,
)


class TestCohortAFiltering(unittest.TestCase):
    """Test conversational context filtering to Canonical Cohort A."""

    def test_filter_cohort_a_drops_initial_and_gaps(self):
        """
        Verify that filter_cohort_a_indices:
          - Drops dialogue-initial turns (t=0)
          - Drops non-contiguous turns (e.g. u_t != u_{t-1} + 1)
          - Keeps strictly contiguous turns where valid t-1 context exists.
        """
        # Dialogue 10: [0, 1, 2, 4, 5] -> indices 0, 1, 2, 3, 4
        #  - turn 0 (utt 0): initial -> dropped
        #  - turn 1 (utt 1): 1 == 0 + 1 -> KEPT (idx 1)
        #  - turn 2 (utt 2): 2 == 1 + 1 -> KEPT (idx 2)
        #  - turn 3 (utt 4): 4 != 2 + 1 -> gap -> dropped
        #  - turn 4 (utt 5): 5 == 4 + 1 -> KEPT (idx 4)
        # Dialogue 11: [0, 2] -> indices 5, 6
        #  - turn 5 (utt 0): initial -> dropped
        #  - turn 6 (utt 2): 2 != 0 + 1 -> gap -> dropped
        # Dialogue 12: [1, 2, 3] -> indices 7, 8, 9 (starts at utt 1)
        #  - turn 7 (utt 1): initial -> dropped
        #  - turn 8 (utt 2): 2 == 1 + 1 -> KEPT (idx 8)
        #  - turn 9 (utt 3): 3 == 2 + 1 -> KEPT (idx 9)
        dialogue_ids = [10, 10, 10, 10, 10, 11, 11, 12, 12, 12]
        utterance_ids = [0, 1, 2, 4, 5, 0, 2, 1, 2, 3]

        indices = filter_cohort_a_indices(dialogue_ids, utterance_ids)
        expected = np.array([1, 2, 4, 8, 9])
        np.testing.assert_array_equal(indices, expected)

        mask = get_cohort_a_mask(dialogue_ids, utterance_ids)
        expected_mask = np.zeros(10, dtype=bool)
        expected_mask[expected] = True
        np.testing.assert_array_equal(mask, expected_mask)

    def test_real_meld_cohort_a_turn_count(self):
        """Verify on real MELD test CSV that Cohort A has exactly 2,328 turns."""
        test_csv = Path("data/raw/meld/test_sent_emo.csv")
        if not test_csv.exists():
            self.skipTest("MELD test CSV not found.")

        df = pd.read_csv(test_csv)
        indices = filter_cohort_a_indices(df["Dialogue_ID"], df["Utterance_ID"])
        self.assertEqual(len(indices), COHORT_A_N_TURNS)
        self.assertEqual(len(indices), 2328)


class TestUniversalErrorRecovery(unittest.TestCase):
    """Test universal error tracking and RecoveredErrors data structure."""

    def test_recovered_errors_int_and_unpacking(self):
        """Test that RecoveredErrors behaves as int and unpacks cleanly."""
        turns = [(1, 2), (3, 4), (5, 6)]
        rec = RecoveredErrors(3, turns)

        # Behaves as int
        self.assertEqual(rec, 3)
        self.assertEqual(int(rec), 3)
        self.assertTrue(isinstance(rec, int))
        self.assertEqual(f"{rec}", "3")
        self.assertEqual(rec + 2, 5)

        # Unpacking
        count, unpacked_turns = rec
        self.assertEqual(count, 3)
        self.assertEqual(unpacked_turns, turns)

        # Direct attribute access
        self.assertEqual(rec.count, 3)
        self.assertEqual(rec.turns, turns)

    def test_recovery_on_synthetic_fixture(self):
        """Verify universal error recovery count on synthetic predictions."""
        # 6 turns
        y_true = ["anger", "joy", "fear", "neutral", "surprise", "disgust"]
        y_pred = ["anger", "neutral", "fear", "neutral", "sadness", "disgust"]
        d_ids = [1, 1, 1, 2, 2, 2]
        u_ids = [1, 2, 3, 1, 2, 3]

        # Mask: turns 0, 2, 4, 5 are universal errors
        # idx 0: anger == anger -> recovered
        # idx 2: fear == fear   -> recovered
        # idx 4: sadness != surprise -> not recovered
        # idx 5: disgust == disgust -> recovered
        # Expected recovered: 3
        err_mask = [True, False, True, False, True, True]

        metrics = compute_cohort_a_metrics(
            y_true=y_true,
            y_pred=y_pred,
            dialogue_ids=d_ids,
            utterance_ids=u_ids,
            universal_error_mask=err_mask,
            require_full_cohort=False,
            filter_cohort=False,
        )

        self.assertEqual(metrics["n_turns"], 6)
        self.assertEqual(metrics["universal_errors_recovered"], 3)
        self.assertEqual(metrics["recovered_turn_ids"], [(1, 1), (1, 3), (2, 3)])
        self.assertEqual(metrics["universal_errors_recovered_count"], 3)

    def test_recovery_with_turn_pair_set(self):
        """Verify universal_error_mask passed as a set of (dialogue_id, utterance_id)."""
        y_true = ["joy", "fear", "anger"]
        y_pred = ["joy", "fear", "neutral"]
        d_ids = [5, 5, 5]
        u_ids = [1, 2, 3]

        err_set = {(5, 1), (5, 3)}

        metrics = compute_cohort_a_metrics(
            y_true=y_true,
            y_pred=y_pred,
            dialogue_ids=d_ids,
            utterance_ids=u_ids,
            universal_error_mask=err_set,
            require_full_cohort=False,
            filter_cohort=False,
        )

        self.assertEqual(metrics["universal_errors_recovered"], 1)
        self.assertEqual(metrics["recovered_turn_ids"], [(5, 1)])

    def test_canonical_universal_error_mask_count(self):
        """Verify canonical universal error mask yields exactly 737 errors."""
        bundle_dir = Path("kaggle_upload_bundle")
        if not (bundle_dir / "distilbert_test_predictions.csv").exists():
            self.skipTest("kaggle_upload_bundle not available.")

        mask = load_canonical_universal_error_mask(bundle_dir=bundle_dir)
        self.assertEqual(len(mask), COHORT_A_N_TURNS)
        self.assertEqual(int(mask.sum()), UNIVERSAL_ERROR_COUNT)
        self.assertEqual(int(mask.sum()), 737)


class TestCohortAMetricsCalculations(unittest.TestCase):
    """Test metric computation across 7 Ekman classes and label normalization."""

    def test_metric_keys_and_per_class_f1(self):
        """Verify all 7 Ekman emotions are present in per_class_f1."""
        y_true = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
        y_pred = ["anger", "neutral", "fear", "joy", "neutral", "sadness", "surprise"]

        metrics = compute_cohort_a_metrics(
            y_true,
            y_pred,
            require_full_cohort=False,
            filter_cohort=False,
        )

        self.assertIn("accuracy", metrics)
        self.assertIn("macro_f1", metrics)
        self.assertIn("weighted_f1", metrics)
        self.assertIn("per_class_f1", metrics)

        per_class = metrics["per_class_f1"]
        self.assertEqual(set(per_class.keys()), set(EMOTIONS))
        self.assertEqual(per_class["anger"], 1.0)
        self.assertEqual(per_class["fear"], 1.0)
        self.assertEqual(per_class["disgust"], 0.0)

    def test_integer_label_support(self):
        """Verify integer labels map correctly to canonical Ekman emotions."""
        # 0=anger, 1=disgust, 2=fear, 3=joy, 4=neutral, 5=sadness, 6=surprise
        y_true_int = [0, 1, 2, 3, 4, 5, 6]
        y_pred_int = [0, 1, 2, 3, 4, 5, 6]

        metrics = compute_cohort_a_metrics(
            y_true_int,
            y_pred_int,
            require_full_cohort=False,
            filter_cohort=False,
        )

        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["macro_f1"], 1.0)
        self.assertEqual(metrics["per_class_f1"]["joy"], 1.0)

    def test_enforce_full_cohort_size_assertion(self):
        """Verify that require_full_cohort=True raises AssertionError when N != 2328."""
        y_true = ["joy"] * 10
        y_pred = ["joy"] * 10
        with self.assertRaises(AssertionError):
            compute_cohort_a_metrics(y_true, y_pred, require_full_cohort=True)


class TestV2LedgerOperations(unittest.TestCase):
    """Test V2 ledger initialization, seed rows, and idempotent upserts."""

    def test_init_ledger_seeds_three_v1_baselines(self):
        """Verify initialization seeds v1_text_gcn, v1_bimodal_rnn, v1_trimodal_gcn."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "v2_ledger.csv"
            df = init_v2_ledger(ledger_path)

            self.assertEqual(len(df), 3)
            exp_ids = list(df["experiment_id"])
            self.assertEqual(exp_ids, ["v1_text_gcn", "v1_bimodal_rnn", "v1_trimodal_gcn"])

            # Verify exact baseline metrics
            row_gcn = df[df["experiment_id"] == "v1_text_gcn"].iloc[0]
            self.assertAlmostEqual(row_gcn["accuracy"], 0.6091065, places=4)
            self.assertAlmostEqual(row_gcn["macro_f1"], 0.4384798, places=4)
            self.assertEqual(int(row_gcn["universal_errors_recovered"]), 0)

            row_rnn = df[df["experiment_id"] == "v1_bimodal_rnn"].iloc[0]
            self.assertAlmostEqual(row_rnn["accuracy"], 0.6095360, places=4)
            self.assertAlmostEqual(row_rnn["macro_f1"], 0.4358972, places=4)
            self.assertEqual(int(row_rnn["universal_errors_recovered"]), 28)

            row_tri = df[df["experiment_id"] == "v1_trimodal_gcn"].iloc[0]
            self.assertAlmostEqual(row_tri["accuracy"], 0.5992268, places=4)
            self.assertAlmostEqual(row_tri["macro_f1"], 0.4294281, places=4)
            self.assertEqual(int(row_tri["universal_errors_recovered"]), 24)

    def test_idempotent_upsert(self):
        """Verify appending an existing experiment_id updates in-place without duplicating."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "v2_ledger.csv"
            init_v2_ledger(ledger_path)

            # Insert new experiment
            new_exp = {
                "experiment_id": "v2_stage1_dense_fusion",
                "stage": "stage1_multimodal",
                "model_architecture": "DialogueGCN_Dense",
                "modalities": "text+audio+video",
                "accuracy": 0.6120,
                "macro_f1": 0.4410,
                "weighted_f1": 0.6050,
                "universal_errors_recovered": 35,
                "fear_f1": 0.2200,
                "disgust_f1": 0.2450,
                "notes": "Stage 1 dense fusion candidate",
            }
            df = append_to_v2_ledger(new_exp, ledger_path=ledger_path)
            self.assertEqual(len(df), 4)
            row = df[df["experiment_id"] == "v2_stage1_dense_fusion"].iloc[0]
            self.assertAlmostEqual(row["accuracy"], 0.6120)

            # Upsert updated run with same experiment_id
            updated_exp = {
                "experiment_id": "v2_stage1_dense_fusion",
                "stage": "stage1_multimodal",
                "model_architecture": "DialogueGCN_Dense",
                "modalities": "text+audio+video",
                "accuracy": 0.6185,
                "macro_f1": 0.4465,
                "weighted_f1": 0.6110,
                "universal_errors_recovered": 42,
                "fear_f1": 0.2350,
                "disgust_f1": 0.2550,
                "notes": "Stage 1 dense fusion candidate (re-trained)",
            }
            df_updated = append_to_v2_ledger(updated_exp, ledger_path=ledger_path)

            # Row count MUST still be 4
            self.assertEqual(len(df_updated), 4)
            updated_row = df_updated[df_updated["experiment_id"] == "v2_stage1_dense_fusion"].iloc[0]
            self.assertAlmostEqual(updated_row["accuracy"], 0.6185)
            self.assertEqual(int(updated_row["universal_errors_recovered"]), 42)
            self.assertEqual(updated_row["notes"], "Stage 1 dense fusion candidate (re-trained)")

    def test_auto_extraction_of_fear_and_disgust(self):
        """Verify fear_f1 and disgust_f1 are extracted from compute_cohort_a_metrics result."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "v2_ledger.csv"
            metrics = {
                "experiment_id": "v2_stage2_test",
                "stage": "stage2_dynamics",
                "model_architecture": "Temporal_Dynamics",
                "modalities": "text+audio",
                "accuracy": 0.6200,
                "macro_f1": 0.4450,
                "weighted_f1": 0.6100,
                "per_class_f1": {
                    "anger": 0.46,
                    "disgust": 0.25,
                    "fear": 0.22,
                    "joy": 0.55,
                    "neutral": 0.77,
                    "sadness": 0.35,
                    "surprise": 0.52,
                },
                "universal_errors_recovered": RecoveredErrors(30, [(1, 2)]),
            }
            df = append_to_v2_ledger(metrics, ledger_path=ledger_path)
            row = df[df["experiment_id"] == "v2_stage2_test"].iloc[0]
            self.assertAlmostEqual(row["fear_f1"], 0.22)
            self.assertAlmostEqual(row["disgust_f1"], 0.25)
            self.assertEqual(int(row["universal_errors_recovered"]), 30)


if __name__ == "__main__":
    unittest.main()
