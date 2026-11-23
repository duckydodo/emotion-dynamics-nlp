"""
Shared Cohort A Evaluation and V2 Ablation Ledger Harness.

This module provides a unified, audited Cohort A evaluation framework for
MELD conversational emotion recognition. It ensures exact evaluation consistency
across all experiments (Stages 1-3), prevents metric drift, and standardizes
the 737 universal text error recovery tracking.
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

# Canonical 7 Ekman emotions used across the entire repository
EMOTIONS: List[str] = [
    "anger",
    "disgust",
    "fear",
    "joy",
    "neutral",
    "sadness",
    "surprise",
]
LABEL_TO_ID: Dict[str, int] = {e: i for i, e in enumerate(EMOTIONS)}
ID_TO_LABEL: Dict[int, str] = {i: e for i, e in enumerate(EMOTIONS)}

COHORT_A_N_TURNS: int = 2328
UNIVERSAL_ERROR_COUNT: int = 737
DEFAULT_LEDGER_PATH: str = "outputs/experiments/v2/v2_ablation_ledger.csv"

LEDGER_COLUMNS: List[str] = [
    "experiment_id",
    "stage",
    "model_architecture",
    "modalities",
    "accuracy",
    "macro_f1",
    "weighted_f1",
    "universal_errors_recovered",
    "fear_f1",
    "disgust_f1",
    "notes",
    "timestamp",
]

# Verified V1 Baseline rows for ledger initialization
V1_BASELINE_ROWS: List[Dict[str, Any]] = [
    {
        "experiment_id": "v1_text_gcn",
        "stage": "v1_baseline",
        "model_architecture": "DialogueGCN",
        "modalities": "text",
        "accuracy": 0.6091065292096219,
        "macro_f1": 0.43847987041563463,
        "weighted_f1": 0.6009180731592823,
        "universal_errors_recovered": 0,
        "fear_f1": 0.225,
        "disgust_f1": 0.23636363636363636,
        "notes": "Verified V1 Text-Only DialogueGCN baseline on Cohort A",
        "timestamp": "2026-11-10T19:49:00+00:00",
    },
    {
        "experiment_id": "v1_bimodal_rnn",
        "stage": "v1_baseline",
        "model_architecture": "DialogueRNN",
        "modalities": "text+audio",
        "accuracy": 0.6095360824742269,
        "macro_f1": 0.43589728740347067,
        "weighted_f1": 0.6034150463034297,
        "universal_errors_recovered": 28,
        "fear_f1": 0.1978021978021978,
        "disgust_f1": 0.23529411764705882,
        "notes": "Verified V1 Bimodal DialogueRNN on Cohort A",
        "timestamp": "2026-11-21T02:12:00+00:00",
    },
    {
        "experiment_id": "v1_trimodal_gcn",
        "stage": "v1_baseline",
        "model_architecture": "DialogueGCN",
        "modalities": "text+audio+video",
        "accuracy": 0.5992268041237113,
        "macro_f1": 0.4294281268007562,
        "weighted_f1": 0.5965085325157568,
        "universal_errors_recovered": 24,
        "fear_f1": 0.20224719101123595,
        "disgust_f1": 0.23880597014925373,
        "notes": "Verified V1 Trimodal DialogueGCN on Cohort A",
        "timestamp": "2026-11-21T02:12:00+00:00",
    },
]


class RecoveredErrors(int):
    """
    Integer subclass representing the count of recovered universal errors,
    which also carries the list of (dialogue_id, utterance_id) pairs and
    can be unpacked as `count, turns = recovered`.
    """

    turns: List[Tuple[int, int]]
    count: int

    def __new__(cls, count: int, turns: Optional[Iterable[Tuple[int, int]]] = None) -> "RecoveredErrors":
        obj = super().__new__(cls, int(count))
        obj.count = int(count)
        obj.turns = list(turns or [])
        return obj

    def __iter__(self):
        return iter((self.count, self.turns))

    def __str__(self) -> str:
        return str(self.count)

    def __repr__(self) -> str:
        return f"RecoveredErrors({self.count}, turns={len(self.turns)})"


def filter_cohort_a_indices(
    dialogue_ids: Sequence[Union[int, str]],
    utterance_ids: Sequence[Union[int, str]],
) -> np.ndarray:
    """
    Identify turn indices belonging to Canonical Cohort A.

    Cohort A inclusion rules:
      1. Turn is preceded by at least one conversational turn in the same dialogue
         (drops dialogue-initial turns, e.g. t = 0).
      2. The preceding conversational turn is strictly contiguous (u_t == u_{t-1} + 1)
         (drops non-contiguous utterance jumps / gaps).

    Parameters
    ----------
    dialogue_ids : Sequence
        Sequence of dialogue IDs.
    utterance_ids : Sequence
        Sequence of utterance IDs.

    Returns
    -------
    np.ndarray
        1D array of integer indices in the original sequence that satisfy Cohort A.
    """
    d_arr = np.asarray(dialogue_ids)
    u_arr = np.asarray(utterance_ids, dtype=int)

    cohort_indices: List[int] = []

    # Preserve dialogue order as encountered
    seen_dialogues = set()
    unique_dialogues = []
    for d in d_arr:
        if d not in seen_dialogues:
            seen_dialogues.add(d)
            unique_dialogues.append(d)

    for d in unique_dialogues:
        orig_indices = np.where(d_arr == d)[0]
        # Sort by utterance_id to guarantee sequential ordering
        sorted_order = np.argsort(u_arr[orig_indices])
        sorted_indices = orig_indices[sorted_order]
        sorted_utts = u_arr[sorted_indices]

        for t in range(1, len(sorted_utts)):
            if sorted_utts[t] == sorted_utts[t - 1] + 1:
                cohort_indices.append(int(sorted_indices[t]))

    return np.array(cohort_indices, dtype=int)


def get_cohort_a_mask(
    dialogue_ids: Sequence[Union[int, str]],
    utterance_ids: Sequence[Union[int, str]],
) -> np.ndarray:
    """
    Construct a boolean mask over the input turns indicating Cohort A membership.
    """
    indices = filter_cohort_a_indices(dialogue_ids, utterance_ids)
    mask = np.zeros(len(dialogue_ids), dtype=bool)
    mask[indices] = True
    return mask


def load_canonical_universal_error_mask(
    bundle_dir: Union[str, Path] = "kaggle_upload_bundle",
    cohort_a_pairs: Optional[Sequence[Tuple[int, int]]] = None,
) -> np.ndarray:
    """
    Derive the exact 737 universal text error boolean mask on Cohort A.

    Parameters
    ----------
    bundle_dir : str or Path
        Directory containing distilbert, dialoguernn, and dialoguegcn prediction CSVs.
    cohort_a_pairs : Sequence[Tuple[int, int]], optional
        Ordered list of 2,328 (dialogue_id, utterance_id) pairs for Cohort A.
        If None, loaded from data/raw/meld/test_sent_emo.csv.

    Returns
    -------
    np.ndarray
        Boolean array of length 2,328 where True marks a universal error turn.
    """
    bundle_path = Path(bundle_dir)
    db_csv = bundle_path / "distilbert_test_predictions.csv"
    rnn_csv = bundle_path / "dialoguernn_unweighted_test_predictions.csv"
    gcn_csv = bundle_path / "dialoguegcn_test_predictions.csv"

    if not (db_csv.exists() and rnn_csv.exists() and gcn_csv.exists()):
        raise FileNotFoundError(
            f"Missing required prediction CSVs in {bundle_path}. "
            "Ensure distilbert, dialoguernn_unweighted, and dialoguegcn CSVs exist."
        )

    df_db = pd.read_csv(db_csv)
    df_rnn = pd.read_csv(rnn_csv)
    df_gcn = pd.read_csv(gcn_csv)

    db_map = dict(
        zip(
            zip(df_db["dialogue_id"].astype(int), df_db["utterance_id"].astype(int)),
            df_db["predicted_emotion"].str.lower(),
        )
    )
    rnn_map = dict(
        zip(
            zip(df_rnn["dialogue_id"].astype(int), df_rnn["utterance_id"].astype(int)),
            df_rnn["pred_emotion"].str.lower(),
        )
    )
    gcn_map = dict(
        zip(
            zip(df_gcn["dialogue_id"].astype(int), df_gcn["utterance_id"].astype(int)),
            df_gcn["pred_emotion"].str.lower(),
        )
    )
    gold_map = dict(
        zip(
            zip(df_db["dialogue_id"].astype(int), df_db["utterance_id"].astype(int)),
            df_db["true_emotion"].str.lower(),
        )
    )

    if cohort_a_pairs is None:
        raw_test_csv = Path("data/raw/meld/test_sent_emo.csv")
        if not raw_test_csv.exists():
            raise FileNotFoundError("MELD test CSV not found at data/raw/meld/test_sent_emo.csv")
        test_df = pd.read_csv(raw_test_csv)
        indices = filter_cohort_a_indices(test_df["Dialogue_ID"], test_df["Utterance_ID"])
        cohort_a_pairs = [
            (int(test_df["Dialogue_ID"].iloc[i]), int(test_df["Utterance_ID"].iloc[i]))
            for i in indices
        ]

    assert len(cohort_a_pairs) == COHORT_A_N_TURNS, (
        f"Expected {COHORT_A_N_TURNS} Cohort A pairs, got {len(cohort_a_pairs)}"
    )

    mask = np.zeros(len(cohort_a_pairs), dtype=bool)
    for idx, pair in enumerate(cohort_a_pairs):
        g = gold_map.get(pair)
        pdb = db_map.get(pair)
        prnn = rnn_map.get(pair)
        pgcn = gcn_map.get(pair)

        all_wrong = (pdb != g) and (prnn != g) and (pgcn != g)
        all_disagree = all_wrong and (pdb != prnn) and (pdb != pgcn) and (prnn != pgcn)
        if all_wrong and not all_disagree:
            mask[idx] = True

    assert int(mask.sum()) == UNIVERSAL_ERROR_COUNT, (
        f"Expected {UNIVERSAL_ERROR_COUNT} universal errors, got {int(mask.sum())}"
    )
    return mask


def _normalize_labels(labels: Sequence[Any]) -> List[str]:
    """
    Normalize labels (which may be string emotion names or integer class IDs)
    into lowercase emotion string names.
    """
    normalized = []
    for item in labels:
        if isinstance(item, (int, np.integer)):
            if item < 0 or item >= len(EMOTIONS):
                raise ValueError(f"Integer label {item} out of range [0, {len(EMOTIONS) - 1}]")
            normalized.append(ID_TO_LABEL[int(item)])
        elif isinstance(item, str):
            clean = item.strip().lower()
            if clean not in LABEL_TO_ID:
                raise ValueError(f"Unknown emotion label '{item}'. Valid: {EMOTIONS}")
            normalized.append(clean)
        else:
            raise TypeError(f"Unsupported label type: {type(item)}")
    return normalized


def compute_cohort_a_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    dialogue_ids: Optional[Sequence[Union[int, str]]] = None,
    utterance_ids: Optional[Sequence[Union[int, str]]] = None,
    universal_error_mask: Optional[Union[Sequence[bool], Set[Tuple[int, int]], Sequence[Tuple[int, int]]]] = None,
    require_full_cohort: Optional[bool] = None,
    filter_cohort: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Compute standardized Cohort A metrics and universal text error recovery counts.

    Parameters
    ----------
    y_true : Sequence
        Ground-truth labels (strings or integers).
    y_pred : Sequence
        Predicted labels (strings or integers).
    dialogue_ids : Sequence, optional
        Dialogue IDs corresponding to each turn.
    utterance_ids : Sequence, optional
        Utterance IDs corresponding to each turn.
    universal_error_mask : Sequence[bool] or Set/List of (d_id, u_id), optional
        Boolean mask of universal error turns, or collection of error (dialogue_id, utterance_id) pairs.
    require_full_cohort : bool, optional
        If True, enforces that the evaluated set contains exactly 2,328 turns.
        If None (default), enforces 2,328 turns whenever len(y_true) >= 2000 or
        dialogue_ids length >= 2000.
    filter_cohort : bool, optional
        If True, applies filter_cohort_a_indices to dialogue_ids and utterance_ids.
        If None (default), auto-applies filtering if len(y_true) == 2610 (full MELD test set).

    Returns
    -------
    dict
        Dictionary containing:
        - n_turns: int (2328 for full Cohort A)
        - accuracy: float
        - macro_f1: float
        - weighted_f1: float
        - per_class_f1: dict mapping all 7 Ekman emotions to float F1
        - universal_errors_recovered: RecoveredErrors (int subclass with .count and .turns)
        - recovered_turn_ids: list of (dialogue_id, utterance_id) pairs
        - universal_errors_recovered_turns: list of (dialogue_id, utterance_id) pairs
        - universal_errors_recovered_count: int
    """
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_true)} vs len(y_pred)={len(y_pred)}")

    # Auto-detect filtering requirement
    should_filter = (
        filter_cohort is True
        or (filter_cohort is None and len(y_true) == 2610)
    )

    norm_y_true = _normalize_labels(y_true)
    norm_y_pred = _normalize_labels(y_pred)

    d_arr = np.asarray(dialogue_ids) if dialogue_ids is not None else None
    u_arr = np.asarray(utterance_ids) if utterance_ids is not None else None

    if should_filter:
        if d_arr is None or u_arr is None:
            raise ValueError("dialogue_ids and utterance_ids are required to filter Cohort A turns.")
        indices = filter_cohort_a_indices(d_arr, u_arr)
        norm_y_true = [norm_y_true[i] for i in indices]
        norm_y_pred = [norm_y_pred[i] for i in indices]
        d_arr = d_arr[indices]
        u_arr = u_arr[indices]
        if universal_error_mask is not None and len(universal_error_mask) == len(y_true):
            universal_error_mask = np.asarray(universal_error_mask)[indices]

    n_turns = len(norm_y_true)

    # Check whether full cohort size assertion applies
    enforce_cohort_size = (
        require_full_cohort is True
        or (
            require_full_cohort is None
            and (n_turns >= 2000 or (dialogue_ids is not None and len(dialogue_ids) >= 2000))
        )
    )
    if enforce_cohort_size:
        assert n_turns == COHORT_A_N_TURNS, (
            f"Expected {COHORT_A_N_TURNS} Cohort A turns for full MELD evaluation, got {n_turns}"
        )

    acc = float(accuracy_score(norm_y_true, norm_y_pred))
    macro_f1 = float(f1_score(norm_y_true, norm_y_pred, average="macro", labels=EMOTIONS, zero_division=0))
    weighted_f1 = float(f1_score(norm_y_true, norm_y_pred, average="weighted", labels=EMOTIONS, zero_division=0))
    per_class_scores = f1_score(norm_y_true, norm_y_pred, average=None, labels=EMOTIONS, zero_division=0)
    per_class_f1 = {emo: float(score) for emo, score in zip(EMOTIONS, per_class_scores)}

    # Universal error recovery calculation
    recovered_turns: List[Tuple[int, int]] = []
    recovered_count = 0

    if universal_error_mask is not None:
        if (
            isinstance(universal_error_mask, (set, list, tuple))
            and len(universal_error_mask) > 0
            and isinstance(next(iter(universal_error_mask)), (tuple, list))
        ):
            err_set = set(universal_error_mask)
            if d_arr is None or u_arr is None:
                raise ValueError("dialogue_ids and utterance_ids are required when universal_error_mask is a set of turn pairs.")
            u_mask = np.array([(int(d), int(u)) in err_set for d, u in zip(d_arr, u_arr)])
        else:
            u_mask = np.asarray(universal_error_mask, dtype=bool)

        for i in range(n_turns):
            if i < len(u_mask) and u_mask[i] and norm_y_pred[i] == norm_y_true[i]:
                recovered_count += 1
                if d_arr is not None and u_arr is not None:
                    recovered_turns.append((int(d_arr[i]), int(u_arr[i])))

    recovered_obj = RecoveredErrors(recovered_count, recovered_turns)

    return {
        "n_turns": n_turns,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class_f1": per_class_f1,
        "universal_errors_recovered": recovered_obj,
        "recovered_turn_ids": recovered_obj.turns,
        "universal_errors_recovered_turns": recovered_obj.turns,
        "universal_errors_recovered_count": recovered_obj.count,
    }


def get_v1_baseline_rows() -> List[Dict[str, Any]]:
    """Return a deep copy of the 3 verified V1 baseline rows."""
    return copy.deepcopy(V1_BASELINE_ROWS)


def init_v2_ledger(
    ledger_path: Union[str, Path] = DEFAULT_LEDGER_PATH,
    overwrite: bool = False,
) -> pd.DataFrame:
    """
    Initialize the V2 ablation ledger with the 3 verified V1 baseline rows.

    Parameters
    ----------
    ledger_path : str or Path
        Target CSV file path.
    overwrite : bool
        If True, re-initializes even if file exists.

    Returns
    -------
    pd.DataFrame
        Loaded ledger DataFrame.
    """
    target = Path(ledger_path)
    if target.exists() and not overwrite:
        return pd.read_csv(target)

    target.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(get_v1_baseline_rows(), columns=LEDGER_COLUMNS)
    df.to_csv(target, index=False)
    return df


def append_to_v2_ledger(
    row_dict: Optional[Dict[str, Any]] = None,
    ledger_path: Union[str, Path] = DEFAULT_LEDGER_PATH,
) -> pd.DataFrame:
    """
    Upsert an experiment record into the V2 ablation ledger.

    If the ledger file does not exist, it is automatically initialized with the
    3 verified V1 baseline rows.
    If a record with `experiment_id` already exists, it is updated in place.
    Otherwise, the new record is appended.

    Parameters
    ----------
    row_dict : dict, optional
        Experiment metrics row to append or update.
    ledger_path : str or Path
        Path to the ledger CSV.

    Returns
    -------
    pd.DataFrame
        Updated ledger DataFrame.
    """
    target = Path(ledger_path)
    if not target.exists():
        df = init_v2_ledger(target)
    else:
        df = pd.read_csv(target)

    if row_dict is None:
        return df

    row = dict(row_dict)

    if "experiment_id" not in row or not str(row["experiment_id"]).strip():
        raise ValueError("row_dict must contain a non-empty 'experiment_id' key.")

    exp_id = str(row["experiment_id"]).strip()

    # Convenience auto-extractions from compute_cohort_a_metrics dict
    if "per_class_f1" in row and isinstance(row["per_class_f1"], dict):
        if "fear_f1" not in row:
            row["fear_f1"] = row["per_class_f1"].get("fear")
        if "disgust_f1" not in row:
            row["disgust_f1"] = row["per_class_f1"].get("disgust")

    if "universal_errors_recovered" in row and isinstance(row["universal_errors_recovered"], RecoveredErrors):
        row["universal_errors_recovered"] = row["universal_errors_recovered"].count

    if "timestamp" not in row or not row["timestamp"]:
        row["timestamp"] = datetime.now(timezone.utc).isoformat()

    # Ensure any new keys in row_dict are added as columns
    for key in row.keys():
        if key not in df.columns:
            df[key] = None

    # Upsert by experiment_id
    if exp_id in df["experiment_id"].astype(str).values:
        idx = df.index[df["experiment_id"].astype(str) == exp_id][0]
        for k, v in row.items():
            df.at[idx, k] = v
    else:
        new_row_df = pd.DataFrame([row])
        df = pd.concat([df, new_row_df], ignore_index=True)

    df.to_csv(target, index=False)
    return df
