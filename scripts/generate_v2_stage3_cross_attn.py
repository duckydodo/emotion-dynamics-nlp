#!/usr/bin/env python3
"""
Generate notebooks/33_kaggle_v2_cross_modal_attention.ipynb for Stage 3 of V2 Multimodal Pipeline:
- Sequence-Level Multi-Head Cross-Modal Attention (DeBERTa subwords L=48 attending over 32 temporal WavLM states)
- Compact 32-step WavLM extraction with zero-padding-bleed adaptive average pooling
- NaN-safe cross-attention with missing audio gating and active-speaker face fusion
- DialogueRNN and DialogueGCN training on flattened dialogue batches
- Canonical Cohort A benchmark (N=2,328), 737 universal error recovery tracking,
  and cross-attention alignment heatmaps for recovered sarcasm turns
"""

import ast
import json
from pathlib import Path


def create_notebook():
    nb = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (CUDA)",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12",
            },
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    # --------------------------------------------------------------------------
    # Cell 0: Title & Header
    # --------------------------------------------------------------------------
    cell_0_md = (
        "# Emotion Dynamics: V2 Stage 3 Sequence-Level Cross-Modal Attention\n"
        "### Token-to-Audio Cross-Attention Fusion + Active-Speaker Vision on MELD\n"
        "**Author:** Chittaranjan Dutta (IIITDM Kurnool)  \n"
        "**Target Runtime:** Kaggle Notebook (Single GPU T4, CUDA 12.x / 13.x, Python 3.10-3.13)  \n"
        "**Canonical Benchmark:** Cohort A ($N = 2,328$ audited contiguous conversational turns)  \n"
        "\n"
        "---\n"
        "### Workflow Architecture\n"
        "1. **Environment Setup & Discovery:** Installs `av` (PyAV), skips macOS `._*` AppleDouble files, and locates Stage 1 token features (`deberta_v3_{split}_tokens.npz`), Stage 2 face features (`video_speaker_face_{split}.npz`), and raw MELD `.mp4` video clips.\n"
        "2. **Compact 32-Step Temporal WavLM Acoustic Extraction:**\n"
        "   - Extracts mono 16 kHz audio waveforms from `.mp4` clips via PyAV (rejecting $< 400$ sample noise).\n"
        "   - Encodes via `microsoft/wavlm-base-plus`.\n"
        "   - **Zero-Padding-Bleed Pooling:** Slices valid frames per item *prior* to `F.adaptive_avg_pool1d(..., 32)`, completely preventing padding zeros from bleeding into temporal bins.\n"
        "   - Caches compact `[N, 32, 768]` float16 representations (`audio_seq32_{split}.npz`).\n"
        "3. **Sequence-Level Cross-Modal Attention Fusion:**\n"
        "   - Unpooled DeBERTa tokens ($L=48$) query compact temporal acoustic chunks ($T=32$) via multi-head cross-attention ($d_h=256, n_h=4$).\n"
        "   - **NaN-Safe Missing Audio Guard:** Unmasks index 0 for missing audio rows and strictly zeros post-attention outputs, ensuring 0 NaNs and mathematically invariant gradients.\n"
        "   - Gated visual integration with active-speaker face features.\n"
        "4. **Dialogue Context Modeling:** Trains `CrossModalDialogueRNN` and `CrossModalDialogueGCN` on flattened active dialogue turns, evaluated on Cohort A ($N=2,328$).\n"
        "5. **Sarcasm Cross-Attention Maps & Packaging:** Extracts token-to-audio attention alignment heatmaps for recovered universal text errors (sarcasm/irony turns) and packages results.\n"
    )
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": [cell_0_md]})

    # --------------------------------------------------------------------------
    # Cell 1: Environment & Discovery
    # --------------------------------------------------------------------------
    cell_1_md = (
        "### Cell 1: Environment Setup, Library Installation & Resource Discovery\n"
        "Installs `av` for PyAV audio decoding, configures GPU device, scans `/kaggle/input/` for MELD video archives, MELD CSVs, Stage 1 DeBERTa token features (`deberta_v3_{split}_tokens.npz`), and Stage 2 active-speaker face features (`video_speaker_face_{split}.npz`)."
    )
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": [cell_1_md]})

    cell_1_code = r'''# Cell 1: Environment Setup & Automated Discovery
import os
import sys
import subprocess
import re
from pathlib import Path
import json
import time

print("=" * 70)
print("STAGE 3 CELL 1: DEPENDENCY SETUP & RESOURCE DISCOVERY")
print("=" * 70)

# 1. Install av (PyAV), sentencepiece, and protobuf for robust extraction & tokenization
print("\n[1/3] Installing PyAV and Tokenizer dependencies...")
try:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "av", "sentencepiece", "protobuf"])
    print("  [OK] Successfully installed av, sentencepiece, protobuf.")
except Exception as e:
    print(f"  [WARN] Pip install error: {e}")


import torch
import transformers
import numpy as np
import pandas as pd
import av

print(f"\nPyTorch Version:      {torch.__version__}")
print(f"Transformers Version: {transformers.__version__}")
print(f"PyAV Version:         {av.__version__}")

# GPU Configuration
if torch.cuda.is_available():
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"Active Compute Device: {device} ({gpu_name}, {gpu_mem:.2f} GB)")
    torch.cuda.empty_cache()
else:
    device = torch.device("cpu")
    print(f"Active Compute Device: CPU (No CUDA detected)")

# 2. Automated Resource Discovery
print("\n[2/3] Scanning /kaggle/input and Workspace for Raw Video & V2 Stage 1/2 Features...")
search_roots = ["/kaggle/input", "./data", "../data", ".", "/workspace/data", "/kaggle/working"]

meld_csvs = {}
companion_files = {}
stage1_token_files = {}
stage2_face_files = {}
video_path_map = {}

target_csvs = {
    "train": "train_sent_emo.csv",
    "dev": "dev_sent_emo.csv",
    "test": "test_sent_emo.csv",
}

target_companions = [
    "distilbert_test_predictions.csv",
    "dialoguernn_unweighted_test_predictions.csv",
    "dialoguegcn_test_predictions.csv",
    "disagreement_taxonomy.json",
]

# Regex pattern for MELD video clips: dia{D}_utt{U}.mp4
video_pattern = re.compile(r"dia(\d+)_utt(\d+)\.mp4$", re.IGNORECASE)

for root in search_roots:
    p_root = Path(root)
    if not p_root.exists():
        continue
    for path in p_root.rglob("*"):
        if path.name.startswith("._") or ".Trash" in path.parts:
            continue
        if not path.is_file():
            continue

        # Check MP4 videos
        if path.suffix.lower() == ".mp4":
            m = video_pattern.search(path.name)
            if m:
                d_id = int(m.group(1))
                u_id = int(m.group(2))
                if (d_id, u_id) not in video_path_map:
                    video_path_map[(d_id, u_id)] = path.resolve()
            continue

        # Check CSVs
        for split, fname in target_csvs.items():
            if split not in meld_csvs and path.name.lower() == fname.lower():
                meld_csvs[split] = path.resolve()

        # Check companions
        for cname in target_companions:
            if cname not in companion_files and path.name.lower() == cname.lower():
                companion_files[cname] = path.resolve()

        # Check Stage 1 token features: deberta_v3_{split}_tokens.npz
        for split in ["train", "dev", "test"]:
            if split not in stage1_token_files and path.name.lower() == f"deberta_v3_{split}_tokens.npz":
                stage1_token_files[split] = path.resolve()

        # Check Stage 2 face features: video_speaker_face_{split}.npz
        for split in ["train", "dev", "test"]:
            if split not in stage2_face_files and path.name.lower() == f"video_speaker_face_{split}.npz":
                stage2_face_files[split] = path.resolve()

print(f"\nDiscovered {len(video_path_map):,} unique MELD .mp4 video clips.")
print("Discovered MELD Split CSVs:")
for split in ["train", "dev", "test"]:
    print(f"  {split.upper():<5}: {meld_csvs.get(split, 'NOT FOUND')}")

print("\nDiscovered Companion Text Files:")
for cname in target_companions:
    print(f"  {cname:<42}: {companion_files.get(cname, 'NOT FOUND')}")

print("\nDiscovered Stage 1 DeBERTa-v3 Token Features:")
for split in ["train", "dev", "test"]:
    print(f"  {split.upper():<5}: {stage1_token_files.get(split, 'NOT FOUND')}")

print("\nDiscovered Stage 2 Active-Speaker Face Features:")
for split in ["train", "dev", "test"]:
    print(f"  {split.upper():<5}: {stage2_face_files.get(split, 'NOT FOUND')}")

assert "train" in meld_csvs and "dev" in meld_csvs and "test" in meld_csvs, "Missing required MELD CSVs!"
assert "test" in stage1_token_files, "Stage 1 token features required for Stage 3! Attach Stage 1 output."

print("\n[PASS] Cell 1 Complete: Environment verified and datasets discovered.")
'''
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [cell_1_code]})

    # --------------------------------------------------------------------------
    # Cell 2: Compact 32-Step Temporal WavLM Extraction
    # --------------------------------------------------------------------------
    cell_2_md = (
        "### Cell 2: Compact 32-Step Temporal WavLM Acoustic Feature Extraction\n"
        "Extracts mono 16 kHz audio waveforms from `.mp4` video clips via PyAV, encodes with `microsoft/wavlm-base-plus`, and applies **zero-padding-bleed pooling** (slicing valid frames per item *prior* to `adaptive_avg_pool1d(..., 32)`). Caches `audio_seq32_{split}.npz` with 32-step float16 representations."
    )
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": [cell_2_md]})

    cell_2_code = r'''# Cell 2: Compact 32-Step Temporal WavLM Acoustic Extraction
import av
import torch.nn.functional as F
from transformers import AutoFeatureExtractor, AutoModel

print("=" * 70)
print("STAGE 3 CELL 2: COMPACT 32-STEP TEMPORAL WavLM EXTRACTION")
print("=" * 70)

WAVLM_MODEL_NAME = "microsoft/wavlm-base-plus"
print(f"Loading WavLM Feature Extractor & Model: {WAVLM_MODEL_NAME}")
# Strictly use AutoFeatureExtractor + AutoModel
wavlm_extractor = AutoFeatureExtractor.from_pretrained(WAVLM_MODEL_NAME)
wavlm_model = AutoModel.from_pretrained(WAVLM_MODEL_NAME)
wavlm_model.to(device)
wavlm_model.eval()

FEATURES_DIR = Path("/kaggle/working/v2_features")
FEATURES_DIR.mkdir(parents=True, exist_ok=True)

def extract_audio_waveform(video_path, target_sr=16000):
    """Extract mono 16kHz float32 audio waveform using PyAV."""
    try:
        container = av.open(str(video_path))
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            container.close()
            return None

        resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_sr)
        frames = []
        for packet in container.demux(audio_stream):
            for frame in packet.decode():
                resampled = resampler.resample(frame)
                if resampled:
                    # PyAV audio frame to numpy array
                    arr = resampled.to_ndarray()  # shape (1, samples)
                    frames.append(arr.squeeze(0))

        container.close()
        if not frames:
            return None

        waveform = np.concatenate(frames, axis=0).astype(np.float32)
        # Reject waveforms shorter than 400 samples (25 ms)
        if len(waveform) < 400:
            return None
        return waveform
    except Exception:
        return None

cached_audio_features = {}

for split in ["train", "dev", "test"]:
    df = pd.read_csv(meld_csvs[split])
    col_map = {c.lower(): c for c in df.columns}
    dia_col = col_map.get("dialogue_id")
    utt_col = col_map.get("utterance_id")

    dia_ids = df[dia_col].astype(int).tolist()
    utt_ids = df[utt_col].astype(int).tolist()
    total_items = len(dia_ids)

    print(f"\\nProcessing {split.upper()} audio split ({total_items} utterances)...")

    audio_seqs_list = []
    audio_masks_list = []
    valid_count = 0
    start_time = time.time()

    # Batch extraction in chunks of 16 waveforms
    batch_size = 16
    for b_start in range(0, total_items, batch_size):
        b_end = min(b_start + batch_size, total_items)
        batch_dias = dia_ids[b_start:b_end]
        batch_utts = utt_ids[b_start:b_end]

        batch_waveforms = []
        valid_indices = []

        for idx_in_batch, (d_id, u_id) in enumerate(zip(batch_dias, batch_utts)):
            v_path = video_path_map.get((d_id, u_id))
            wav = extract_audio_waveform(v_path) if v_path is not None else None
            if wav is not None and len(wav) >= 400:
                batch_waveforms.append(wav)
                valid_indices.append(idx_in_batch)

        # Allocate default zero arrays for this batch: (B_curr, 32, 768) float16
        B_curr = b_end - b_start
        batch_features = np.zeros((B_curr, 32, 768), dtype=np.float16)
        batch_masks = np.zeros(B_curr, dtype=np.float32)

        if batch_waveforms:
            inputs = wavlm_extractor(
                batch_waveforms,
                sampling_rate=16000,
                padding=True,
                return_tensors="pt"
            )
            input_values = inputs["input_values"].to(device)
            attention_mask = inputs.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)

            with torch.no_grad():
                outputs = wavlm_model(input_values=input_values, attention_mask=attention_mask)
                last_hidden = outputs.last_hidden_state  # (B_valid, L_frames, 768)

                # Compute frame-level valid length per item to eliminate zero-padding bleed
                if attention_mask is not None:
                    valid_lengths = wavlm_model._get_feature_vector_attention_mask(
                        last_hidden.shape[1],
                        attention_mask
                    ).sum(dim=1).cpu().tolist()
                else:
                    valid_lengths = [last_hidden.shape[1]] * len(batch_waveforms)

                for k, orig_batch_idx in enumerate(valid_indices):
                    v_len = int(valid_lengths[k])
                    if v_len > 0:
                        # CRITICAL: Slice ONLY the valid frames before adaptive pooling!
                        valid_frames = last_hidden[k, :v_len, :]  # (v_len, 768)
                        valid_frames_T = valid_frames.transpose(0, 1).unsqueeze(0)  # (1, 768, v_len)
                        # Pool to fixed 32 temporal steps: (1, 768, 32) -> (32, 768)
                        pooled_32 = F.adaptive_avg_pool1d(valid_frames_T, output_size=32).squeeze(0).transpose(0, 1)

                        batch_features[orig_batch_idx] = pooled_32.cpu().to(torch.float16).numpy()
                        batch_masks[orig_batch_idx] = 1.0
                        valid_count += 1

        audio_seqs_list.append(batch_features)
        audio_masks_list.append(batch_masks)

        if b_end % 500 == 0 or b_end == total_items:
            elapsed = time.time() - start_time
            print(f"  [{b_end:05d}/{total_items:05d}] Audio Availability: {(valid_count / b_end)*100:.2f}% ({elapsed:.1f}s)")

    all_audio_seqs = np.concatenate(audio_seqs_list, axis=0)  # (N, 32, 768) float16
    all_audio_masks = np.concatenate(audio_masks_list, axis=0)  # (N,) float32

    assert not np.isnan(all_audio_seqs).any(), f"NaN in {split} audio features!"
    assert not np.isinf(all_audio_seqs).any(), f"Inf in {split} audio features!"

    save_path = FEATURES_DIR / f"audio_seq32_{split}.npz"
    np.savez_compressed(
        save_path,
        features=all_audio_seqs,
        masks=all_audio_masks,
        dialogue_ids=np.array(dia_ids, dtype=np.int32),
        utterance_ids=np.array(utt_ids, dtype=np.int32)
    )

    size_mb = save_path.stat().st_size / (1024**2)
    print(f"Saved: {save_path.name} ({size_mb:.2f} MB) | Total Audio Availability: {(all_audio_masks.sum() / total_items)*100:.2f}%")

    cached_audio_features[split] = {
        "features": all_audio_seqs,
        "masks": all_audio_masks,
        "dialogue_ids": np.array(dia_ids, dtype=np.int32),
        "utterance_ids": np.array(utt_ids, dtype=np.int32)
    }

print("\n[PASS] Cell 2 Complete: 32-step WavLM features successfully extracted and cached.")
'''
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [cell_2_code]})

    # --------------------------------------------------------------------------
    # Cell 3: Sequence-Level Cross-Modal Multi-Head Attention Training
    # --------------------------------------------------------------------------
    cell_3_md = (
        "### Cell 3: Sequence-Level Cross-Modal Multi-Head Attention Fusion & Dialogue Training\n"
        "Integrates subword DeBERTa tokens ($L=48$) querying compact WavLM temporal states ($T=32$) via multi-head cross-attention ($d_h=256, n_h=4$) with explicit NaN-safe missing audio guarding and active-speaker face fusion. Trains `CrossModalDialogueRNN` and `CrossModalDialogueGCN` on flattened dialogue batches, evaluated on Canonical Cohort A ($N=2,328$)."
    )
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": [cell_3_md]})

    cell_3_code = r'''# Cell 3: Cross-Modal Sequence Fusion & Dialogue Modeling
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.optim.lr_scheduler import ReduceLROnPlateau

print("=" * 70)
print("STAGE 3 CELL 3: CROSS-MODAL ATTENTION FUSION & DIALOGUE MODELING")
print("=" * 70)

# Load cached Stage 1 Tokens and Stage 2 Face features
s1_tokens_data = {s: np.load(stage1_token_files[s], allow_pickle=True) for s in ["train", "dev", "test"]}
s2_face_data = {}
for s in ["train", "dev", "test"]:
    if s in stage2_face_files:
        s2_face_data[s] = np.load(stage2_face_files[s], allow_pickle=True)
    else:
        # Zero fallback for face features if Stage 2 unattached
        N = len(s1_tokens_data[s]["tokens"])
        s2_face_data[s] = {"features": np.zeros((N, 512), dtype=np.float32), "masks": np.zeros(N, dtype=np.float32)}

# ------------------------------------------------------------------------------
# Module: CrossModalSequenceFusion
# ------------------------------------------------------------------------------
class CrossModalSequenceFusion(nn.Module):
    def __init__(self, text_dim=1024, audio_dim=768, video_dim=512, hidden_dim=256, num_heads=4, dropout=0.3):
        super().__init__()
        self.text_proj = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.audio_proj = nn.Sequential(
            nn.LayerNorm(audio_dim),
            nn.Linear(audio_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.audio_gate_fc = nn.Linear(hidden_dim, hidden_dim)
        self.post_attn_norm = nn.LayerNorm(hidden_dim)

        self.video_proj = nn.Sequential(
            nn.LayerNorm(video_dim),
            nn.Linear(video_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.video_gate_fc = nn.Linear(hidden_dim * 2, hidden_dim)
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.final_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.hidden_dim = hidden_dim

    def forward(self, text_tokens, text_token_mask, audio_seq, audio_mask, video_feat=None, video_mask=None, return_attn_weights=False):
        B, L, _ = text_tokens.shape
        T = audio_seq.shape[1]

        a_mask = audio_mask.float().view(B)
        t_mask = text_token_mask.float()
        audio_valid = (a_mask > 0.5)

        q_t = self.text_proj(text_tokens.float())
        safe_audio = audio_seq.float() * a_mask.view(B, 1, 1)
        kv_a = self.audio_proj(safe_audio) * a_mask.view(B, 1, 1)

        # NaN Guard: Unmask index 0 for missing audio rows
        base_key_padding = (~audio_valid).unsqueeze(1).repeat(1, T)
        safe_key_padding = base_key_padding.clone()
        safe_key_padding[~audio_valid, 0] = False

        attn_out, attn_weights = self.cross_attn(
            query=q_t,
            key=kv_a,
            value=kv_a,
            key_padding_mask=safe_key_padding,
            need_weights=return_attn_weights
        )

        attn_out = attn_out * a_mask.view(B, 1, 1)
        if return_attn_weights and attn_weights is not None:
            attn_weights = attn_weights * a_mask.view(B, 1, 1)

        audio_gate = torch.sigmoid(self.audio_gate_fc(q_t)) * a_mask.view(B, 1, 1)
        h_ta = self.post_attn_norm(q_t + audio_gate * attn_out)

        # Masked mean-pool over valid text tokens
        t_mask_exp = t_mask.unsqueeze(-1)
        u_ta = (h_ta * t_mask_exp).sum(dim=1) / torch.clamp(t_mask_exp.sum(dim=1), min=1e-9)

        # Gated active-speaker face fusion
        if video_feat is not None and video_mask is not None:
            v_mask = video_mask.float().view(B)
            safe_video = video_feat.float() * v_mask.unsqueeze(-1)
            h_v = self.video_proj(safe_video) * v_mask.unsqueeze(-1)

            combined = torch.cat([u_ta, h_v], dim=-1)
            v_gate = torch.sigmoid(self.video_gate_fc(combined)) * v_mask.unsqueeze(-1)
            u_fused = u_ta + v_gate * h_v
        else:
            u_fused = u_ta

        u_final = self.final_norm(u_fused + self.final_mlp(u_fused))

        if return_attn_weights:
            return u_final, attn_weights
        return u_final

# ------------------------------------------------------------------------------
# Build Dialogue Sequences with Flattened Active Turns
# ------------------------------------------------------------------------------
def build_stage3_dialogues(split):
    t_npz = s1_tokens_data[split]
    a_npz = cached_audio_features[split]
    v_npz = s2_face_data[split]

    tokens = t_npz["tokens"]
    token_masks = t_npz["attention_mask"]
    dia_ids = t_npz["dialogue_ids"]
    utt_ids = t_npz["utterance_ids"]
    labels = t_npz["labels"]
    speakers = t_npz["speakers"]

    a_feats = a_npz["features"]
    a_masks = a_npz["masks"]

    v_feats = v_npz["features"]
    v_masks = v_npz["masks"]

    dialogues = []
    cohort_a_pairs = []

    unique_dias = []
    seen = set()
    for d in dia_ids:
        if d not in seen:
            seen.add(d)
            unique_dias.append(d)

    for d_id in unique_dias:
        m = (dia_ids == d_id)
        d_utts = utt_ids[m]
        order = np.argsort(d_utts)

        d_toks = torch.tensor(tokens[m][order], dtype=torch.float32)
        d_t_mask = torch.tensor(token_masks[m][order], dtype=torch.uint8)
        d_audio = torch.tensor(a_feats[m][order], dtype=torch.float32)
        d_a_mask = torch.tensor(a_masks[m][order], dtype=torch.float32)
        d_video = torch.tensor(v_feats[m][order], dtype=torch.float32)
        d_v_mask = torch.tensor(v_masks[m][order], dtype=torch.float32)
        d_lbls = torch.tensor(labels[m][order], dtype=torch.long)
        d_spks = speakers[m][order]
        sorted_utts = d_utts[order]

        spk_to_id = {}
        party_ids = []
        for s in d_spks:
            if s not in spk_to_id:
                spk_to_id[s] = len(spk_to_id)
            party_ids.append(spk_to_id[s])

        cohort_mask = torch.zeros(len(sorted_utts), dtype=torch.bool)
        for t in range(1, len(sorted_utts)):
            if sorted_utts[t] == sorted_utts[t - 1] + 1:
                cohort_mask[t] = True
                if split == "test":
                    cohort_a_pairs.append((int(d_id), int(sorted_utts[t])))

        dialogues.append({
            "dialogue_id": int(d_id),
            "tokens": d_toks,
            "token_mask": d_t_mask,
            "audio": d_audio,
            "audio_mask": d_a_mask,
            "video": d_video,
            "video_mask": d_v_mask,
            "party_ids": torch.tensor(party_ids, dtype=torch.long),
            "labels": d_lbls,
            "cohort_a_mask": cohort_mask,
            "utterance_ids": sorted_utts,
            "length": len(sorted_utts),
        })

    return dialogues, cohort_a_pairs

s3_train_dialogues, _ = build_stage3_dialogues("train")
s3_dev_dialogues, _ = build_stage3_dialogues("dev")
s3_test_dialogues, s3_cohort_a_test_pairs = build_stage3_dialogues("test")

assert sum(d["cohort_a_mask"].sum().item() for d in s3_test_dialogues) == 2328
print(f"Built Stage 3 Dialogues: Train={len(s3_train_dialogues)}, Dev={len(s3_dev_dialogues)}, Test={len(s3_test_dialogues)} (Cohort A = 2,328 turns)")

# ------------------------------------------------------------------------------
# Context Models with Flattened Active Turns
# ------------------------------------------------------------------------------
class Stage3DialogueRNN(nn.Module):
    def __init__(self, fusion_dim=256, global_dim=128, party_dim=128, emotion_dim=64, num_classes=7):
        super().__init__()
        self.fusion = CrossModalSequenceFusion(hidden_dim=fusion_dim)
        self.global_gru = nn.GRUCell(fusion_dim + party_dim, global_dim)
        self.context_attn = nn.Linear(global_dim, global_dim, bias=False)
        self.party_gru = nn.GRUCell(fusion_dim + global_dim, party_dim)
        self.emotion_attn = nn.Linear(party_dim, emotion_dim, bias=False)
        self.emotion_gru = nn.GRUCell(party_dim + emotion_dim, emotion_dim)
        self.fc1 = nn.Linear(emotion_dim, 64)
        self.fc2 = nn.Linear(64, num_classes)
        self.global_dim = global_dim
        self.party_dim = party_dim
        self.emotion_dim = emotion_dim

    def forward(self, dia, return_attn=False):
        res = self.fusion(
            dia["tokens"].to(device).float(),
            dia["token_mask"].to(device),
            dia["audio"].to(device).float(),
            dia["audio_mask"].to(device),
            dia["video"].to(device).float(),
            dia["video_mask"].to(device),
            return_attn_weights=return_attn
        )
        if return_attn:
            u_t, attn_weights = res
        else:
            u_t = res
            attn_weights = None

        party_ids = dia["party_ids"].to(device)
        T = len(party_ids)
        num_parties = int(party_ids.max().item()) + 1 if party_ids.numel() > 0 else 1

        g_t = torch.zeros(self.global_dim, device=device)
        q_parties = [torch.zeros(self.party_dim, device=device) for _ in range(num_parties)]
        e_parties = [torch.zeros(self.emotion_dim, device=device) for _ in range(num_parties)]
        all_g = []
        all_e = [[] for _ in range(num_parties)]
        logits_list = []

        for t in range(T):
            u_curr = u_t[t]
            p_t = int(party_ids[t].item())
            q_prev = q_parties[p_t]

            g_in = torch.cat([u_curr, q_prev], dim=-1).unsqueeze(0)
            g_t = self.global_gru(g_in, g_t.unsqueeze(0)).squeeze(0)
            all_g.append(g_t)

            past_g = torch.stack(all_g, dim=0)
            scores = torch.mv(past_g, self.context_attn(g_t))
            c_t = torch.sum(torch.softmax(scores, dim=0).unsqueeze(-1) * past_g, dim=0)

            q_in = torch.cat([u_curr, c_t], dim=-1).unsqueeze(0)
            q_t = self.party_gru(q_in, q_prev.unsqueeze(0)).squeeze(0)
            q_parties[p_t] = q_t

            if len(all_e[p_t]) > 0:
                past_e = torch.stack(all_e[p_t], dim=0)
                e_scores = torch.mv(past_e, self.emotion_attn(q_t))
                c_e = torch.sum(torch.softmax(e_scores, dim=0).unsqueeze(-1) * past_e, dim=0)
            else:
                c_e = torch.zeros(self.emotion_dim, device=device)

            e_prev = e_parties[p_t]
            e_in = torch.cat([q_t, c_e], dim=-1).unsqueeze(0)
            e_t = self.emotion_gru(e_in, e_prev.unsqueeze(0)).squeeze(0)
            e_parties[p_t] = e_t
            all_e[p_t].append(e_t)

            h_t = torch.relu(self.fc1(e_t))
            logits_list.append(self.fc2(h_t))

        logits = torch.stack(logits_list, dim=0)
        if return_attn:
            return logits, attn_weights
        return logits

class RGCNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.w_rel = nn.Parameter(torch.empty(2, in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.attn_proj = nn.Linear(in_features, in_features, bias=False)
        nn.init.xavier_uniform_(self.w_rel)

    def forward(self, h, adj, rel_mask):
        proj = self.attn_proj(h)
        scores = torch.matmul(h, proj.transpose(-1, -2)).masked_fill(~adj.bool(), -1e9)
        alpha = torch.softmax(scores, dim=-1).masked_fill(~adj.bool(), 0.0)
        out = torch.zeros_like(h)
        for r in range(2):
            out = out + torch.matmul(alpha * rel_mask[r], torch.matmul(h, self.w_rel[r]))
        return torch.relu(out + self.bias)

class Stage3DialogueGCN(nn.Module):
    def __init__(self, fusion_dim=256, hidden_dim=128, num_classes=7):
        super().__init__()
        self.fusion = CrossModalSequenceFusion(hidden_dim=fusion_dim)
        self.bigru = nn.GRU(fusion_dim, hidden_dim // 2, batch_first=True, bidirectional=True)
        self.rgcn1 = RGCNLayer(hidden_dim, hidden_dim)
        self.rgcn2 = RGCNLayer(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def build_graph(self, party_ids):
        T = len(party_ids)
        adj = torch.zeros(T, T, device=device)
        rel_mask = torch.zeros(2, T, T, device=device)
        for i in range(T):
            start = max(0, i - 10)
            end = min(T, i + 11)
            for j in range(start, end):
                adj[i, j] = 1.0
                if party_ids[i] == party_ids[j]:
                    rel_mask[0, i, j] = 1.0
                else:
                    rel_mask[1, i, j] = 1.0
        return adj, rel_mask

    def forward(self, dia, return_attn=False):
        res = self.fusion(
            dia["tokens"].to(device).float(),
            dia["token_mask"].to(device),
            dia["audio"].to(device).float(),
            dia["audio_mask"].to(device),
            dia["video"].to(device).float(),
            dia["video_mask"].to(device),
            return_attn_weights=return_attn
        )
        if return_attn:
            u_t, attn_weights = res
        else:
            u_t = res
            attn_weights = None

        party_ids = dia["party_ids"].to(device)
        h, _ = self.bigru(u_t.unsqueeze(0))
        h = h.squeeze(0)
        adj, rel_mask = self.build_graph(party_ids)
        h = self.rgcn1(h, adj, rel_mask)
        h = self.rgcn2(h, adj, rel_mask)
        h = self.dropout(h)
        logits = self.classifier(h)

        if return_attn:
            return logits, attn_weights
        return logits

def train_stage3_model(name, model, epochs=15, lr=2e-4):
    print(f"\n--- Training {name} with FP16 Autocast ---")
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    loss_f = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_dev_macro = -1.0
    best_path = Path(f"/kaggle/working/best_{name.lower()}.pt")

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for dia in s3_train_dialogues:
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(dia)
                loss = loss_f(logits, dia["labels"].to(device))

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(opt)
            scaler.update()
            total_loss += loss.item()

        model.eval()
        dev_preds, dev_targets = [], []
        with torch.no_grad():
            for dia in s3_dev_dialogues:
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    preds = model(dia).argmax(dim=-1).cpu().tolist()
                dev_preds.extend(preds)
                dev_targets.extend(dia["labels"].tolist())

        dev_macro = f1_score(dev_targets, dev_preds, average="macro", zero_division=0)
        sched.step(dev_macro)

        if dev_macro > best_dev_macro:
            best_dev_macro = dev_macro
            torch.save(model.state_dict(), str(best_path))

        if ep % 3 == 0 or ep == epochs:
            print(f"Epoch {ep:02d}/{epochs:02d} | Train Loss: {total_loss/len(s3_train_dialogues):.4f} | Dev Macro F1: {dev_macro*100:.2f}% (Best: {best_dev_macro*100:.2f}%)")

    # Load best checkpoint strictly using weights_only=False
    model.load_state_dict(torch.load(str(best_path), map_location=device, weights_only=False))
    model.eval()

    cohort_preds, cohort_targets = [], []
    with torch.no_grad():
        for dia in s3_test_dialogues:
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                preds = model(dia).argmax(dim=-1).cpu().numpy()
            mask_a = dia["cohort_a_mask"].numpy()
            targets_a = dia["labels"].numpy()
            cohort_preds.extend(preds[mask_a])
            cohort_targets.extend(targets_a[mask_a])

    cohort_preds = np.array(cohort_preds)
    cohort_targets = np.array(cohort_targets)
    assert len(cohort_preds) == 2328

    acc = accuracy_score(cohort_targets, cohort_preds)
    macro_f1 = f1_score(cohort_targets, cohort_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(cohort_targets, cohort_preds, average="weighted", zero_division=0)
    per_class = f1_score(cohort_targets, cohort_preds, average=None, zero_division=0)

    print(f"  Cohort A Accuracy:    {acc*100:.2f}%")
    print(f"  Cohort A Macro F1:    {macro_f1*100:.2f}%")
    print(f"  Cohort A Weighted F1: {weighted_f1*100:.2f}%")

    return {
        "model_name": name,
        "model_instance": model,
        "cohort_a_accuracy": float(acc),
        "cohort_a_macro_f1": float(macro_f1),
        "cohort_a_weighted_f1": float(weighted_f1),
        "per_class_f1": {emo: float(s) for emo, s in zip(["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"], per_class)},
        "predictions": cohort_preds,
        "targets": cohort_targets,
    }

stage3_results = {}
stage3_results["V2_S3_CrossModal_DialogueRNN"] = train_stage3_model("V2_S3_CrossModal_DialogueRNN", Stage3DialogueRNN(), epochs=15, lr=2e-4)
stage3_results["V2_S3_CrossModal_DialogueGCN"] = train_stage3_model("V2_S3_CrossModal_DialogueGCN", Stage3DialogueGCN(), epochs=15, lr=2e-4)

print("\n[PASS] Cell 3 Complete: Stage 3 cross-modal dialogue models trained and evaluated on Cohort A.")
'''
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [cell_3_code]})

    # --------------------------------------------------------------------------
    # Cell 4: Sarcasm Cross-Attention Visualization & Packaging
    # --------------------------------------------------------------------------
    cell_4_md = (
        "### Cell 4: Sarcasm Cross-Attention Heatmaps & Results Packaging\n"
        "Identifies recovered universal text error turns where all 3 V1 text models failed and Stage 3 succeeded (particularly sarcasm/irony cases), extracts their $[L_{valid}, 32]$ token-to-audio cross-attention weights, plots publication-grade alignment heatmaps, and packages `/kaggle/working/v2_stage3_results_bundle.zip`."
    )
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": [cell_4_md]})

    cell_4_code = r'''# Cell 4: Sarcasm Attention Heatmaps & Results Packaging
import zipfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

print("=" * 70)
print("STAGE 3 CELL 4: SARCASM ATTENTION MAPS & RESULTS PACKAGING")
print("=" * 70)

# Helper for defensive column extraction
def get_col(df, candidates):
    cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols:
            return df[cols[cand.lower()]]
    raise KeyError(f"None of {candidates} found in {list(df.columns)}")

# 1. Reconstruct Canonical 737 Universal Error Mask on Cohort A
universal_error_mask = np.zeros(2328, dtype=bool)

df_db_path = companion_files.get("distilbert_test_predictions.csv")
df_rnn_path = companion_files.get("dialoguernn_unweighted_test_predictions.csv")
df_gcn_path = companion_files.get("dialoguegcn_test_predictions.csv")

if df_db_path and df_rnn_path and df_gcn_path:
    df_db = pd.read_csv(df_db_path)
    df_rnn = pd.read_csv(df_rnn_path)
    df_gcn = pd.read_csv(df_gcn_path)

    db_dias = get_col(df_db, ["dialogue_id", "dialogue", "dia_id"]).astype(int)
    db_utts = get_col(df_db, ["utterance_id", "utterance", "utt_id"]).astype(int)
    db_preds = get_col(df_db, ["predicted_emotion", "pred_emotion"]).astype(str).str.strip().str.lower()
    db_golds = get_col(df_db, ["true_emotion", "gold_emotion", "emotion", "label"]).astype(str).str.strip().str.lower()

    rnn_dias = get_col(df_rnn, ["dialogue_id", "dialogue", "dia_id"]).astype(int)
    rnn_utts = get_col(df_rnn, ["utterance_id", "utterance", "utt_id"]).astype(int)
    rnn_preds = get_col(df_rnn, ["pred_emotion", "predicted_emotion"]).astype(str).str.strip().str.lower()

    gcn_dias = get_col(df_gcn, ["dialogue_id", "dialogue", "dia_id"]).astype(int)
    gcn_utts = get_col(df_gcn, ["utterance_id", "utterance", "utt_id"]).astype(int)
    gcn_preds = get_col(df_gcn, ["pred_emotion", "predicted_emotion"]).astype(str).str.strip().str.lower()

    db_map = dict(zip(zip(db_dias, db_utts), db_preds))
    rnn_map = dict(zip(zip(rnn_dias, rnn_utts), rnn_preds))
    gcn_map = dict(zip(zip(gcn_dias, gcn_utts), gcn_preds))
    gold_map = dict(zip(zip(db_dias, db_utts), db_golds))

    for idx, (d_id, u_id) in enumerate(s3_cohort_a_test_pairs):
        pair = (int(d_id), int(u_id))
        g = gold_map.get(pair)
        pdb = db_map.get(pair)
        prnn = rnn_map.get(pair)
        pgcn = gcn_map.get(pair)

        all_wrong = (pdb is not None and prnn is not None and pgcn is not None and g is not None) and (pdb != g) and (prnn != g) and (pgcn != g)
        all_disagree = all_wrong and (pdb != prnn) and (pdb != pgcn) and (prnn != pgcn)
        if all_wrong and not all_disagree:
            universal_error_mask[idx] = True

num_universal_errors = int(universal_error_mask.sum())
print(f"Universal Text Errors Identified on Cohort A: {num_universal_errors} / 2328 (Expected: 737)")
assert num_universal_errors == 737, f"Expected 737 universal errors, got {num_universal_errors}"

# 2. Benchmark Comparison Table
comparison_rows = []
for name, res in stage3_results.items():
    preds = res["predictions"]
    targets = res["targets"]
    recovered = int((preds[universal_error_mask] == targets[universal_error_mask]).sum())
    res["recovered_universal_errors"] = recovered

    fear_f1 = res["per_class_f1"]["fear"]
    disgust_f1 = res["per_class_f1"]["disgust"]

    comparison_rows.append({
        "Model": name,
        "Cohort": "Cohort A (N=2,328)",
        "Fusion": "Cross-Modal Multi-Head Attention",
        "Accuracy": res["cohort_a_accuracy"],
        "Macro F1": res["cohort_a_macro_f1"],
        "Weighted F1": res["cohort_a_weighted_f1"],
        "Fear F1": fear_f1,
        "Disgust F1": disgust_f1,
        "Recovered Universal Errors": f"{recovered} / 737 ({recovered / 737 * 100:.2f}%)",
    })

comparison_df = pd.DataFrame(comparison_rows)
comparison_csv_path = Path("/kaggle/working/v2_stage3_comparison.csv")
comparison_df.to_csv(comparison_csv_path, index=False)
print("\n=== Stage 3 Empirical Benchmark Comparison ===")
print(comparison_df.to_string(index=False))

# 3. Save Summary JSON
summary_payload = {
    "cohort_a_total_turns": 2328,
    "universal_text_errors": 737,
    "models": {
        name: {
            "accuracy": res["cohort_a_accuracy"],
            "macro_f1": res["cohort_a_macro_f1"],
            "weighted_f1": res["cohort_a_weighted_f1"],
            "recovered_universal_errors": res["recovered_universal_errors"],
            "per_class_f1": res["per_class_f1"],
        }
        for name, res in stage3_results.items()
    }
}
summary_json_path = Path("/kaggle/working/v2_stage3_summary.json")
with open(summary_json_path, "w") as f:
    json.dump(summary_payload, f, indent=2)
print(f"\nSaved Summary JSON: {summary_json_path}")

# 4. Sarcasm Cross-Attention Heatmap Extraction
emotions = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
best_s3_model_name = "V2_S3_CrossModal_DialogueGCN"
best_res = stage3_results[best_s3_model_name]
s3_preds = best_res["predictions"]
s3_targets = best_res["targets"]

recovered_indices = [
    i for i in range(2328)
    if universal_error_mask[i] and s3_preds[i] == s3_targets[i]
]

print(f"\nTotal Universal Text Errors Recovered by {best_s3_model_name}: {len(recovered_indices)} / 737")

# Load test utterance text if available
test_df = pd.read_csv(meld_csvs["test"])
test_col_map = {c.lower(): c for c in test_df.columns}
t_d_col = test_col_map.get("dialogue_id")
t_u_col = test_col_map.get("utterance_id")
t_text_col = test_col_map.get("utterance")
utt_text_map = {}
if t_d_col and t_u_col and t_text_col:
    for _, row in test_df.iterrows():
        utt_text_map[(int(row[t_d_col]), int(row[t_u_col]))] = str(row[t_text_col])

# Pick top 5 turns
top_5_indices = recovered_indices[:5]
recovered_cases = []

if len(top_5_indices) > 0:
    fig, axes = plt.subplots(1, len(top_5_indices), figsize=(4.5 * len(top_5_indices), 5))
    if len(top_5_indices) == 1:
        axes = [axes]

    for plot_idx, c_idx in enumerate(top_5_indices):
        d_id, u_id = s3_cohort_a_test_pairs[c_idx]
        dia = next((d for d in s3_test_dialogues if d["dialogue_id"] == d_id), None)
        if dia is None:
            continue

        turn_in_dia = None
        for t_i, utt in enumerate(dia["utterance_ids"]):
            if int(utt) == int(u_id):
                turn_in_dia = t_i
                break
        if turn_in_dia is None:
            continue

        model = best_res["model_instance"]
        model.eval()
        with torch.no_grad():
            logits, attn_weights = model(dia, return_attn=True)

        turn_attn = attn_weights[turn_in_dia].cpu().numpy()  # (48, 32)
        valid_tokens = int(dia["token_mask"][turn_in_dia].sum().item())
        valid_tokens = max(1, min(48, valid_tokens))
        crop_attn = turn_attn[:valid_tokens, :]  # (valid_tokens, 32)

        ax = axes[plot_idx]
        im = ax.imshow(crop_attn, cmap="viridis", aspect="auto")
        ax.set_title(f"Dia {d_id} Utt {u_id}\nGold: {emotions[s3_targets[c_idx]]} | Pred: {emotions[s3_preds[c_idx]]}", fontsize=10, fontweight="bold")
        ax.set_xlabel("WavLM Temporal Steps (T=32)", fontsize=9)

        utt_text = utt_text_map.get((int(d_id), int(u_id)), "")
        words = utt_text.split() if utt_text else []
        if 1 <= valid_tokens <= 16 and words:
            lbls = [words[i] if i < len(words) else f"tok_{i}" for i in range(valid_tokens)]
            ax.set_yticks(range(valid_tokens))
            ax.set_yticklabels(lbls, fontsize=8)
        else:
            ax.set_ylabel("DeBERTa Subwords (L)", fontsize=9)

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        recovered_cases.append({
            "dialogue_id": int(d_id),
            "utterance_id": int(u_id),
            "utterance_text": utt_text,
            "gold_emotion": emotions[s3_targets[c_idx]],
            "predicted_emotion": emotions[s3_preds[c_idx]],
            "valid_subword_tokens": valid_tokens,
            "mean_cross_attention_weight": float(np.mean(crop_attn)),
            "max_cross_attention_weight": float(np.max(crop_attn)),
        })

    plt.tight_layout()
    heatmap_path = Path("/kaggle/working/sarcasm_cross_attention_summary.png")
    plt.savefig(heatmap_path, dpi=200)
    plt.close()
    print(f"Saved Sarcasm Attention Heatmaps: {heatmap_path}")
else:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.text(0.5, 0.5, "No Recovered Universal Errors in Sample", ha="center", va="center")
    heatmap_path = Path("/kaggle/working/sarcasm_cross_attention_summary.png")
    plt.savefig(heatmap_path, dpi=100)
    plt.close()
    print(f"Saved Fallback Heatmap: {heatmap_path}")

analysis_json_path = Path("/kaggle/working/recovered_sarcasm_analysis.json")
with open(analysis_json_path, "w") as f:
    json.dump(recovered_cases, f, indent=2)
print(f"Saved Sarcasm Case Breakdown: {analysis_json_path}")

# 5. Save Prediction CSVs
for name, res in stage3_results.items():
    preds = res["predictions"]
    pred_emotions = [emotions[p] for p in preds]
    true_emotions = [emotions[t] for t in res["targets"]]
    pred_df = pd.DataFrame({
        "dialogue_id": [p[0] for p in s3_cohort_a_test_pairs],
        "utterance_id": [p[1] for p in s3_cohort_a_test_pairs],
        "predicted_emotion": pred_emotions,
        "true_emotion": true_emotions,
    })
    fname = f"/kaggle/working/v2_s3_{name.lower()}_test_predictions.csv"
    pred_df.to_csv(fname, index=False)
    print(f"Saved Prediction CSV: {fname}")

# 6. Package v2_stage3_results_bundle.zip
bundle_zip_path = Path("/kaggle/working/v2_stage3_results_bundle.zip")
print(f"\nPackaging Stage 3 Results Bundle: {bundle_zip_path.name}...")

with zipfile.ZipFile(bundle_zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
    zipf.write(summary_json_path, arcname=summary_json_path.name)
    zipf.write(comparison_csv_path, arcname=comparison_csv_path.name)
    zipf.write(heatmap_path, arcname=heatmap_path.name)
    zipf.write(analysis_json_path, arcname=analysis_json_path.name)

    for pt in Path("/kaggle/working").glob("best_v2_s3*.pt"):
        zipf.write(pt, arcname=pt.name)

    for csv_file in Path("/kaggle/working").glob("v2_s3_*_predictions.csv"):
        zipf.write(csv_file, arcname=csv_file.name)

zip_size_mb = bundle_zip_path.stat().st_size / (1024**2)
print(f"[OK] Package Complete: {bundle_zip_path.name} ({zip_size_mb:.2f} MB)")
print("Bundle Contents:")
with zipfile.ZipFile(bundle_zip_path, "r") as z:
    for info in z.infolist():
        print(f"  - {info.filename:<50} ({info.file_size / (1024**2):.2f} MB)")

print("\n[PASS] Cell 4 Complete: Stage 3 cross-attention results packaged successfully.")
'''
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [cell_4_code]})

    return nb


def main():
    target_nb = Path("notebooks/33_kaggle_v2_cross_modal_attention.ipynb")
    target_nb.parent.mkdir(parents=True, exist_ok=True)

    nb = create_notebook()
    with open(target_nb, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

    print(f"Successfully generated {target_nb} ({target_nb.stat().st_size / 1024:.2f} KB).")


if __name__ == "__main__":
    main()
