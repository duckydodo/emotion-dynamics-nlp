#!/usr/bin/env python3
"""
Generate notebooks/31_kaggle_v2_deberta_lora.ipynb for Stage 1 of V2 Multimodal Pipeline:
- LoRA fine-tuning of microsoft/deberta-v3-large on MELD train (Dev Macro F1 selection)
- Two-tier feature caching: 1024-d pooled float32 + fixed L=48 unpooled float16 tokens
- Downstream text-only DialogueRNN & DialogueGCN on 1024-d features (input dropout p=0.4)
- Canonical Cohort A evaluation (N=2,328) & 737 universal text error recovery tracking
- Selective packaging of v2_stage1_results_bundle.zip (excluding large token files)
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
        "# Emotion Dynamics: V2 Stage 1 Text Backbone Upgrade (DeBERTa-v3-Large + LoRA)\n"
        "### Fine-Tuning, Two-Tier Feature Caching & Contextual Dialogue Modeling on MELD\n"
        "**Author:** Chittaranjan Dutta (IIITDM Kurnool)  \n"
        "**Target Runtime:** Kaggle Notebook (Single GPU T4, CUDA 12.x / 13.x, Python 3.10-3.13)  \n"
        "**Canonical Benchmark:** Cohort A ($N = 2,328$ audited contiguous conversational turns)  \n"
        "\n"
        "---\n"
        "### Workflow Architecture\n"
        "1. **Environment Setup & Discovery:** Preserves PyTorch 2.x runtime (`--no-deps peft`), installs `sentencepiece` and `protobuf`, discovers MELD CSVs and companion baseline predictions.\n"
        "2. **DeBERTa-v3-Large LoRA Fine-Tuning:** Regularized PEFT LoRA ($r=8, \\alpha=16$) fine-tuning in strict FP32 with gradient checkpointing, tempered inverse-sqrt class weighting, and model selection on Dev Macro F1.\n"
        "3. **Two-Tier Feature Caching:**\n"
        "   - **Tier 1 (Pooled):** Masked mean-pooled 1024-d float32 vectors (`deberta_v3_{split}_pooled.npz`).\n"
        "   - **Tier 2 (Unpooled Tokens):** Fixed $L=48$ compact float16 token representations + uint8 masks (`deberta_v3_{split}_tokens.npz`) for Stage 3 dense cross-attention.\n"
        "4. **Downstream Context Models:** Trains `DialogueRNN` and `DialogueGCN` on 1024-d features with input dropout $p=0.4$ and evaluated on Canonical Cohort A ($N=2,328$).\n"
        "5. **Universal Error Recovery & Packaging:** Audits recovery across the 737 universal text errors and packages `/kaggle/working/v2_stage1_results_bundle.zip` (excluding large token files to preserve bandwidth).\n"
    )
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": [cell_0_md]})

    # --------------------------------------------------------------------------
    # Cell 1: Environment & Discovery
    # --------------------------------------------------------------------------
    cell_1_md = (
        "### Cell 1: Environment Setup, Dependencies & Dataset Discovery\n"
        "Installs PEFT cleanly without downgrading PyTorch (`--no-deps peft`), configures GPU compute, and recursively locates MELD CSVs and companion baseline prediction files."
    )
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": [cell_1_md]})

    cell_1_code = '''# Cell 1: Environment Setup & Automated Discovery
import os
import sys
import subprocess
from pathlib import Path
import json
import time

print("=" * 70)
print("STAGE 1 CELL 1: DEPENDENCY SETUP & RESOURCE DISCOVERY")
print("=" * 70)

# 1. Uninstall torchao (if present) to prevent torchao 0.10.0 PEFT crash on Kaggle, then install PEFT & Tokenizers
print("\\n[1/3] Installing PEFT and Tokenizer Dependencies...")
try:
    subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "peft"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "sentencepiece", "protobuf"])
    print("  [OK] Successfully configured PEFT, sentencepiece, protobuf without torchao conflict.")
except Exception as e:
    print(f"  [WARN] Pip install error: {e}")


import torch
import transformers
import peft
import numpy as np
import pandas as pd

print(f"\\nPyTorch Version:      {torch.__version__}")
print(f"Transformers Version: {transformers.__version__}")
print(f"PEFT Version:         {peft.__version__}")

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
print("\\n[2/3] Scanning /kaggle/input and Workspace for Datasets...")
search_roots = ["/kaggle/input", "./data", "../data", ".", "/workspace/data"]

meld_csvs = {}
companion_files = {}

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

for root in search_roots:
    p_root = Path(root)
    if not p_root.exists():
        continue
    for path in p_root.rglob("*"):
        if path.name.startswith("._") or ".Trash" in path.parts:
            continue
        # Check CSVs
        for split, fname in target_csvs.items():
            if split not in meld_csvs and path.name.lower() == fname.lower() and path.is_file():
                meld_csvs[split] = path.resolve()
        # Check companions
        for cname in target_companions:
            if cname not in companion_files and path.name.lower() == cname.lower() and path.is_file():
                companion_files[cname] = path.resolve()

print("Discovered MELD Split CSVs:")
for split in ["train", "dev", "test"]:
    p = meld_csvs.get(split)
    print(f"  {split.upper():<5}: {p if p else 'NOT FOUND'}")

print("\\nDiscovered Companion Baseline Files:")
for cname in target_companions:
    p = companion_files.get(cname)
    print(f"  {cname:<42}: {p if p else 'NOT FOUND'}")

assert "train" in meld_csvs and "dev" in meld_csvs and "test" in meld_csvs, (
    f"Missing required MELD CSVs! Found: {list(meld_csvs.keys())}"
)

print("\\n[PASS] Cell 1 Complete: Environment verified and datasets discovered.")
'''
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [cell_1_code]})

    # --------------------------------------------------------------------------
    # Cell 2: DeBERTa-v3-large LoRA Fine-Tuning
    # --------------------------------------------------------------------------
    cell_2_md = (
        "### Cell 2: LoRA Fine-Tuning of `microsoft/deberta-v3-large`\n"
        "Constructs regularized PEFT LoRA adapters on attention projections (`query_proj`, `value_proj`), executes training in strict FP32 with gradient checkpointing, applies tempered inverse-sqrt class weighting, and selects the optimal checkpoint strictly on Dev Macro F1."
    )
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": [cell_2_md]})

    cell_2_code = '''# Cell 2: LoRA Fine-Tuning of microsoft/deberta-v3-large
import math
import random
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model, TaskType

# Defensive runtime guard against peft + torchao incompatibility
try:
    import peft.import_utils
    peft.import_utils.is_torchao_available = lambda *args, **kwargs: False
except Exception:
    pass
try:
    import peft.tuners.lora.torchao
    peft.tuners.lora.torchao.is_torchao_available = lambda *args, **kwargs: False
except Exception:
    pass

print("=" * 70)
print("STAGE 1 CELL 2: DeBERTa-v3-large LoRA FINE-TUNING")
print("=" * 70)

# Set random seeds for reproducible fine-tuning
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Canonical 7 Ekman emotions
EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
LABEL_TO_ID = {e: i for i, e in enumerate(EMOTIONS)}
ID_TO_LABEL = {i: e for i, e in enumerate(EMOTIONS)}

MODEL_NAME = "microsoft/deberta-v3-large"
print(f"Loading Base Tokenizer & Model: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
base_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=7)

# Enable input gradients and gradient checkpointing for LoRA backward compatibility
base_model.enable_input_require_grads()
base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

# Dynamically inspect named modules for attention projections
module_names = [name for name, _ in base_model.named_modules()]
has_query = any("query_proj" in name for name in module_names)
has_value = any("value_proj" in name for name in module_names)
print(f"Module Inspection - query_proj present: {has_query}, value_proj present: {has_value}")
assert has_query and has_value, "Expected query_proj and value_proj in DeBERTa attention layers!"

modules_to_save = [m for m in ["classifier", "pooler"] if hasattr(base_model, m)]

# Construct regularized LoRA configuration
peft_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=8,
    lora_alpha=16,
    lora_dropout=0.1,
    target_modules=["query_proj", "value_proj"],
    modules_to_save=modules_to_save if modules_to_save else None,
)
model = get_peft_model(base_model, peft_config)
model.to(device)


trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"LoRA Trainable Parameters: {trainable_params:,} / {total_params:,} ({trainable_params / total_params * 100:.2f}%)")

# Dataset class
class MELDTextDataset(Dataset):
    def __init__(self, csv_path):
        df = pd.read_csv(csv_path)
        col_map = {c.lower(): c for c in df.columns}
        text_col = col_map.get("utterance") or col_map.get("text")
        emo_col = col_map.get("emotion")
        dia_col = col_map.get("dialogue_id")
        utt_col = col_map.get("utterance_id")
        spk_col = col_map.get("speaker")

        self.texts = df[text_col].astype(str).tolist()
        self.labels = [LABEL_TO_ID[e.strip().lower()] for e in df[emo_col]]
        self.dialogue_ids = df[dia_col].astype(int).tolist()
        self.utterance_ids = df[utt_col].astype(int).tolist()
        self.speakers = df[spk_col].astype(str).tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return {
            "text": self.texts[idx],
            "label": self.labels[idx],
            "dialogue_id": self.dialogue_ids[idx],
            "utterance_id": self.utterance_ids[idx],
            "speaker": self.speakers[idx],
        }

def make_collate_fn(tok, max_len=128):
    def collate_fn(batch):
        texts = [item["text"] for item in batch]
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": labels,
            "dialogue_ids": [item["dialogue_id"] for item in batch],
            "utterance_ids": [item["utterance_id"] for item in batch],
            "speakers": [item["speaker"] for item in batch],
            "texts": texts,
        }
    return collate_fn

train_dataset = MELDTextDataset(meld_csvs["train"])
dev_dataset = MELDTextDataset(meld_csvs["dev"])
test_dataset = MELDTextDataset(meld_csvs["test"])

collate = make_collate_fn(tokenizer, max_len=128)
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=collate)
dev_loader = DataLoader(dev_dataset, batch_size=16, shuffle=False, collate_fn=collate)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, collate_fn=collate)

# Compute tempered inverse-sqrt class weights: w_c = (N / count_c) ** 0.5 normalized to mean 1.0
train_labels_arr = np.array(train_dataset.labels)
class_counts = np.bincount(train_labels_arr, minlength=7).astype(np.float32)
N_total = float(len(train_labels_arr))
s_c = np.sqrt(N_total / class_counts)
tempered_weights = s_c / np.mean(s_c)
print(f"\\nTempered Inverse-Sqrt Class Weights (mean 1.0):")
for emo, w in zip(EMOTIONS, tempered_weights):
    print(f"  {emo:<10}: {w:.4f} (count={int(class_counts[LABEL_TO_ID[emo]])})")

loss_weights_tensor = torch.tensor(tempered_weights, dtype=torch.float32, device=device)
loss_fn = torch.nn.CrossEntropyLoss(weight=loss_weights_tensor, label_smoothing=0.05)

# Hyperparameters
NUM_EPOCHS = 4
GRAD_ACCUM_STEPS = 4  # Effective batch size = 8 * 4 = 32
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.01

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

total_steps = (len(train_loader) // GRAD_ACCUM_STEPS) * NUM_EPOCHS
warmup_steps = int(0.1 * total_steps)
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps
)

print(f"\\nTraining Schedule: {NUM_EPOCHS} Epochs | Total Steps: {total_steps} | Warmup Steps: {warmup_steps}")

BEST_CHECKPOINT_DIR = Path("/kaggle/working/best_deberta_lora")
BEST_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
best_dev_macro_f1 = -1.0
history = []

for epoch in range(1, NUM_EPOCHS + 1):
    model.train()
    total_train_loss = 0.0
    optimizer.zero_grad()
    start_time = time.time()

    for step, batch in enumerate(train_loader, start=1):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        # STRICT FP32 - no fp16 autocast to prevent overflow on T4
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = loss_fn(outputs.logits, labels)
        loss = loss / GRAD_ACCUM_STEPS
        loss.backward()

        total_train_loss += loss.item() * GRAD_ACCUM_STEPS

        if step % GRAD_ACCUM_STEPS == 0 or step == len(train_loader):
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

    avg_train_loss = total_train_loss / len(train_loader)

    # Dev Evaluation
    model.eval()
    dev_preds = []
    dev_targets = []
    with torch.no_grad():
        for batch in dev_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = outputs.logits.argmax(dim=-1).cpu().tolist()
            dev_preds.extend(preds)
            dev_targets.extend(batch["labels"].tolist())

    dev_acc = accuracy_score(dev_targets, dev_preds)
    dev_macro = f1_score(dev_targets, dev_preds, average="macro", zero_division=0)
    dev_weighted = f1_score(dev_targets, dev_preds, average="weighted", zero_division=0)
    per_class = f1_score(dev_targets, dev_preds, average=None, zero_division=0)

    fear_idx = LABEL_TO_ID["fear"]
    disgust_idx = LABEL_TO_ID["disgust"]
    fear_f1 = per_class[fear_idx]
    disgust_f1 = per_class[disgust_idx]

    epoch_time = time.time() - start_time
    print(f"Epoch {epoch:02d}/{NUM_EPOCHS:02d} [{epoch_time:.1f}s]: "
          f"Train Loss = {avg_train_loss:.4f} | "
          f"Dev Acc = {dev_acc*100:.2f}% | "
          f"Dev Macro F1 = {dev_macro*100:.2f}% | "
          f"Fear F1 = {fear_f1*100:.2f}% | "
          f"Disgust F1 = {disgust_f1*100:.2f}%")

    history.append({
        "epoch": epoch,
        "train_loss": avg_train_loss,
        "dev_accuracy": dev_acc,
        "dev_macro_f1": dev_macro,
        "dev_weighted_f1": dev_weighted,
        "fear_f1": fear_f1,
        "disgust_f1": disgust_f1,
    })

    if dev_macro > best_dev_macro_f1:
        best_dev_macro_f1 = dev_macro
        print(f"  >>> New Best Dev Macro F1 ({best_dev_macro_f1*100:.2f}%). Saving LoRA adapter checkpoint...")
        model.save_pretrained(str(BEST_CHECKPOINT_DIR))
        tokenizer.save_pretrained(str(BEST_CHECKPOINT_DIR))

print(f"\\n[OK] Fine-tuning Complete. Optimal Dev Macro F1: {best_dev_macro_f1*100:.2f}%")
print(f"Saved Checkpoint Directory: {BEST_CHECKPOINT_DIR}")
'''
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [cell_2_code]})

    # --------------------------------------------------------------------------
    # Cell 3: Two-Tier Feature Caching
    # --------------------------------------------------------------------------
    cell_3_md = (
        "### Cell 3: Two-Tier Feature Caching (Pooled 1024-d + Unpooled Tokens L=48)\n"
        "Reloads the best LoRA checkpoint in evaluation mode, performs zero-grad inference across train/dev/test splits in CSV order, and extracts:\n"
        "1. **Tier 1 (Pooled):** Masked mean-pooled 1024-d `float32` vectors (`v2_features/deberta_v3_{split}_pooled.npz`).\n"
        "2. **Tier 2 (Unpooled Tokens):** Fixed $L=48$ compact `float16` representations + `uint8` attention masks (`v2_features/deberta_v3_{split}_tokens.npz`) for Stage 3 cross-attention."
    )
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": [cell_3_md]})

    cell_3_code = '''# Cell 3: Two-Tier Feature Extraction & Caching
from peft import PeftModel

print("=" * 70)
print("STAGE 1 CELL 3: TWO-TIER FEATURE CACHING (POOLED + UNPOOLED TOKENS)")
print("=" * 70)

# Reload best LoRA checkpoint in clean evaluation mode
print(f"Loading best checkpoint from: {BEST_CHECKPOINT_DIR}")
eval_base = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=7)
eval_model = PeftModel.from_pretrained(eval_base, str(BEST_CHECKPOINT_DIR))
eval_model.to(device)
eval_model.eval()

FEATURES_DIR = Path("/kaggle/working/v2_features")
FEATURES_DIR.mkdir(parents=True, exist_ok=True)

def pad_truncate_tokens(hidden_states, attention_mask, max_len=48):
    """
    Pad or truncate token sequences to fixed max_len=48.
    hidden_states: (B, L, 1024) float32 numpy array
    attention_mask: (B, L) numpy array
    Returns:
      tokens: (B, max_len, 1024) float16 numpy array
      mask: (B, max_len) uint8 numpy array
    """
    B, L, D = hidden_states.shape
    tokens = np.zeros((B, max_len, D), dtype=np.float16)
    mask = np.zeros((B, max_len), dtype=np.uint8)

    copy_len = min(L, max_len)
    tokens[:, :copy_len, :] = hidden_states[:, :copy_len, :].astype(np.float16)
    mask[:, :copy_len] = attention_mask[:, :copy_len].astype(np.uint8)
    return tokens, mask

split_datasets = {
    "train": train_dataset,
    "dev": dev_dataset,
    "test": test_dataset,
}

cached_features = {}
standalone_test_preds = []
standalone_test_targets = []

for split in ["train", "dev", "test"]:
    print(f"\\nExtracting representations for split: {split.upper()} ({len(split_datasets[split])} utterances)...")
    loader = DataLoader(split_datasets[split], batch_size=16, shuffle=False, collate_fn=collate)

    pooled_list = []
    tokens_list = []
    token_masks_list = []
    dia_ids_list = []
    utt_ids_list = []
    labels_list = []
    speakers_list = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = eval_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            last_h = outputs.hidden_states[-1]  # (B, L, 1024)

            # 1. Masked Mean-Pooling -> (B, 1024) float32
            mask_exp = attention_mask.unsqueeze(-1).float()
            sum_h = torch.sum(last_h * mask_exp, dim=1)
            sum_m = torch.clamp(mask_exp.sum(dim=1), min=1e-9)
            pooled = (sum_h / sum_m).cpu().float().numpy()

            # 2. Fixed L=48 Token Padding/Truncation -> (B, 48, 1024) float16
            last_h_np = last_h.cpu().float().numpy()
            att_mask_np = attention_mask.cpu().numpy()
            toks_np, t_mask_np = pad_truncate_tokens(last_h_np, att_mask_np, max_len=48)

            pooled_list.append(pooled)
            tokens_list.append(toks_np)
            token_masks_list.append(t_mask_np)
            dia_ids_list.extend(batch["dialogue_ids"])
            utt_ids_list.extend(batch["utterance_ids"])
            labels_list.extend(batch["labels"].tolist())
            speakers_list.extend(batch["speakers"])

            if split == "test":
                preds = outputs.logits.argmax(dim=-1).cpu().tolist()
                standalone_test_preds.extend(preds)
                standalone_test_targets.extend(batch["labels"].tolist())

    all_pooled = np.concatenate(pooled_list, axis=0).astype(np.float32)
    all_tokens = np.concatenate(tokens_list, axis=0).astype(np.float16)
    all_token_masks = np.concatenate(token_masks_list, axis=0).astype(np.uint8)
    all_dia_ids = np.array(dia_ids_list, dtype=np.int32)
    all_utt_ids = np.array(utt_ids_list, dtype=np.int32)
    all_labels = np.array(labels_list, dtype=np.int64)
    all_speakers = np.array(speakers_list, dtype=object)

    # Assert integrity: zero NaNs or Infs
    assert not np.isnan(all_pooled).any(), f"NaN detected in {split} pooled features!"
    assert not np.isinf(all_pooled).any(), f"Inf detected in {split} pooled features!"
    assert not np.isnan(all_tokens).any(), f"NaN detected in {split} token features!"
    assert not np.isinf(all_tokens).any(), f"Inf detected in {split} token features!"

    print(f"  Pooled Shape: {all_pooled.shape} ({all_pooled.dtype})")
    print(f"  Tokens Shape: {all_tokens.shape} ({all_tokens.dtype}) + Mask: {all_token_masks.shape}")

    # Save Tier 1 (Pooled) NPZ
    pooled_file = FEATURES_DIR / f"deberta_v3_{split}_pooled.npz"
    np.savez(
        pooled_file,
        features=all_pooled,
        dialogue_ids=all_dia_ids,
        utterance_ids=all_utt_ids,
        labels=all_labels,
        speakers=all_speakers
    )
    p_size_mb = pooled_file.stat().st_size / (1024**2)

    # Save Tier 2 (Unpooled Tokens) NPZ (Compressed)
    tokens_file = FEATURES_DIR / f"deberta_v3_{split}_tokens.npz"
    np.savez_compressed(
        tokens_file,
        tokens=all_tokens,
        attention_mask=all_token_masks,
        dialogue_ids=all_dia_ids,
        utterance_ids=all_utt_ids,
        labels=all_labels,
        speakers=all_speakers
    )
    t_size_mb = tokens_file.stat().st_size / (1024**2)

    print(f"  Saved Tier 1 (Pooled): {pooled_file.name} ({p_size_mb:.2f} MB)")
    print(f"  Saved Tier 2 (Tokens): {tokens_file.name} ({t_size_mb:.2f} MB)")

    cached_features[split] = {
        "features": all_pooled,
        "dialogue_ids": all_dia_ids,
        "utterance_ids": all_utt_ids,
        "labels": all_labels,
        "speakers": all_speakers,
    }

print("\\n[PASS] Cell 3 Complete: Two-tier features successfully extracted, audited and cached.")
'''
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [cell_3_code]})

    # --------------------------------------------------------------------------
    # Cell 4: Downstream Context Models on 1024-d Features
    # --------------------------------------------------------------------------
    cell_4_md = (
        "### Cell 4: Downstream Text-Only `DialogueRNN` & `DialogueGCN` (1024-d Features)\n"
        "Constructs multi-turn conversational dialogue sequences from the cached 1024-d features, trains `DialogueRNN` and `DialogueGCN` with explicit input dropout regularization ($p=0.4$), selects checkpoints on Dev Macro F1, and evaluates all models on Canonical Cohort A ($N=2,328$)."
    )
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": [cell_4_md]})

    cell_4_code = '''# Cell 4: Downstream Context Modeling on 1024-d DeBERTa Features
import torch.nn as nn
import torch.nn.functional as F

print("=" * 70)
print("STAGE 1 CELL 4: DOWNSTREAM CONTEXT MODELS (1024-d DialogueRNN & DialogueGCN)")
print("=" * 70)

# Build Dialogue Sequences from cached 1024-d pooled features
def build_dialogue_sequences(data_dict, split_name="train"):
    feats = data_dict["features"]
    dia_ids = data_dict["dialogue_ids"]
    utt_ids = data_dict["utterance_ids"]
    lbls = data_dict["labels"]
    spks = data_dict["speakers"]

    dialogues = []
    cohort_a_pairs = []

    unique_dias = []
    seen = set()
    for d in dia_ids:
        if d not in seen:
            seen.add(d)
            unique_dias.append(d)

    for d_id in unique_dias:
        mask = (dia_ids == d_id)
        d_feats = torch.tensor(feats[mask], dtype=torch.float32)
        d_utts = utt_ids[mask]
        d_lbls = torch.tensor(lbls[mask], dtype=torch.long)
        d_spks = spks[mask]

        # Sort by utterance_id
        order = np.argsort(d_utts)
        d_feats = d_feats[order]
        d_utts = d_utts[order]
        d_lbls = d_lbls[order]
        d_spks = d_spks[order]

        # Derive local party IDs (0..P-1)
        speaker_to_party = {}
        party_ids = []
        for s in d_spks:
            if s not in speaker_to_party:
                speaker_to_party[s] = len(speaker_to_party)
            party_ids.append(speaker_to_party[s])
        d_party = torch.tensor(party_ids, dtype=torch.long)

        # Canonical Cohort A condition: target_index >= 1 and contiguous turn (u_t == u_{t-1} + 1)
        cohort_mask = torch.zeros(len(d_utts), dtype=torch.bool)
        for t in range(1, len(d_utts)):
            if d_utts[t] == d_utts[t - 1] + 1:
                cohort_mask[t] = True
                if split_name == "test":
                    cohort_a_pairs.append((int(d_id), int(d_utts[t])))

        dialogues.append({
            "dialogue_id": int(d_id),
            "features": d_feats,
            "party_ids": d_party,
            "labels": d_lbls,
            "speakers": list(d_spks),
            "utterance_ids": d_utts,
            "cohort_a_mask": cohort_mask,
            "length": len(d_utts),
        })

    return dialogues, cohort_a_pairs

train_dialogues, _ = build_dialogue_sequences(cached_features["train"], "train")
dev_dialogues, _ = build_dialogue_sequences(cached_features["dev"], "dev")
test_dialogues, cohort_a_test_pairs = build_dialogue_sequences(cached_features["test"], "test")

cohort_a_turns = sum(d["cohort_a_mask"].sum().item() for d in test_dialogues)
print(f"Dialogue Sequences Built:")
print(f"  Train Dialogues: {len(train_dialogues)}")
print(f"  Dev Dialogues:   {len(dev_dialogues)}")
print(f"  Test Dialogues:  {len(test_dialogues)} (Cohort A turns = {cohort_a_turns}, Expected: 2328)")
assert cohort_a_turns == 2328, f"Expected 2328 Cohort A test turns, got {cohort_a_turns}"

# ------------------------------------------------------------------------------
# Model 1: DialogueRNN for 1024-d Features with Input Dropout p=0.4
# ------------------------------------------------------------------------------
class V2DialogueRNN(nn.Module):
    def __init__(self, input_dim=1024, projected_dim=256, global_dim=128, party_dim=128, emotion_dim=64, num_classes=7, input_dropout=0.4, dropout=0.2):
        super().__init__()
        self.input_dropout = nn.Dropout(input_dropout)
        self.input_proj = nn.Linear(input_dim, projected_dim)
        self.layer_norm = nn.LayerNorm(projected_dim)
        self.dropout = nn.Dropout(dropout)

        self.global_gru = nn.GRUCell(projected_dim + party_dim, global_dim)
        self.context_attn = nn.Linear(global_dim, global_dim, bias=False)

        self.party_gru = nn.GRUCell(projected_dim + global_dim, party_dim)
        self.emotion_attn = nn.Linear(party_dim, emotion_dim, bias=False)

        self.emotion_gru = nn.GRUCell(party_dim + emotion_dim, emotion_dim)
        self.fc1 = nn.Linear(emotion_dim, 64)
        self.fc2 = nn.Linear(64, num_classes)

        self.global_dim = global_dim
        self.party_dim = party_dim
        self.emotion_dim = emotion_dim

    def forward(self, dia):
        features = self.input_dropout(dia["features"].to(device))
        party_ids = dia["party_ids"].to(device)
        T, D = features.shape

        proj = self.dropout(self.layer_norm(self.input_proj(features)))
        num_parties = int(party_ids.max().item()) + 1 if party_ids.numel() > 0 else 1

        g_t = torch.zeros(self.global_dim, device=device)
        q_parties = [torch.zeros(self.party_dim, device=device) for _ in range(num_parties)]
        e_parties = [torch.zeros(self.emotion_dim, device=device) for _ in range(num_parties)]

        all_g = []
        all_e = [[] for _ in range(num_parties)]
        logits_list = []

        for t in range(T):
            u_t = proj[t]
            p_t = int(party_ids[t].item())
            q_prev = q_parties[p_t]

            # Global context update
            g_in = torch.cat([u_t, q_prev], dim=-1).unsqueeze(0)
            g_t = self.global_gru(g_in, g_t.unsqueeze(0)).squeeze(0)
            all_g.append(g_t)

            # Context attention
            past_g = torch.stack(all_g, dim=0)
            scores = torch.mv(past_g, self.context_attn(g_t))
            alpha = torch.softmax(scores, dim=0)
            c_t = torch.sum(alpha.unsqueeze(-1) * past_g, dim=0)

            # Party state update
            q_in = torch.cat([u_t, c_t], dim=-1).unsqueeze(0)
            q_t = self.party_gru(q_in, q_prev.unsqueeze(0)).squeeze(0)
            q_parties[p_t] = q_t

            # Emotion attention
            if len(all_e[p_t]) > 0:
                past_e = torch.stack(all_e[p_t], dim=0)
                e_scores = torch.mv(past_e, self.emotion_attn(q_t))
                beta = torch.softmax(e_scores, dim=0)
                c_e = torch.sum(beta.unsqueeze(-1) * past_e, dim=0)
            else:
                c_e = torch.zeros(self.emotion_dim, device=device)

            e_prev = e_parties[p_t]
            e_in = torch.cat([q_t, c_e], dim=-1).unsqueeze(0)
            e_t = self.emotion_gru(e_in, e_prev.unsqueeze(0)).squeeze(0)
            e_parties[p_t] = e_t
            all_e[p_t].append(e_t)

            h_t = torch.relu(self.fc1(e_t))
            logit_t = self.fc2(h_t)
            logits_list.append(logit_t)

        return torch.stack(logits_list, dim=0)

# ------------------------------------------------------------------------------
# Model 2: DialogueGCN for 1024-d Features with Input Dropout p=0.4
# ------------------------------------------------------------------------------
class RGCNLayer(nn.Module):
    def __init__(self, in_features, out_features, num_relations=2):
        super().__init__()
        self.num_relations = num_relations
        self.w_rel = nn.Parameter(torch.empty(num_relations, in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.attn_proj = nn.Linear(in_features, in_features, bias=False)
        nn.init.xavier_uniform_(self.w_rel)

    def forward(self, h, adj, rel_mask):
        proj = self.attn_proj(h)
        scores = torch.matmul(h, proj.transpose(-1, -2))
        scores = scores.masked_fill(~adj.bool(), -1e9)
        alpha = torch.softmax(scores, dim=-1)
        alpha = alpha.masked_fill(~adj.bool(), 0.0)

        out = torch.zeros_like(h)
        for r in range(self.num_relations):
            w_r = self.w_rel[r]
            r_mask = rel_mask[r]
            weighted_adj = alpha * r_mask
            h_trans = torch.matmul(h, w_r)
            out = out + torch.matmul(weighted_adj, h_trans)

        return torch.relu(out + self.bias)

class V2DialogueGCN(nn.Module):
    def __init__(self, input_dim=1024, hidden_dim=128, num_classes=7, input_dropout=0.4, dropout=0.1, window_past=10, window_future=10):
        super().__init__()
        self.input_dropout = nn.Dropout(input_dropout)
        self.bigru = nn.GRU(input_dim, hidden_dim // 2, batch_first=True, bidirectional=True)
        self.rgcn1 = RGCNLayer(hidden_dim, hidden_dim, num_relations=2)
        self.rgcn2 = RGCNLayer(hidden_dim, hidden_dim, num_relations=2)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.window_past = window_past
        self.window_future = window_future

    def build_graph(self, party_ids):
        T = len(party_ids)
        adj = torch.zeros(T, T, device=device)
        rel_mask = torch.zeros(2, T, T, device=device)
        for i in range(T):
            start = max(0, i - self.window_past)
            end = min(T, i + self.window_future + 1)
            for j in range(start, end):
                adj[i, j] = 1.0
                if party_ids[i] == party_ids[j]:
                    rel_mask[0, i, j] = 1.0  # Intra-speaker
                else:
                    rel_mask[1, i, j] = 1.0  # Inter-speaker
        return adj, rel_mask

    def forward(self, dia):
        features = self.input_dropout(dia["features"].to(device))
        party_ids = dia["party_ids"].to(device)

        h, _ = self.bigru(features.unsqueeze(0))
        h = h.squeeze(0)
        adj, rel_mask = self.build_graph(party_ids)
        h = self.rgcn1(h, adj, rel_mask)
        h = self.rgcn2(h, adj, rel_mask)
        h = self.dropout(h)
        return self.classifier(h)

# Training & Evaluation Engine for Context Models
def train_and_eval_context_model(name, model, epochs=15, lr=1e-4):
    print(f"\\n--- Training {name} on 1024-d DeBERTa-v3 Features ---")
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    # Strictly avoid verbose flag in ReduceLROnPlateau (deprecated / removed in PyTorch 2.11)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    loss_f = nn.CrossEntropyLoss(weight=loss_weights_tensor, label_smoothing=0.05)

    best_dev_macro = -1.0
    best_state_path = Path(f"/kaggle/working/best_{name.lower()}.pt")

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        random.shuffle(train_dialogues)

        for dia in train_dialogues:
            opt.zero_grad()
            logits = model(dia)
            loss = loss_f(logits, dia["labels"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            total_loss += loss.item()

        # Dev evaluation
        model.eval()
        dev_preds = []
        dev_targets = []
        with torch.no_grad():
            for dia in dev_dialogues:
                logits = model(dia)
                preds = logits.argmax(dim=-1).cpu().tolist()
                dev_preds.extend(preds)
                dev_targets.extend(dia["labels"].tolist())

        dev_macro = f1_score(dev_targets, dev_preds, average="macro", zero_division=0)
        dev_acc = accuracy_score(dev_targets, dev_preds)
        sched.step(dev_macro)

        if dev_macro > best_dev_macro:
            best_dev_macro = dev_macro
            torch.save(model.state_dict(), str(best_state_path))

        if ep % 3 == 0 or ep == epochs:
            print(f"Epoch {ep:02d}/{epochs:02d} | Train Loss: {total_loss/len(train_dialogues):.4f} | Dev Acc: {dev_acc*100:.2f}% | Dev Macro F1: {dev_macro*100:.2f}% (Best: {best_dev_macro*100:.2f}%)")

    # Load best checkpoint strictly using weights_only=False
    print(f"Loading best checkpoint for {name}: {best_state_path.name}")
    model.load_state_dict(torch.load(str(best_state_path), map_location=device, weights_only=False))
    model.eval()

    # Cohort A Evaluation on Test
    cohort_preds = []
    cohort_targets = []
    with torch.no_grad():
        for dia in test_dialogues:
            logits = model(dia)
            preds = logits.argmax(dim=-1).cpu().numpy()
            mask_a = dia["cohort_a_mask"].numpy()
            targets_a = dia["labels"].numpy()
            cohort_preds.extend(preds[mask_a])
            cohort_targets.extend(targets_a[mask_a])

    cohort_preds = np.array(cohort_preds)
    cohort_targets = np.array(cohort_targets)
    assert len(cohort_preds) == 2328, f"Expected 2328 Cohort A predictions, got {len(cohort_preds)}"

    acc = accuracy_score(cohort_targets, cohort_preds)
    macro_f1 = f1_score(cohort_targets, cohort_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(cohort_targets, cohort_preds, average="weighted", zero_division=0)
    per_class = f1_score(cohort_targets, cohort_preds, average=None, zero_division=0)

    print(f"  Cohort A Accuracy:    {acc*100:.2f}%")
    print(f"  Cohort A Macro F1:    {macro_f1*100:.2f}%")
    print(f"  Cohort A Weighted F1: {weighted_f1*100:.2f}%")
    print(f"  Fear F1: {per_class[LABEL_TO_ID['fear']]*100:.2f}% | Disgust F1: {per_class[LABEL_TO_ID['disgust']]*100:.2f}%")

    return {
        "model_name": name,
        "cohort_a_accuracy": float(acc),
        "cohort_a_macro_f1": float(macro_f1),
        "cohort_a_weighted_f1": float(weighted_f1),
        "per_class_f1": {emo: float(s) for emo, s in zip(EMOTIONS, per_class)},
        "predictions": cohort_preds,
        "targets": cohort_targets,
    }

# Train both context architectures
rnn_model = V2DialogueRNN(input_dim=1024, input_dropout=0.4)
gcn_model = V2DialogueGCN(input_dim=1024, input_dropout=0.4)

stage1_results = {}
stage1_results["V2_S1_DeBERTa_DialogueRNN"] = train_and_eval_context_model("V2_S1_DeBERTa_DialogueRNN", rnn_model, epochs=15, lr=1e-4)
stage1_results["V2_S1_DeBERTa_DialogueGCN"] = train_and_eval_context_model("V2_S1_DeBERTa_DialogueGCN", gcn_model, epochs=15, lr=1e-4)

# Evaluate Standalone DeBERTa LoRA on Cohort A
print("\\n--- Evaluating Standalone DeBERTa-v3-large LoRA on Cohort A ---")
# Filter standalone test predictions to Cohort A
pair_to_idx = {pair: idx for idx, pair in enumerate(zip(cached_features["test"]["dialogue_ids"], cached_features["test"]["utterance_ids"]))}
deberta_cohort_preds = [standalone_test_preds[pair_to_idx[pair]] for pair in cohort_a_test_pairs]
deberta_cohort_targets = [standalone_test_targets[pair_to_idx[pair]] for pair in cohort_a_test_pairs]
deberta_cohort_preds = np.array(deberta_cohort_preds)
deberta_cohort_targets = np.array(deberta_cohort_targets)
assert len(deberta_cohort_preds) == 2328, f"Expected 2328 predictions, got {len(deberta_cohort_preds)}"

deb_acc = accuracy_score(deberta_cohort_targets, deberta_cohort_preds)
deb_macro = f1_score(deberta_cohort_targets, deberta_cohort_preds, average="macro", zero_division=0)
deb_weighted = f1_score(deberta_cohort_targets, deberta_cohort_preds, average="weighted", zero_division=0)
deb_per_class = f1_score(deberta_cohort_targets, deberta_cohort_preds, average=None, zero_division=0)

stage1_results["Standalone_DeBERTa_LoRA"] = {
    "model_name": "Standalone_DeBERTa_LoRA",
    "cohort_a_accuracy": float(deb_acc),
    "cohort_a_macro_f1": float(deb_macro),
    "cohort_a_weighted_f1": float(deb_weighted),
    "per_class_f1": {emo: float(s) for emo, s in zip(EMOTIONS, deb_per_class)},
    "predictions": deberta_cohort_preds,
    "targets": deberta_cohort_targets,
}

print(f"  Cohort A Accuracy:    {deb_acc*100:.2f}%")
print(f"  Cohort A Macro F1:    {deb_macro*100:.2f}%")
print(f"  Cohort A Weighted F1: {deb_weighted*100:.2f}%")
print("\\n[PASS] Cell 4 Complete: Context models trained and evaluated on Cohort A.")
'''
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [cell_4_code]})

    # --------------------------------------------------------------------------
    # Cell 5: Universal Error Recovery & Selective Packaging
    # --------------------------------------------------------------------------
    cell_5_md = (
        "### Cell 5: Universal Text Error Recovery Audit & Results Packaging\n"
        "Reconstructs the 737 universal text error mask on Cohort A, audits recovery by each Stage 1 model, saves confusion matrices and metric tables, and packages `/kaggle/working/v2_stage1_results_bundle.zip` (strictly excluding large token arrays)."
    )
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": [cell_5_md]})

    cell_5_code = '''# Cell 5: Error Recovery Analysis, Plotting & Selective Packaging
import zipfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

print("=" * 70)
print("STAGE 1 CELL 5: UNIVERSAL ERROR RECOVERY & RESULTS PACKAGING")
print("=" * 70)

# Helper for defensive column extraction
def get_col(df, candidates):
    cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols:
            return df[cols[cand.lower()]]
    raise KeyError(f"None of {candidates} found in {list(df.columns)}")

# 1. Reconstruct Canonical 737 Universal Text Error Mask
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

    for idx, (d_id, u_id) in enumerate(cohort_a_test_pairs):
        pair = (int(d_id), int(u_id))
        g = gold_map.get(pair)
        pdb = db_map.get(pair)
        prnn = rnn_map.get(pair)
        pgcn = gcn_map.get(pair)

        all_wrong = (pdb != g) and (prnn != g) and (pgcn != g)
        all_disagree = all_wrong and (pdb != prnn) and (pdb != pgcn) and (prnn != pgcn)
        if all_wrong and not all_disagree:
            universal_error_mask[idx] = True

num_universal_errors = int(universal_error_mask.sum())
print(f"Identified Universal Text Errors on Cohort A: {num_universal_errors} / 2328 (Expected: 737)")
assert num_universal_errors == 737, f"Expected 737 universal errors, got {num_universal_errors}"

# 2. Build Benchmark Comparison Table
comparison_rows = []
for name, res in stage1_results.items():
    preds = res["predictions"]
    targets = res["targets"]
    recovered = int((preds[universal_error_mask] == targets[universal_error_mask]).sum())
    res["recovered_universal_errors"] = recovered

    fear_f1 = res["per_class_f1"]["fear"]
    disgust_f1 = res["per_class_f1"]["disgust"]

    comparison_rows.append({
        "Model": name,
        "Cohort": "Cohort A (N=2,328)",
        "Backbone": "DeBERTa-v3-large (LoRA)",
        "Accuracy": res["cohort_a_accuracy"],
        "Macro F1": res["cohort_a_macro_f1"],
        "Weighted F1": res["cohort_a_weighted_f1"],
        "Fear F1": fear_f1,
        "Disgust F1": disgust_f1,
        "Recovered Universal Errors": f"{recovered} / 737 ({recovered / 737 * 100:.2f}%)",
    })

comparison_df = pd.DataFrame(comparison_rows)
comparison_csv_path = Path("/kaggle/working/v2_stage1_comparison.csv")
comparison_df.to_csv(comparison_csv_path, index=False)
print("\\n=== V2 Stage 1 Empirical Benchmark Comparison ===")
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
        for name, res in stage1_results.items()
    }
}
summary_json_path = Path("/kaggle/working/v2_stage1_summary.json")
with open(summary_json_path, "w") as f:
    json.dump(summary_payload, f, indent=2)
print(f"\\nSaved Summary JSON: {summary_json_path}")

# 4. Save Test Prediction CSVs
for name, res in stage1_results.items():
    preds = res["predictions"]
    pred_emotions = [ID_TO_LABEL[p] for p in preds]
    true_emotions = [ID_TO_LABEL[t] for t in res["targets"]]
    pred_df = pd.DataFrame({
        "dialogue_id": [p[0] for p in cohort_a_test_pairs],
        "utterance_id": [p[1] for p in cohort_a_test_pairs],
        "predicted_emotion": pred_emotions,
        "true_emotion": true_emotions,
    })
    fname = f"/kaggle/working/v2_s1_{name.lower()}_test_predictions.csv"
    pred_df.to_csv(fname, index=False)
    print(f"Saved Prediction CSV: {fname}")

# 5. Plot and Save Confusion Matrices
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, res) in zip(axes, stage1_results.items()):
    cm = confusion_matrix(res["targets"], res["predictions"], labels=list(range(7)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(7))
    ax.set_yticks(range(7))
    ax.set_xticklabels(EMOTIONS, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(EMOTIONS, fontsize=9)
    ax.set_title(f"{name}\\n(Macro F1: {res['cohort_a_macro_f1']*100:.2f}%)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    for i in range(7):
        for j in range(7):
            val = cm[i, j]
            color = "white" if val > cm.max() / 2 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=8)

plt.tight_layout()
cm_plot_path = Path("/kaggle/working/v2_stage1_confusion_matrices.png")
plt.savefig(cm_plot_path, dpi=200)
plt.close()
print(f"Saved Confusion Matrices: {cm_plot_path}")

# 6. Package v2_stage1_results_bundle.zip (EXCLUDING ~1.35 GB tokens npz files)
bundle_zip_path = Path("/kaggle/working/v2_stage1_results_bundle.zip")
print(f"\\nPackaging Results Bundle: {bundle_zip_path.name}...")

with zipfile.ZipFile(bundle_zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
    # Summary & Tables
    zipf.write(summary_json_path, arcname=summary_json_path.name)
    zipf.write(comparison_csv_path, arcname=comparison_csv_path.name)
    zipf.write(cm_plot_path, arcname=cm_plot_path.name)

    # Prediction CSVs
    for name in stage1_results.keys():
        csv_file = Path(f"/kaggle/working/v2_s1_{name.lower()}_test_predictions.csv")
        if csv_file.exists():
            zipf.write(csv_file, arcname=csv_file.name)

    # Checkpoint Weights
    for pt in Path("/kaggle/working").glob("*.pt"):
        zipf.write(pt, arcname=pt.name)

    # LoRA Adapter Weights
    for p in Path("/kaggle/working/best_deberta_lora").rglob("*"):
        if p.is_file():
            arc = str(p.relative_to("/kaggle/working"))
            zipf.write(p, arcname=arc)

    # Include ONLY Tier 1 (Pooled) NPZs (~40 MB total)
    # Strictly EXCLUDE large Tier 2 (Tokens) NPZs (~1.35 GB)
    for p_npz in Path("/kaggle/working/v2_features").glob("*_pooled.npz"):
        arc = str(p_npz.relative_to("/kaggle/working"))
        zipf.write(p_npz, arcname=arc)

zip_size_mb = bundle_zip_path.stat().st_size / (1024**2)
print(f"[OK] Package Complete: {bundle_zip_path.name} ({zip_size_mb:.2f} MB)")
print("Bundle Contents:")
with zipfile.ZipFile(bundle_zip_path, "r") as z:
    for info in z.infolist():
        print(f"  - {info.filename:<50} ({info.file_size / (1024**2):.2f} MB)")

print("\\n[NOTE] Large token files (*_tokens.npz) remain intact in /kaggle/working/v2_features/ for Stage 2 & 3 attaching.")
print("[PASS] Cell 5 Complete: All results packaged successfully.")
'''
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [cell_5_code]})

    return nb


def main():
    target_nb = Path("notebooks/31_kaggle_v2_deberta_lora.ipynb")
    target_nb.parent.mkdir(parents=True, exist_ok=True)

    nb = create_notebook()
    with open(target_nb, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

    print(f"Successfully generated {target_nb} ({target_nb.stat().st_size / 1024:.2f} KB).")


if __name__ == "__main__":
    main()
