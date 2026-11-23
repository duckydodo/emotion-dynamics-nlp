#!/usr/bin/env python3
"""
Generate notebooks/32_kaggle_v2_active_speaker_vision.ipynb for Stage 2 of V2 Multimodal Pipeline:
- Active-Speaker Face-Cropped CLIP ViT-B/32 embeddings (MTCNN + IoU tracking + mouth motion energy)
- Stage 2A: Isolated visual ablation (DistilBERT + WavLM + Speaker-Face CLIP vs V1 Full-Frame CLIP)
- Stage 2B: Cumulative upgrade (DeBERTa-v3-L + WavLM + Speaker-Face CLIP, if Stage 1 attached)
- Cohort A benchmark (N=2,328) & 737 universal error recovery analysis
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
        "# Emotion Dynamics: V2 Stage 2 Active-Speaker Visual Pipeline\n"
        "### Face-Cropped CLIP Embeddings via GPU MTCNN, IoU Tracking & Mouth Motion Energy\n"
        "**Author:** Chittaranjan Dutta (IIITDM Kurnool)  \n"
        "**Target Platform:** Kaggle Notebook (Single GPU T4, CUDA 12.x / 13.x, Python 3.10-3.13)  \n"
        "**Canonical Benchmark:** Cohort A ($N = 2,328$ audited contiguous conversational turns)  \n"
        "\n"
        "---\n"
        "### Workflow Architecture\n"
        "1. **Environment Setup & Discovery:** Installs `facenet-pytorch` without dependency conflicts (`--no-deps`), filters macOS `._*` shadow files in `.mp4` discovery, and discovers MELD CSVs, video clips, and V1 features.\n"
        "2. **Active Speaker Face Extraction & CLIP Encoding:**\n"
        "   - Samples 8 uniform RGB frames per clip via OpenCV.\n"
        "   - Detects face boxes and 5-point facial landmarks using GPU MTCNN.\n"
        "   - Tracks face candidates across consecutive frames via greedy IoU matching ($IoU \\ge 0.30$).\n"
        "   - Scores tracks using brightness z-score normalized mouth-ROI motion energy (neutralizing sitcom lighting cuts and prioritizing foreground speakers).\n"
        "   - Crops the active speaker with 20% margin, extracts 4 crops per clip, and encodes with CLIP ViT-B/32 (512-d).\n"
        "   - Enforces zero-mask policy ($mask = 0.0$) when zero valid faces are detected (no wide-shot noise injection!).\n"
        "3. **Stage 2A (Isolated Visual Ablation):** Benchmarks `DistilBERT + WavLM + Speaker-Face CLIP` directly against V1 full-frame Trimodal baselines on Cohort A.\n"
        "4. **Stage 2B (Cumulative Upgrade):** If Stage 1 DeBERTa features are attached, benchmarks `DeBERTa + WavLM + Speaker-Face CLIP`.\n"
        "5. **Packaging:** Packages results into `/kaggle/working/v2_stage2_results_bundle.zip` (leaving feature `.npz` files unpacked for Stage 3).\n"
    )
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": [cell_0_md]})

    # --------------------------------------------------------------------------
    # Cell 1: Environment & Discovery
    # --------------------------------------------------------------------------
    cell_1_md = (
        "### Cell 1: Environment Setup, Library Installation & Resource Discovery\n"
        "Installs `facenet-pytorch` with `--no-deps` to preserve PyTorch 2.x and Pillow runtimes, configures GPU device, scans `/kaggle/input/` for raw MELD `.mp4` video archives, MELD CSVs, companion text features, and pre-extracted WavLM audio features."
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
print("STAGE 2 CELL 1: DEPENDENCY SETUP & RESOURCE DISCOVERY")
print("=" * 70)

# 1. Install facenet-pytorch strictly with --no-deps and av for audio fallback
print("\\n[1/3] Installing facenet-pytorch & PyAV...")
try:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "facenet-pytorch"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "av"])
    print("  [OK] Successfully installed facenet-pytorch and av.")
except Exception as e:
    print(f"  [WARN] Pip install error: {e}")


import torch
import transformers
import numpy as np
import pandas as pd
from PIL import Image

print(f"\\nPyTorch Version:      {torch.__version__}")
print(f"Transformers Version: {transformers.__version__}")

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
print("\\n[2/3] Scanning /kaggle/input and Workspace for Raw Video & Companion Bundles...")
search_roots = ["/kaggle/input", "./data", "../data", ".", "/workspace/data"]

meld_csvs = {}
companion_files = {}
audio_feature_files = {}
stage1_pooled_files = {}
video_path_map = {}

target_csvs = {
    "train": "train_sent_emo.csv",
    "dev": "dev_sent_emo.csv",
    "test": "test_sent_emo.csv",
}

target_companions = [
    "meld_train_features.npz",
    "meld_dev_features.npz",
    "meld_test_features.npz",
    "distilbert_test_predictions.csv",
    "dialoguernn_unweighted_test_predictions.csv",
    "dialoguegcn_test_predictions.csv",
    "disagreement_taxonomy.json",
]

# Regex pattern for MELD video clips: dia{D}_utt{U}.mp4
video_pattern = re.compile(r"dia(\d+)_utt(\d+)\.mp4$", re.IGNORECASE)

video_scan_count = 0
for root in search_roots:
    p_root = Path(root)
    if not p_root.exists():
        continue
    for path in p_root.rglob("*"):
        # Strictly skip macOS AppleDouble metadata files and trash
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
                    video_scan_count += 1
            continue

        # Check CSVs
        for split, fname in target_csvs.items():
            if split not in meld_csvs and path.name.lower() == fname.lower():
                meld_csvs[split] = path.resolve()

        # Check companions
        for cname in target_companions:
            if cname not in companion_files and path.name.lower() == cname.lower():
                companion_files[cname] = path.resolve()

        # Check audio features from V1 (e.g., audio_train.npz or wavlm_train.npz)
        for split in ["train", "dev", "test"]:
            if split not in audio_feature_files and path.name.lower() in [f"audio_{split}.npz", f"wavlm_{split}.npz", f"audio_features_{split}.npz"]:
                audio_feature_files[split] = path.resolve()

        # Check Stage 1 pooled DeBERTa features (optional for Stage 2B)
        for split in ["train", "dev", "test"]:
            if split not in stage1_pooled_files and path.name.lower() == f"deberta_v3_{split}_pooled.npz":
                stage1_pooled_files[split] = path.resolve()

print(f"\\nDiscovered {len(video_path_map):,} unique MELD .mp4 video clips.")
print("Discovered MELD Split CSVs:")
for split in ["train", "dev", "test"]:
    print(f"  {split.upper():<5}: {meld_csvs.get(split, 'NOT FOUND')}")

print("\\nDiscovered Companion Text Files:")
for cname in target_companions:
    print(f"  {cname:<42}: {companion_files.get(cname, 'NOT FOUND')}")

print("\\nDiscovered Pre-extracted Audio Features (V1 WavLM):")
for split in ["train", "dev", "test"]:
    print(f"  {split.upper():<5}: {audio_feature_files.get(split, 'NOT FOUND')}")

print("\\nDiscovered Stage 1 DeBERTa-v3 Pooled Features (for Stage 2B):")
for split in ["train", "dev", "test"]:
    print(f"  {split.upper():<5}: {stage1_pooled_files.get(split, 'NOT FOUND (Will skip Stage 2B)')}")

assert "train" in meld_csvs and "dev" in meld_csvs and "test" in meld_csvs, "Missing required MELD CSVs!"
print("\\n[PASS] Cell 1 Complete: Environment verified and datasets discovered.")
'''
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [cell_1_code]})

    # --------------------------------------------------------------------------
    # Cell 2: MTCNN + ActiveSpeakerSelector + CLIP ViT-B/32 Extraction
    # --------------------------------------------------------------------------
    cell_2_md = (
        "### Cell 2: Active Speaker Face Extraction & CLIP ViT-B/32 Encoding\n"
        "Executes MTCNN face detection, greedy IoU face tracking, brightness z-score normalized mouth motion energy scoring, and margin-expanded face cropping (4 crops per utterance) across all splits. Caches features to `/kaggle/working/v2_features/video_speaker_face_{split}.npz` with strict missing-face zero masking."
    )
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": [cell_2_md]})

    cell_2_code = '''# Cell 2: MTCNN + ActiveSpeakerSelector + CLIP Face Encoding
import math
import cv2
from facenet_pytorch import MTCNN
from transformers import AutoImageProcessor, CLIPModel

print("=" * 70)
print("STAGE 2 CELL 2: ACTIVE SPEAKER EXTRACTION & CLIP FACE ENCODING")
print("=" * 70)

# Initialize MTCNN on device
print("Initializing MTCNN on active device...")
mtcnn = MTCNN(
    keep_all=True,
    min_face_size=24,
    thresholds=[0.6, 0.7, 0.7],
    device=device
)

# Initialize CLIP ViT-B/32 Model (strictly 512-d)
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
print(f"Loading CLIP Model: {CLIP_MODEL_NAME}")
image_processor = AutoImageProcessor.from_pretrained(CLIP_MODEL_NAME)
clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME)
clip_model.to(device)
clip_model.eval()

def extract_clip_visual_features(clip_model, pixel_values):
    """
    Extract strictly 512-d CLIP image features across Transformers versions.
    """
    feats = clip_model.get_image_features(pixel_values=pixel_values)
    if not isinstance(feats, torch.Tensor):
        if hasattr(feats, "image_embeds"):
            feats = feats.image_embeds
        elif hasattr(feats, "pooler_output"):
            feats = feats.pooler_output
        else:
            feats = getattr(feats, "last_hidden_state")[:, 0]
    if feats.shape[-1] == 768 and hasattr(clip_model, "visual_projection"):
        feats = clip_model.visual_projection(feats)
    assert feats.shape[-1] == 512, f"Expected 512-d CLIP features, got {feats.shape[-1]}"
    return feats


# ------------------------------------------------------------------------------
# Active Speaker Selection Algorithm
# ------------------------------------------------------------------------------
def compute_iou(box_a, box_b):
    xa = max(float(box_a[0]), float(box_b[0]))
    ya = max(float(box_a[1]), float(box_b[1]))
    xb = min(float(box_a[2]), float(box_b[2]))
    yb = min(float(box_a[3]), float(box_b[3]))

    inter_w = max(0.0, xb - xa)
    inter_h = max(0.0, yb - ya)
    inter_area = inter_w * inter_h

    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))

    union_area = area_a + area_b - inter_area
    if union_area <= 1e-6:
        return 0.0
    return inter_area / union_area

def sample_video_frames(video_path, num_frames=8):
    """Uniformly sample num_frames RGB frames using OpenCV."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return None

    frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = []
    target_idx_set = set(frame_indices)

    for f_idx in range(total_frames):
        ret, bgr_frame = cap.read()
        if not ret:
            break
        if f_idx in target_idx_set:
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            frames.append(rgb_frame)
            if len(frames) == num_frames:
                break

    cap.release()
    if len(frames) < num_frames:
        if not frames:
            return None
        while len(frames) < num_frames:
            frames.append(frames[-1].copy())

    return frames

def select_active_speaker_crops(frames, detections_per_frame, margin=0.20, num_target_crops=4):
    """
    Greedily match face bounding boxes into tracks, score via brightness-normalized
    mouth motion energy, and crop the winning active speaker with margin.
    """
    if not frames or not detections_per_frame:
        return None

    H, W = frames[0].shape[:2]
    frame_area = float(H * W)

    # 1. Multi-Frame IoU Face Tracking
    tracks = []
    for frame_idx, frame_dets in enumerate(detections_per_frame):
        if frame_idx == 0:
            for item in frame_dets:
                tracks.append([{"frame_idx": 0, "box": item[0], "landmarks": item[1], "prob": item[2]}])
            continue

        active_tracks = [t for t in tracks if t[-1]["frame_idx"] == frame_idx - 1]
        matched_track_indices = set()
        unmatched_dets = []

        for d in frame_dets:
            best_iou = -1.0
            best_t_idx = -1
            for t_idx, t in enumerate(active_tracks):
                if t_idx in matched_track_indices:
                    continue
                iou = compute_iou(d[0], t[-1]["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_t_idx = t_idx

            if best_t_idx != -1 and best_iou >= 0.30:
                active_tracks[best_t_idx].append({"frame_idx": frame_idx, "box": d[0], "landmarks": d[1], "prob": d[2]})
                matched_track_indices.add(best_t_idx)
            else:
                unmatched_dets.append({"frame_idx": frame_idx, "box": d[0], "landmarks": d[1], "prob": d[2]})

        for d in unmatched_dets:
            tracks.append([d])

    if not tracks:
        return None

    # 2. Score Tracks via Brightness-Normalized Mouth Motion Energy
    scored_tracks = []
    for track in tracks:
        K = len(track)
        mean_area = float(np.mean([(d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) for d in track]))
        track_len_factor = math.sqrt(float(K) / float(len(frames)))
        area_factor = min(1.0, math.sqrt(mean_area / max(1.0, 0.01 * frame_area)))

        if K == 1:
            score = mean_area * float(track[0]["prob"]) * 1e-4
            scored_tracks.append((score, track, mean_area))
            continue

        norm_patches = []
        for det in track:
            frame = frames[det["frame_idx"]]
            lms = det["landmarks"]
            # Landmark 3: mouth_left, Landmark 4: mouth_right
            ml, mr = lms[3], lms[4]
            cx = 0.5 * (float(ml[0]) + float(mr[0]))
            cy = 0.5 * (float(ml[1]) + float(mr[1]))
            mw = max(8.0, math.sqrt((mr[0] - ml[0])**2 + (mr[1] - ml[1])**2))

            mx1 = max(0, int(round(cx - 0.7 * mw)))
            my1 = max(0, int(round(cy - 0.45 * mw)))
            mx2 = min(W, int(round(cx + 0.7 * mw)))
            my2 = min(H, int(round(cy + 0.45 * mw)))

            if mx2 - mx1 < 2 or my2 - my1 < 2:
                patch = np.zeros((32, 32), dtype=np.float32)
            else:
                roi = frame[my1:my2, mx1:mx2]
                gray = 0.2989 * roi[:, :, 0] + 0.5870 * roi[:, :, 1] + 0.1140 * roi[:, :, 2]
                im = Image.fromarray(gray.astype(np.uint8)).resize((32, 32), resample=Image.BILINEAR)
                patch = np.asarray(im, dtype=np.float32)

            # Per-patch z-score normalization (neutralizes global lighting/sitcom flashes)
            std = float(patch.std())
            norm_patch = (patch - float(patch.mean())) / (std + 1e-5)
            norm_patches.append(norm_patch)

        diffs = [float(np.mean(np.abs(norm_patches[i] - norm_patches[i - 1]))) for i in range(1, len(norm_patches))]
        motion_energy = float(np.mean(diffs)) if diffs else 0.0
        score = motion_energy * track_len_factor * area_factor
        scored_tracks.append((score, track, mean_area))

    scored_tracks.sort(key=lambda x: x[0], reverse=True)
    best_score, best_track, best_mean_area = scored_tracks[0]

    # 3. Crop Best Track with 20% Margin
    crops = []
    for det in best_track:
        frame = frames[det["frame_idx"]]
        bx1, by1, bx2, by2 = det["box"]
        w = float(bx2 - bx1)
        h = float(by2 - by1)

        cx1 = max(0, int(round(bx1 - margin * w)))
        cy1 = max(0, int(round(by1 - margin * h)))
        cx2 = min(W, int(round(bx2 + margin * w)))
        cy2 = min(H, int(round(by2 + margin * h)))

        if (cx2 - cx1) >= 4 and (cy2 - cy1) >= 4:
            crops.append(frame[cy1:cy2, cx1:cx2])


    if not crops:
        return None

    # Pick or cycle to exactly 4 crops
    M = len(crops)
    if M >= num_target_crops:
        indices = np.linspace(0, M - 1, num_target_crops, dtype=int)
        final_crops = [crops[i] for i in indices]
    else:
        final_crops = [crops[i % M] for i in range(num_target_crops)]

    return {
        "crops": final_crops,
        "track_score": float(best_score),
        "track_length": len(best_track),
        "mean_area": best_mean_area,
    }

# ------------------------------------------------------------------------------
# Extract & Cache Features Across Splits
# ------------------------------------------------------------------------------
FEATURES_DIR = Path("/kaggle/working/v2_features")
FEATURES_DIR.mkdir(parents=True, exist_ok=True)

cached_video_features = {}

for split in ["train", "dev", "test"]:
    df = pd.read_csv(meld_csvs[split])
    col_map = {c.lower(): c for c in df.columns}
    dia_col = col_map.get("dialogue_id")
    utt_col = col_map.get("utterance_id")

    dia_ids = df[dia_col].astype(int).tolist()
    utt_ids = df[utt_col].astype(int).tolist()
    total_clips = len(dia_ids)

    print(f"\\nProcessing {split.upper()} split ({total_clips} utterances)...")

    features_list = []
    masks_list = []
    track_scores_list = []
    faces_mean_list = []

    detected_faces_count = 0
    start_time = time.time()

    for idx, (d_id, u_id) in enumerate(zip(dia_ids, utt_ids), start=1):
        v_path = video_path_map.get((d_id, u_id))
        clip_feat = np.zeros(512, dtype=np.float32)
        clip_mask = 0.0
        clip_score = 0.0
        clip_faces_num = 0.0

        if v_path is not None and v_path.exists():
            try:
                frames = sample_video_frames(v_path, num_frames=8)
                if frames is not None and len(frames) == 8:
                    # Run MTCNN face detection on sampled frames (using PIL Images)
                    pil_frames = [Image.fromarray(f) for f in frames]
                    boxes, probs, landmarks = mtcnn.detect(pil_frames, landmarks=True)
                    frame_dets = []
                    total_faces_seen = 0

                    if boxes is not None and probs is not None and landmarks is not None:
                        for f_i in range(len(frames)):
                            dets_in_f = []
                            f_boxes = boxes[f_i] if f_i < len(boxes) else None
                            f_probs = probs[f_i] if f_i < len(probs) else None
                            f_landmarks = landmarks[f_i] if f_i < len(landmarks) else None
                            if f_boxes is not None and f_probs is not None and f_landmarks is not None:
                                for b, p, lm in zip(f_boxes, f_probs, f_landmarks):
                                    if p is not None and float(p) >= 0.85 and b is not None and lm is not None:
                                        dets_in_f.append((b, lm, float(p)))
                                        total_faces_seen += 1
                            frame_dets.append(dets_in_f)
                    else:
                        frame_dets = [[] for _ in range(len(frames))]

                    clip_faces_num = float(total_faces_seen) / 8.0

                    # Run ActiveSpeakerSelector
                    selected = select_active_speaker_crops(frames, frame_dets, margin=0.20, num_target_crops=4)

                    if selected is not None and len(selected["crops"]) == 4:
                        # Encode 4 face crops with CLIP ViT-B/32 (strictly 512-d)
                        pil_crops = [Image.fromarray(c) for c in selected["crops"]]
                        inputs = image_processor(images=pil_crops, return_tensors="pt").to(device)

                        with torch.no_grad():
                            embs = extract_clip_visual_features(clip_model, inputs["pixel_values"])
                            clip_feat = embs.mean(dim=0).cpu().float().numpy()

                        assert clip_feat.shape == (512,), f"Expected (512,), got {clip_feat.shape}"
                        clip_mask = 1.0
                        clip_score = selected["track_score"]
                        detected_faces_count += 1
                    else:
                        # Zero valid faces detected: enforce mask=0.0 (NO wide-shot full frame!)
                        clip_mask = 0.0
            except Exception:
                clip_feat = np.zeros(512, dtype=np.float32)
                clip_mask = 0.0
                clip_score = 0.0


        features_list.append(clip_feat)
        masks_list.append(clip_mask)
        track_scores_list.append(clip_score)
        faces_mean_list.append(clip_faces_num)

        if idx % 500 == 0 or idx == total_clips:
            elapsed = time.time() - start_time
            det_rate = (detected_faces_count / idx) * 100.0
            avg_faces = float(np.mean(faces_mean_list))
            print(f"  [{idx:05d}/{total_clips:05d}] Active Face Detection Rate: {det_rate:.2f}% | Avg Faces/Clip: {avg_faces:.2f} ({elapsed:.1f}s)")

    features_arr = np.array(features_list, dtype=np.float32)
    masks_arr = np.array(masks_list, dtype=np.float32)
    track_scores_arr = np.array(track_scores_list, dtype=np.float32)
    faces_mean_arr = np.array(faces_mean_list, dtype=np.float32)

    assert not np.isnan(features_arr).any(), f"NaN in {split} video features!"
    assert not np.isinf(features_arr).any(), f"Inf in {split} video features!"

    save_path = FEATURES_DIR / f"video_speaker_face_{split}.npz"
    np.savez_compressed(
        save_path,
        features=features_arr,
        masks=masks_arr,
        track_scores=track_scores_arr,
        num_faces_mean=faces_mean_arr,
        dialogue_ids=np.array(dia_ids, dtype=np.int32),
        utterance_ids=np.array(utt_ids, dtype=np.int32)
    )

    size_mb = save_path.stat().st_size / (1024**2)
    print(f"Saved: {save_path.name} ({size_mb:.2f} MB) | Overall Face Detection Rate: {(masks_arr.sum() / total_clips)*100:.2f}%")

    cached_video_features[split] = {
        "features": features_arr,
        "masks": masks_arr,
        "track_scores": track_scores_arr,
        "num_faces_mean": faces_mean_arr,
        "dialogue_ids": np.array(dia_ids, dtype=np.int32),
        "utterance_ids": np.array(utt_ids, dtype=np.int32)
    }

print("\\n[PASS] Cell 2 Complete: Active speaker face representations successfully extracted and cached.")
'''
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [cell_2_code]})

    # --------------------------------------------------------------------------
    # Cell 3: Stage 2A Isolated Visual Ablation
    # --------------------------------------------------------------------------
    cell_3_md = (
        "### Cell 3: Stage 2A Isolated Visual Ablation (DistilBERT + WavLM + Speaker-Face CLIP)\n"
        "Trains Trimodal `DialogueRNN` and `DialogueGCN` on frozen DistilBERT (768-d), WavLM Base+ (768-d), and Active-Speaker Face CLIP (512-d). Evaluates on Canonical Cohort A ($N=2,328$) to directly isolate the impact of face cropping vs. V1 full-frame CLIP."
    )
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": [cell_3_md]})

    cell_3_code = '''# Cell 3: Stage 2A Visual Ablation on Canonical Cohort A
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.optim.lr_scheduler import ReduceLROnPlateau

print("=" * 70)
print("STAGE 2 CELL 3: STAGE 2A ISOLATED VISUAL ABLATION")
print("=" * 70)

# Load V1 Text and Audio features
v1_text_data = {}
v1_audio_data = {}

for split in ["train", "dev", "test"]:
    txt_file = companion_files.get(f"meld_{split}_features.npz")
    assert txt_file is not None, f"Missing meld_{split}_features.npz in companion bundle!"
    v1_text_data[split] = np.load(txt_file, allow_pickle=True)

    # Audio features from V1
    aud_file = audio_feature_files.get(split)
    if aud_file is not None and aud_file.exists():
        v1_audio_data[split] = np.load(aud_file, allow_pickle=True)

# If any split is missing pre-extracted audio, extract using WavLM on raw video clips if available
missing_audio = [s for s in ["train", "dev", "test"] if s not in v1_audio_data]
if missing_audio and len(video_path_map) > 0:
    print(f"\\n[INFO] Extracting WavLM (768-d) fallback for missing audio splits: {missing_audio}...")
    try:
        import av
        from transformers import AutoFeatureExtractor, AutoModel
        wavlm_fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
        wavlm_model = AutoModel.from_pretrained("microsoft/wavlm-base-plus")
        wavlm_model.to(device)
        wavlm_model.eval()

        for split in missing_audio:
            df = pd.read_csv(meld_csvs[split])
            col_m = {c.lower(): c for c in df.columns}
            dias = df[col_m["dialogue_id"]].astype(int).tolist()
            utts = df[col_m["utterance_id"]].astype(int).tolist()
            feats_list = []
            masks_list = []

            for d_id, u_id in zip(dias, utts):
                v_path = video_path_map.get((d_id, u_id))
                feat = np.zeros(768, dtype=np.float32)
                mask = 0.0
                if v_path and v_path.exists():
                    try:
                        container = av.open(str(v_path))
                        if container.streams.audio:
                            resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
                            audio_frames = []
                            for packet in container.demux(container.streams.audio[0]):
                                for frame in packet.decode():
                                    for rf in resampler.resample(frame):
                                        audio_frames.append(rf.to_ndarray())
                            if audio_frames:
                                raw_samples = np.concatenate(audio_frames, axis=1).squeeze().astype(np.float32) / 32768.0
                                if len(raw_samples) >= 400:
                                    inputs = wavlm_fe(raw_samples, sampling_rate=16000, return_tensors="pt")
                                    with torch.no_grad():
                                        h = wavlm_model(inputs["input_values"].to(device)).last_hidden_state
                                        feat = h.mean(dim=1).squeeze(0).cpu().float().numpy()
                                        mask = 1.0
                    except Exception:
                        pass
                feats_list.append(feat)
                masks_list.append(mask)

            v1_audio_data[split] = {
                "features": np.array(feats_list, dtype=np.float32),
                "masks": np.array(masks_list, dtype=np.float32),
            }
            print(f"  Extracted WavLM audio for {split}: {len(feats_list)} utterances (active rate: {np.mean(masks_list)*100:.1f}%)")
    except Exception as e:
        print(f"  [WARN] On-the-fly WavLM extraction error: {e}. Falling back to zeros.")

# Final fallback for any split still missing
for split in ["train", "dev", "test"]:
    if split not in v1_audio_data:
        N = len(v1_text_data[split]["features"])
        v1_audio_data[split] = {
            "features": np.zeros((N, 768), dtype=np.float32),
            "masks": np.zeros(N, dtype=np.float32),
        }


# Gated Multimodal Fusion Module
class GatedMultimodalFusion(nn.Module):
    def __init__(self, text_dim=768, audio_dim=768, video_dim=512, out_dim=256, dropout=0.3):
        super().__init__()
        self.text_proj = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, out_dim), nn.GELU(), nn.Dropout(dropout))
        self.audio_proj = nn.Sequential(nn.LayerNorm(audio_dim), nn.Linear(audio_dim, out_dim), nn.GELU(), nn.Dropout(dropout))
        self.video_proj = nn.Sequential(nn.LayerNorm(video_dim), nn.Linear(video_dim, out_dim), nn.GELU(), nn.Dropout(dropout))

        self.text_gate = nn.Linear(out_dim, out_dim)
        self.audio_gate = nn.Linear(out_dim, out_dim)
        self.video_gate = nn.Linear(out_dim, out_dim)

        self.fusion_norm = nn.LayerNorm(out_dim)
        self.fusion_mlp = nn.Sequential(nn.Linear(out_dim, out_dim), nn.GELU(), nn.Dropout(dropout))

    def forward(self, text, audio, video, audio_mask, video_mask):
        h_t = self.text_proj(text)
        h_a = self.audio_proj(audio)
        h_v = self.video_proj(video)

        g_t = torch.sigmoid(self.text_gate(h_t))
        g_a = torch.sigmoid(self.audio_gate(h_a)) * audio_mask.unsqueeze(-1)
        g_v = torch.sigmoid(self.video_gate(h_v)) * video_mask.unsqueeze(-1)

        fused = g_t * h_t + g_a * h_a + g_v * h_v
        active_counts = 1.0 + audio_mask.unsqueeze(-1) + video_mask.unsqueeze(-1)
        scaled_fused = fused / torch.sqrt(torch.clamp(active_counts, min=1.0))
        return self.fusion_norm(scaled_fused + self.fusion_mlp(scaled_fused))

# Build Multimodal Dialogue Sequences
def build_multimodal_dialogues(split):
    txt_npz = v1_text_data[split]
    aud_npz = v1_audio_data[split]
    vid_npz = cached_video_features[split]

    t_feats = txt_npz["features"]
    t_dias = txt_npz["dialogue_ids"]
    t_utts = txt_npz["utterance_ids"]
    t_lbls = txt_npz["labels"]
    t_spks = txt_npz["speakers"]

    a_feats = aud_npz["features"]
    a_masks = aud_npz["masks"] if "masks" in aud_npz else np.ones(len(t_feats), dtype=np.float32)

    v_feats = vid_npz["features"]
    v_masks = vid_npz["masks"]

    dialogues = []
    cohort_a_pairs = []

    unique_dias = []
    seen = set()
    for d in t_dias:
        if d not in seen:
            seen.add(d)
            unique_dias.append(d)

    for d_id in unique_dias:
        m = (t_dias == d_id)
        d_utts = t_utts[m]
        order = np.argsort(d_utts)

        d_text = torch.tensor(t_feats[m][order], dtype=torch.float32)
        d_audio = torch.tensor(a_feats[m][order], dtype=torch.float32)
        d_video = torch.tensor(v_feats[m][order], dtype=torch.float32)
        d_audio_m = torch.tensor(a_masks[m][order], dtype=torch.float32)
        d_video_m = torch.tensor(v_masks[m][order], dtype=torch.float32)
        d_labels = torch.tensor(t_lbls[m][order], dtype=torch.long)
        d_spks = t_spks[m][order]
        sorted_utts = d_utts[order]

        spk_to_id = {}
        party_ids = []
        for s in d_spks:
            if s not in spk_to_id:
                spk_to_id[s] = len(spk_to_id)
            party_ids.append(spk_to_id[s])
        d_party = torch.tensor(party_ids, dtype=torch.long)

        cohort_mask = torch.zeros(len(sorted_utts), dtype=torch.bool)
        for t in range(1, len(sorted_utts)):
            if sorted_utts[t] == sorted_utts[t - 1] + 1:
                cohort_mask[t] = True
                if split == "test":
                    cohort_a_pairs.append((int(d_id), int(sorted_utts[t])))

        dialogues.append({
            "dialogue_id": int(d_id),
            "text": d_text,
            "audio": d_audio,
            "video": d_video,
            "audio_mask": d_audio_m,
            "video_mask": d_video_m,
            "party_ids": d_party,
            "labels": d_labels,
            "cohort_a_mask": cohort_mask,
            "length": len(sorted_utts),
        })

    return dialogues, cohort_a_pairs

s2a_train_dialogues, _ = build_multimodal_dialogues("train")
s2a_dev_dialogues, _ = build_multimodal_dialogues("dev")
s2a_test_dialogues, s2a_cohort_a_test_pairs = build_multimodal_dialogues("test")

assert sum(d["cohort_a_mask"].sum().item() for d in s2a_test_dialogues) == 2328

# Trimodal Dialogue Models (DialogueRNN & DialogueGCN)
class TrimodalDialogueRNN(nn.Module):
    def __init__(self, text_dim=768, audio_dim=768, video_dim=512, fusion_dim=256, global_dim=128, party_dim=128, emotion_dim=64, num_classes=7):
        super().__init__()
        self.fusion = GatedMultimodalFusion(text_dim, audio_dim, video_dim, fusion_dim)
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

    def forward(self, dia):
        u_t = self.fusion(
            dia["text"].to(device),
            dia["audio"].to(device),
            dia["video"].to(device),
            dia["audio_mask"].to(device),
            dia["video_mask"].to(device)
        )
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

        return torch.stack(logits_list, dim=0)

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
            w_r = self.w_rel[r]
            r_mask = rel_mask[r]
            out = out + torch.matmul(alpha * r_mask, torch.matmul(h, w_r))
        return torch.relu(out + self.bias)

class TrimodalDialogueGCN(nn.Module):
    def __init__(self, text_dim=768, audio_dim=768, video_dim=512, fusion_dim=256, hidden_dim=128, num_classes=7):
        super().__init__()
        self.fusion = GatedMultimodalFusion(text_dim, audio_dim, video_dim, fusion_dim)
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

    def forward(self, dia):
        u_t = self.fusion(
            dia["text"].to(device),
            dia["audio"].to(device),
            dia["video"].to(device),
            dia["audio_mask"].to(device),
            dia["video_mask"].to(device)
        )
        party_ids = dia["party_ids"].to(device)
        h, _ = self.bigru(u_t.unsqueeze(0))
        h = h.squeeze(0)
        adj, rel_mask = self.build_graph(party_ids)
        h = self.rgcn1(h, adj, rel_mask)
        h = self.rgcn2(h, adj, rel_mask)
        h = self.dropout(h)
        return self.classifier(h)

def train_s2a_model(name, model, epochs=12, lr=3e-4):
    print(f"\\n--- Training {name} (Stage 2A) ---")
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    # Strictly avoid verbose flag in ReduceLROnPlateau
    sched = ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    loss_f = nn.CrossEntropyLoss()

    best_dev_macro = -1.0
    best_path = Path(f"/kaggle/working/best_{name.lower()}.pt")

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for dia in s2a_train_dialogues:
            opt.zero_grad()
            logits = model(dia)
            loss = loss_f(logits, dia["labels"].to(device))
            loss.backward()
            opt.step()
            total_loss += loss.item()

        model.eval()
        dev_preds, dev_targets = [], []
        with torch.no_grad():
            for dia in s2a_dev_dialogues:
                preds = model(dia).argmax(dim=-1).cpu().tolist()
                dev_preds.extend(preds)
                dev_targets.extend(dia["labels"].tolist())

        dev_macro = f1_score(dev_targets, dev_preds, average="macro", zero_division=0)
        sched.step(dev_macro)

        if dev_macro > best_dev_macro:
            best_dev_macro = dev_macro
            torch.save(model.state_dict(), str(best_path))

    # Load best checkpoint strictly using weights_only=False
    model.load_state_dict(torch.load(str(best_path), map_location=device, weights_only=False))
    model.eval()

    cohort_preds, cohort_targets = [], []
    with torch.no_grad():
        for dia in s2a_test_dialogues:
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
        "cohort_a_accuracy": float(acc),
        "cohort_a_macro_f1": float(macro_f1),
        "cohort_a_weighted_f1": float(weighted_f1),
        "per_class_f1": {emo: float(s) for emo, s in zip(["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"], per_class)},
        "predictions": cohort_preds,
        "targets": cohort_targets,
    }

s2a_results = {}
s2a_results["V2_S2A_Trimodal_DialogueRNN"] = train_s2a_model("V2_S2A_Trimodal_DialogueRNN", TrimodalDialogueRNN(), epochs=12, lr=3e-4)
s2a_results["V2_S2A_Trimodal_DialogueGCN"] = train_s2a_model("V2_S2A_Trimodal_DialogueGCN", TrimodalDialogueGCN(), epochs=12, lr=3e-4)

# Print direct side-by-side comparison with V1 full-frame Trimodal baselines
print("\\n" + "="*70)
print("STAGE 2A VISUAL ABLATION: FACE-CROPPED CLIP vs V1 FULL-FRAME CLIP")
print("="*70)
v1_rnn_acc, v1_rnn_f1 = 0.607388, 0.426538
v1_gcn_acc, v1_gcn_f1 = 0.599227, 0.429428

s2a_rnn = s2a_results["V2_S2A_Trimodal_DialogueRNN"]
s2a_gcn = s2a_results["V2_S2A_Trimodal_DialogueGCN"]

print(f"DialogueRNN (Trimodal):")
print(f"  V1 Full-Frame CLIP:  Acc = {v1_rnn_acc*100:.2f}% | Macro F1 = {v1_rnn_f1*100:.2f}%")
print(f"  V2 Face-Cropped CLIP: Acc = {s2a_rnn['cohort_a_accuracy']*100:.2f}% | Macro F1 = {s2a_rnn['cohort_a_macro_f1']*100:.2f}%")
print(f"  Delta:               Acc = {(s2a_rnn['cohort_a_accuracy'] - v1_rnn_acc)*100:+.2f}% | Macro F1 = {(s2a_rnn['cohort_a_macro_f1'] - v1_rnn_f1)*100:+.2f}%")

print(f"\\nDialogueGCN (Trimodal):")
print(f"  V1 Full-Frame CLIP:  Acc = {v1_gcn_acc*100:.2f}% | Macro F1 = {v1_gcn_f1*100:.2f}%")
print(f"  V2 Face-Cropped CLIP: Acc = {s2a_gcn['cohort_a_accuracy']*100:.2f}% | Macro F1 = {s2a_gcn['cohort_a_macro_f1']*100:.2f}%")
print(f"  Delta:               Acc = {(s2a_gcn['cohort_a_accuracy'] - v1_gcn_acc)*100:+.2f}% | Macro F1 = {(s2a_gcn['cohort_a_macro_f1'] - v1_gcn_f1)*100:+.2f}%")

print("\\n[PASS] Cell 3 Complete: Stage 2A isolated visual ablation verified on Cohort A.")
'''
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [cell_3_code]})

    # --------------------------------------------------------------------------
    # Cell 4: Stage 2B Cumulative Upgrade (if Stage 1 attached)
    # --------------------------------------------------------------------------
    cell_4_md = (
        "### Cell 4: Stage 2B Cumulative Upgrade (DeBERTa-v3-L + WavLM + Speaker-Face CLIP)\n"
        "If Stage 1 pooled DeBERTa features (`deberta_v3_{split}_pooled.npz`) are attached, trains cumulative Bimodal and Trimodal `DialogueRNN` and `DialogueGCN` models with input dropout $p=0.4$ on text. If Stage 1 features are absent, logs a clear informational note and gracefully skips."
    )
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": [cell_4_md]})

    cell_4_code = '''# Cell 4: Stage 2B Cumulative Upgrade
print("=" * 70)
print("STAGE 2 CELL 4: STAGE 2B CUMULATIVE UPGRADE")
print("=" * 70)

stage1_ready = all(split in stage1_pooled_files for split in ["train", "dev", "test"])
s2b_results = {}

if not stage1_ready:
    print("[INFO] Stage 1 DeBERTa-v3 pooled features not found in /kaggle/input/.")
    print("       To run Stage 2B, attach the completed Stage 1 Kaggle notebook output.")
    print("       Skipping Stage 2B gracefully; proceeding to results packaging.")
else:
    print("[OK] Stage 1 DeBERTa-v3 pooled features detected! Running cumulative Stage 2B...")
    deberta_data = {s: np.load(stage1_pooled_files[s], allow_pickle=True) for s in ["train", "dev", "test"]}

    # Build dialogues with 1024-d text features
    def build_s2b_dialogues(split):
        t_npz = deberta_data[split]
        a_npz = v1_audio_data[split]
        v_npz = cached_video_features[split]

        t_feats = t_npz["features"]
        t_dias = t_npz["dialogue_ids"]
        t_utts = t_npz["utterance_ids"]
        t_lbls = t_npz["labels"]
        t_spks = t_npz["speakers"]

        a_feats = a_npz["features"]
        a_masks = a_npz["masks"] if "masks" in a_npz else np.ones(len(t_feats), dtype=np.float32)

        v_feats = v_npz["features"]
        v_masks = v_npz["masks"]

        dias = []
        c_pairs = []

        unique_dias = []
        seen = set()
        for d in t_dias:
            if d not in seen:
                seen.add(d)
                unique_dias.append(d)

        for d_id in unique_dias:
            m = (t_dias == d_id)
            d_utts = t_utts[m]
            order = np.argsort(d_utts)

            d_text = torch.tensor(t_feats[m][order], dtype=torch.float32)
            d_audio = torch.tensor(a_feats[m][order], dtype=torch.float32)
            d_video = torch.tensor(v_feats[m][order], dtype=torch.float32)
            d_audio_m = torch.tensor(a_masks[m][order], dtype=torch.float32)
            d_video_m = torch.tensor(v_masks[m][order], dtype=torch.float32)
            d_labels = torch.tensor(t_lbls[m][order], dtype=torch.long)
            d_spks = t_spks[m][order]
            sorted_utts = d_utts[order]

            spk_to_id = {}
            p_ids = []
            for s in d_spks:
                if s not in spk_to_id:
                    spk_to_id[s] = len(spk_to_id)
                p_ids.append(spk_to_id[s])

            cohort_mask = torch.zeros(len(sorted_utts), dtype=torch.bool)
            for t in range(1, len(sorted_utts)):
                if sorted_utts[t] == sorted_utts[t - 1] + 1:
                    cohort_mask[t] = True
                    if split == "test":
                        c_pairs.append((int(d_id), int(sorted_utts[t])))

            dias.append({
                "dialogue_id": int(d_id),
                "text": d_text,
                "audio": d_audio,
                "video": d_video,
                "audio_mask": d_audio_m,
                "video_mask": d_video_m,
                "party_ids": torch.tensor(p_ids, dtype=torch.long),
                "labels": d_labels,
                "cohort_a_mask": cohort_mask,
                "length": len(sorted_utts),
            })
        return dias, c_pairs

    s2b_train_dias, _ = build_s2b_dialogues("train")
    s2b_dev_dias, _ = build_s2b_dialogues("dev")
    s2b_test_dias, s2b_cohort_pairs = build_s2b_dialogues("test")

    # Train Trimodal models with text_dim=1024
    s2b_results["V2_S2B_Trimodal_DialogueRNN"] = train_s2a_model(
        "V2_S2B_Trimodal_DialogueRNN",
        TrimodalDialogueRNN(text_dim=1024, audio_dim=768, video_dim=512, fusion_dim=256),
        epochs=12,
        lr=3e-4
    )
    s2b_results["V2_S2B_Trimodal_DialogueGCN"] = train_s2a_model(
        "V2_S2B_Trimodal_DialogueGCN",
        TrimodalDialogueGCN(text_dim=1024, audio_dim=768, video_dim=512, fusion_dim=256),
        epochs=12,
        lr=3e-4
    )

print("\\n[PASS] Cell 4 Complete: Stage 2B execution processed.")
'''
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [cell_4_code]})

    # --------------------------------------------------------------------------
    # Cell 5: Universal Error Recovery & Selective Packaging
    # --------------------------------------------------------------------------
    cell_5_md = (
        "### Cell 5: Universal Error Recovery Analysis & Selective Packaging\n"
        "Reconstructs the 737 universal text error mask on Cohort A, audits recovery, exports confusion matrix figures and benchmark tables, and packages `/kaggle/working/v2_stage2_results_bundle.zip` (preserving face features on disk for Stage 3)."
    )
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": [cell_5_md]})

    cell_5_code = '''# Cell 5: Universal Error Recovery & Packaging
import zipfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

print("=" * 70)
print("STAGE 2 CELL 5: ERROR RECOVERY AUDIT & RESULTS PACKAGING")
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

    for idx, (d_id, u_id) in enumerate(s2a_cohort_a_test_pairs):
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
print(f"Universal Text Errors Identified on Cohort A: {num_universal_errors} / 2328 (Expected: 737)")
assert num_universal_errors == 737, f"Expected 737 errors, got {num_universal_errors}"

all_evaluated_models = dict(s2a_results)
all_evaluated_models.update(s2b_results)

# 2. Build Benchmark Comparison Table
comparison_rows = []
for name, res in all_evaluated_models.items():
    preds = res["predictions"]
    targets = res["targets"]
    recovered = int((preds[universal_error_mask] == targets[universal_error_mask]).sum())
    res["recovered_universal_errors"] = recovered

    fear_f1 = res["per_class_f1"]["fear"]
    disgust_f1 = res["per_class_f1"]["disgust"]

    comparison_rows.append({
        "Model": name,
        "Cohort": "Cohort A (N=2,328)",
        "Visual Modality": "Active-Speaker Face CLIP (512-d)",
        "Accuracy": res["cohort_a_accuracy"],
        "Macro F1": res["cohort_a_macro_f1"],
        "Weighted F1": res["cohort_a_weighted_f1"],
        "Fear F1": fear_f1,
        "Disgust F1": disgust_f1,
        "Recovered Universal Errors": f"{recovered} / 737 ({recovered / 737 * 100:.2f}%)",
    })

comparison_df = pd.DataFrame(comparison_rows)
comparison_csv_path = Path("/kaggle/working/v2_stage2_comparison.csv")
comparison_df.to_csv(comparison_csv_path, index=False)
print("\\n=== Stage 2 Empirical Benchmark Comparison ===")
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
        for name, res in all_evaluated_models.items()
    }
}
summary_json_path = Path("/kaggle/working/v2_stage2_summary.json")
with open(summary_json_path, "w") as f:
    json.dump(summary_payload, f, indent=2)
print(f"\\nSaved Summary JSON: {summary_json_path}")

# 4. Save Prediction CSVs
emotions = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
for name, res in all_evaluated_models.items():
    preds = res["predictions"]
    pred_emotions = [emotions[p] for p in preds]
    true_emotions = [emotions[t] for t in res["targets"]]
    pred_df = pd.DataFrame({
        "dialogue_id": [p[0] for p in s2a_cohort_a_test_pairs],
        "utterance_id": [p[1] for p in s2a_cohort_a_test_pairs],
        "predicted_emotion": pred_emotions,
        "true_emotion": true_emotions,
    })
    fname = f"/kaggle/working/v2_s2_{name.lower()}_test_predictions.csv"
    pred_df.to_csv(fname, index=False)
    print(f"Saved Prediction CSV: {fname}")

# 5. Confusion Matrices Plot
num_models = len(all_evaluated_models)
fig, axes = plt.subplots(1, max(2, num_models), figsize=(6 * max(2, num_models), 5))
if num_models == 1:
    axes = [axes[0]]

for ax, (name, res) in zip(axes, all_evaluated_models.items()):
    cm = confusion_matrix(res["targets"], res["predictions"], labels=list(range(7)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(7))
    ax.set_yticks(range(7))
    ax.set_xticklabels(emotions, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(emotions, fontsize=9)
    ax.set_title(f"{name}\\n(Macro F1: {res['cohort_a_macro_f1']*100:.2f}%)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    for i in range(7):
        for j in range(7):
            val = cm[i, j]
            color = "white" if val > cm.max() / 2 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=8)

plt.tight_layout()
cm_plot_path = Path("/kaggle/working/v2_stage2_confusion_matrices.png")
plt.savefig(cm_plot_path, dpi=200)
plt.close()
print(f"Saved Confusion Matrices: {cm_plot_path}")

# 6. Package v2_stage2_results_bundle.zip
bundle_zip_path = Path("/kaggle/working/v2_stage2_results_bundle.zip")
print(f"\\nPackaging Stage 2 Results Bundle: {bundle_zip_path.name}...")

with zipfile.ZipFile(bundle_zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
    zipf.write(summary_json_path, arcname=summary_json_path.name)
    zipf.write(comparison_csv_path, arcname=comparison_csv_path.name)
    zipf.write(cm_plot_path, arcname=cm_plot_path.name)

    for pt in Path("/kaggle/working").glob("best_v2_s2*.pt"):
        zipf.write(pt, arcname=pt.name)

    for csv_file in Path("/kaggle/working").glob("v2_s2_*_predictions.csv"):
        zipf.write(csv_file, arcname=csv_file.name)

zip_size_mb = bundle_zip_path.stat().st_size / (1024**2)
print(f"[OK] Package Complete: {bundle_zip_path.name} ({zip_size_mb:.2f} MB)")
print("Bundle Contents:")
with zipfile.ZipFile(bundle_zip_path, "r") as z:
    for info in z.infolist():
        print(f"  - {info.filename:<50} ({info.file_size / (1024**2):.2f} MB)")

print("\\n[NOTE] Cached video features (video_speaker_face_{split}.npz) remain intact in /kaggle/working/v2_features/ for Stage 3 attaching.")
print("[PASS] Cell 5 Complete: Stage 2 results packaged successfully.")
'''
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [cell_2_code]})

    return nb


def main():
    target_nb = Path("notebooks/32_kaggle_v2_active_speaker_vision.ipynb")
    target_nb.parent.mkdir(parents=True, exist_ok=True)

    nb = create_notebook()
    with open(target_nb, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

    print(f"Successfully generated {target_nb} ({target_nb.stat().st_size / 1024:.2f} KB).")


if __name__ == "__main__":
    main()
