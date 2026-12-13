#!/usr/bin/env python3
"""Incremental fp16 GPU feature extractor for ArtEmotion-28.

Supports backbones:
  - clip_b32:      openai/clip-vit-base-patch32      -> clip_vit_b32.npy
  - siglip_b16:    google/siglip-base-patch16-224    -> siglip_base_p16.npy
  - siglip_so400m: google/siglip-so400m-patch14-384  -> siglip_so400m_p14_384.npy
  - dinov2_large:  facebook/dinov2-large             -> dinov2_large.npy
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoProcessor, CLIPModel, CLIPProcessor
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

BACKBONE_SPECS: dict[str, tuple[str, str]] = {
    "clip_b32": ("openai/clip-vit-base-patch32", "clip_vit_b32.npy"),
    "siglip_b16": ("google/siglip-base-patch16-224", "siglip_base_p16.npy"),
    "siglip_so400m": ("google/siglip-so400m-patch14-384", "siglip_so400m_p14_384.npy"),
    "dinov2_large": ("facebook/dinov2-large", "dinov2_large.npy"),
}


def load_painting_table() -> pd.DataFrame:
    index_csv = PROCESSED_DIR / "unique_paintings.csv"
    if index_csv.exists():
        return pd.read_csv(index_csv)

    ann_path = RAW_DIR / "annotations" / "artelingo28_train_val.csv"
    if not ann_path.exists():
        raise FileNotFoundError(
            f"Neither {index_csv} nor {ann_path} found. Run build_pairs.py first."
        )
    df = pd.read_csv(ann_path)
    df["painting"] = df["painting"].astype(str).str.strip()
    df["split"] = df["split"].astype(str).str.strip()
    df["image_name"] = df["image_name"].astype(str).str.strip()
    return (
        df.groupby("painting", as_index=False)
        .agg(split=("split", "first"), image_rel_path=("image_name", "first"))
        .sort_values(["split", "painting"])
        .reset_index(drop=True)
    )


def _extract_tensor(output: object) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "image_embeds") and output.image_embeds is not None:
        return output.image_embeds
    if hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
        return output.last_hidden_state[:, 0]
    return output[0]


def extract_backbone_embeddings(
    backbone_key: str,
    image_paths: list[Path],
    batch_size: int,
    device: str,
) -> np.ndarray:
    model_id, _ = BACKBONE_SPECS[backbone_key]
    t0 = time.time()
    dtype = torch.float16 if device == "cuda" else torch.float32

    if backbone_key == "clip_b32":
        processor = CLIPProcessor.from_pretrained(model_id)
        model = CLIPModel.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    elif backbone_key == "dinov2_large":
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    else:
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()

    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            images = [Image.open(p).convert("RGB") for p in batch_paths]
            inputs = processor(images=images, return_tensors="pt")
            inputs = {
                k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype)
                for k, v in inputs.items()
            }
            if hasattr(model, "get_image_features"):
                feats = _extract_tensor(model.get_image_features(**inputs))
            else:
                feats = _extract_tensor(model(**inputs))
            feats = F.normalize(feats.float(), p=2, dim=-1)
            chunks.append(feats.cpu().numpy().astype(np.float32))

    embeddings = np.concatenate(chunks, axis=0)
    elapsed = time.time() - t0
    print(f"[{backbone_key} | {model_id}] shape={embeddings.shape}, elapsed={elapsed:.1f}s")

    # Explicit VRAM teardown
    sys.last_traceback = None
    del model, processor
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    return embeddings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbones",
        nargs="+",
        choices=list(BACKBONE_SPECS.keys()),
        default=None,
    )
    parser.add_argument(
        "--new-only",
        action="store_true",
        help="Default to extracting siglip_so400m and dinov2_large.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--append",
        action="store_true",
        help="Incrementally extract only paintings missing from existing painting_index.json / <backbone>.npy.",
    )
    args = parser.parse_args()

    if args.backbones is not None:
        selected_backbones = args.backbones
    elif args.new_only:
        selected_backbones = ["siglip_so400m", "dinov2_large"]
    else:
        selected_backbones = list(BACKBONE_SPECS.keys())

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    paintings_df = load_painting_table()
    img_dir = RAW_DIR / "images"

    # Preserve existing painting_index.json order if present and append any new paintings
    index_path = PROCESSED_DIR / "painting_index.json"
    if index_path.exists():
        existing_idx = json.loads(index_path.read_text())
        ordered_paintings = list(existing_idx["paintings"])
        existing_set = set(ordered_paintings)
        new_paintings = [p for p in paintings_df["painting"] if p not in existing_set]
        ordered_paintings.extend(new_paintings)
        models_saved: dict[str, str] = dict(existing_idx.get("models", {}))
    else:
        ordered_paintings = paintings_df["painting"].tolist()
        new_paintings = ordered_paintings
        models_saved = {}

    df_indexed = paintings_df.set_index("painting")
    all_image_paths = [img_dir / df_indexed.loc[p, "image_rel_path"] for p in ordered_paintings]
    all_splits = [str(df_indexed.loc[p, "split"]) for p in ordered_paintings]

    missing_imgs = [str(p) for p in all_image_paths if not p.is_file()]
    if missing_imgs:
        raise FileNotFoundError(f"Missing {len(missing_imgs)} images, e.g. {missing_imgs[:3]}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"Device={device} | batch_size={args.batch_size} | total_paintings={len(ordered_paintings)} "
        f"| backbones={selected_backbones} | append={args.append}"
    )

    for bkey in selected_backbones:
        _, out_name = BACKBONE_SPECS[bkey]
        out_path = PROCESSED_DIR / out_name

        if args.append and out_path.exists():
            existing_emb = np.load(out_path).astype(np.float32)
            n_done = existing_emb.shape[0]
            if n_done >= len(ordered_paintings):
                print(f"[{bkey}] Already up-to-date ({n_done} paintings). Skipping.")
                models_saved[bkey] = out_name
                continue
            todo_paths = all_image_paths[n_done:]
            print(f"[{bkey}] Incrementally extracting {len(todo_paths)} new paintings (cached={n_done})...")
            new_emb = extract_backbone_embeddings(bkey, todo_paths, args.batch_size, device)
            full_emb = np.vstack([existing_emb, new_emb])
        else:
            full_emb = extract_backbone_embeddings(bkey, all_image_paths, args.batch_size, device)

        np.save(out_path, full_emb)
        models_saved[bkey] = out_name
        print(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")

    index_payload = {
        "n_paintings": len(ordered_paintings),
        "painting_to_idx": {p: i for i, p in enumerate(ordered_paintings)},
        "paintings": ordered_paintings,
        "splits": all_splits,
        "models": models_saved,
    }
    index_path.write_text(json.dumps(index_payload, indent=2))
    print(f"Updated {index_path} (n_paintings={len(ordered_paintings)})")


if __name__ == "__main__":
    main()
