#!/usr/bin/env python3
"""Extract L2-normalized frozen vision embeddings for all ArtEmotion-28 paintings.

Designed for Kaggle/Colab T4 GPU (fp16, batch size 64, < 2 min total runtime).
Saves:
  - data/processed/clip_vit_b32.npy (N x 512, float32, ~3.4 MB)
  - data/processed/siglip_base_p16.npy (N x 768, float32, optional via --with-siglip)
  - data/processed/painting_index.json
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor, CLIPModel, CLIPProcessor
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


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


def _to_tensor(output: object) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "image_embeds") and output.image_embeds is not None:
        return output.image_embeds
    return output[0]


def extract_model_embeddings(
    model_id: str,
    image_paths: list[Path],
    batch_size: int,
    device: str,
    use_siglip: bool = False,
) -> np.ndarray:
    t0 = time.time()
    dtype = torch.float16 if device == "cuda" else torch.float32

    if use_siglip:
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    else:
        processor = CLIPProcessor.from_pretrained(model_id)
        model = CLIPModel.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()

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
            feats = _to_tensor(model.get_image_features(**inputs))
            feats = F.normalize(feats.float(), p=2, dim=-1)
            chunks.append(feats.cpu().numpy().astype(np.float32))

    embeddings = np.concatenate(chunks, axis=0)
    elapsed = time.time() - t0
    print(f"[{model_id}] shape={embeddings.shape}, elapsed={elapsed:.1f}s")

    del model, processor
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    return embeddings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--with-siglip",
        action="store_true",
        help="Also extract google/siglip-base-patch16-224 embeddings in a second pass.",
    )
    args = parser.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    paintings_df = load_painting_table()
    img_dir = RAW_DIR / "images"
    image_paths = [img_dir / rel for rel in paintings_df["image_rel_path"]]

    missing = [str(p) for p in image_paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} images, e.g. {missing[:3]}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Extracting embeddings for {len(image_paths)} paintings on device={device} (batch_size={args.batch_size})")

    clip_emb = extract_model_embeddings(
        "openai/clip-vit-base-patch32",
        image_paths,
        batch_size=args.batch_size,
        device=device,
        use_siglip=False,
    )
    clip_path = PROCESSED_DIR / "clip_vit_b32.npy"
    np.save(clip_path, clip_emb)
    print(f"Saved {clip_path} ({clip_path.stat().st_size / 1e6:.2f} MB)")

    models_saved = {"clip_vit_b32": "clip_vit_b32.npy"}

    if args.with_siglip:
        siglip_emb = extract_model_embeddings(
            "google/siglip-base-patch16-224",
            image_paths,
            batch_size=args.batch_size,
            device=device,
            use_siglip=True,
        )
        siglip_path = PROCESSED_DIR / "siglip_base_p16.npy"
        np.save(siglip_path, siglip_emb)
        print(f"Saved {siglip_path} ({siglip_path.stat().st_size / 1e6:.2f} MB)")
        models_saved["siglip_base_p16"] = "siglip_base_p16.npy"

    painting_list = paintings_df["painting"].tolist()
    index_payload = {
        "n_paintings": len(painting_list),
        "painting_to_idx": {p: i for i, p in enumerate(painting_list)},
        "paintings": painting_list,
        "splits": paintings_df["split"].tolist(),
        "models": models_saved,
    }
    index_path = PROCESSED_DIR / "painting_index.json"
    index_path.write_text(json.dumps(index_payload, indent=2))
    print(f"Saved {index_path}")


if __name__ == "__main__":
    main()
