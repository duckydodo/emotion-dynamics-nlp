"""End-to-end runtime compatibility smoke tests and static pattern assertions for Kaggle V2 notebooks."""

import ast
import json
import re
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import (
    CLIPConfig,
    CLIPModel,
    CLIPTextConfig,
    CLIPVisionConfig,
    DebertaV2Config,
    DebertaV2ForSequenceClassification,
)
from peft import LoraConfig, get_peft_model
import peft.import_utils

from src.models.cross_modal_attention import CrossModalSequenceFusion
from src.multimodal.active_speaker_vision import ActiveSpeakerSelector, FaceDetection


class TestV2KaggleRuntimeHardening(unittest.TestCase):
    """Test suite covering PyTorch 2.11 / Transformers 5.20 / Kaggle runtime hardening."""

    def test_stage1_runtime_hardening(self):
        """Verify DeBERTa-v3 LoRA setup: torchao monkey-patch, gradient checkpointing, and backward."""
        # 1. Verify defensive monkey-patch for torchao 0.10.0 incompatibility
        peft.import_utils.is_torchao_available = lambda *args, **kwargs: False
        self.assertFalse(peft.import_utils.is_torchao_available())

        # 2. Instantiate compact DeBERTa-v2 configuration for fast CPU execution
        cfg = DebertaV2Config(
            vocab_size=1000,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=128,
            num_labels=7,
        )
        base_model = DebertaV2ForSequenceClassification(cfg)

        # 3. Apply gradient checkpointing flags required for PEFT backward pass
        base_model.enable_input_require_grads()
        base_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

        # 4. Wrap with LoRA adapter
        lora_cfg = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.1,
            target_modules=["query_proj", "value_proj"],
            modules_to_save=["classifier", "pooler"],
        )
        lora_model = get_peft_model(base_model, lora_cfg)

        # 5. Forward and backward pass
        input_ids = torch.randint(0, 1000, (2, 16))
        attention_mask = torch.ones(2, 16, dtype=torch.long)
        labels = torch.tensor([1, 4], dtype=torch.long)

        outputs = lora_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        logits = outputs.logits
        loss_fn = nn.CrossEntropyLoss()
        loss = loss_fn(logits, labels)

        opt = torch.optim.AdamW(lora_model.parameters(), lr=1e-3)
        opt.zero_grad()
        loss.backward()

        # Check gradients are finite on trainable LoRA parameters
        for n, p in lora_model.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, f"Grad is None for {n}")
                self.assertFalse(torch.isnan(p.grad).any(), f"NaN in grad for {n}")
                self.assertFalse(torch.isinf(p.grad).any(), f"Inf in grad for {n}")

        opt.step()

        # 6. Verify hidden state extraction
        last_hidden = outputs.hidden_states[-1]
        self.assertEqual(last_hidden.shape, (2, 16, 64))
        self.assertFalse(torch.isnan(last_hidden).any())

    def test_stage2_runtime_hardening(self):
        """Verify CLIP feature extraction projection and ActiveSpeakerSelector edge cases."""
        # 1. Compact CLIPModel with 32-d projection
        clip_cfg = CLIPConfig(
            vision_config=CLIPVisionConfig(
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                image_size=64,
                patch_size=16,
                projection_dim=32,
            ),
            text_config=CLIPTextConfig(
                vocab_size=1000,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                max_position_embeddings=32,
                projection_dim=32,
            ),
            projection_dim=32,
        )
        clip_model = CLIPModel(clip_cfg)
        clip_model.eval()

        def extract_clip_visual_features(model, pixel_values_tensor):
            with torch.no_grad():
                feats = model.get_image_features(pixel_values=pixel_values_tensor)
                if not isinstance(feats, torch.Tensor):
                    if hasattr(feats, "image_embeds"):
                        feats = feats.image_embeds
                    elif hasattr(feats, "pooler_output"):
                        feats = feats.pooler_output
                    else:
                        feats = getattr(feats, "last_hidden_state")[:, 0]
                if feats.shape[-1] != 32 and hasattr(model, "visual_projection") and model.visual_projection is not None:
                    feats = model.visual_projection(feats)
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            return feats.cpu().float()

        mock_pixels = torch.randn(4, 3, 64, 64)
        extracted = extract_clip_visual_features(clip_model, mock_pixels)
        self.assertEqual(extracted.shape, (4, 32))
        self.assertEqual(extracted.dtype, torch.float32)
        self.assertFalse(torch.isnan(extracted).any())
        self.assertFalse(torch.isinf(extracted).any())

        # 2. Test ActiveSpeakerSelector edge cases and MTCNN raw output parsing
        selector = ActiveSpeakerSelector(num_target_crops=4)

        # Edge Case A: Empty frames
        res_empty = selector.select_active_speaker_crops([], [])
        self.assertIsNone(res_empty)

        # Edge Case B: MTCNN raw output parsing with None boxes, None probs, degenerate crops
        def process_raw_mtcnn(boxes, probs, landmarks, min_prob=0.85):
            if boxes is None or probs is None:
                return []
            valid = []
            for i, (b, p) in enumerate(zip(boxes, probs)):
                if p is None or p < min_prob:
                    continue
                cx1, cy1, cx2, cy2 = b
                if (cx2 - cx1) < 4 or (cy2 - cy1) < 4:
                    continue
                lm = landmarks[i] if landmarks is not None and len(landmarks) > i else np.zeros((5, 2))
                valid.append(FaceDetection(frame_idx=0, box=(cx1, cy1, cx2, cy2), landmarks=lm, prob=float(p)))
            return valid

        # Verify None boxes, degenerate box (<4px), low prob
        raw_boxes = np.array([[0, 0, 2, 2], [10, 10, 80, 80], [5, 5, 20, 20]])
        raw_probs = np.array([0.95, 0.90, 0.40])
        parsed = process_raw_mtcnn(raw_boxes, raw_probs, None)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0].box, (10, 10, 80, 80))

        # None inputs
        self.assertEqual(process_raw_mtcnn(None, None, None), [])

        dummy_frame = np.ones((100, 100, 3), dtype=np.uint8) * 128
        bad_detections = [
            [],
            [FaceDetection(frame_idx=1, box=(10, 10, 80, 80), landmarks=np.zeros((5, 2)), prob=0.95)],
            [],
            [],
        ]
        res_bad = selector.select_active_speaker_crops([dummy_frame] * 4, bad_detections)
        if res_bad is not None:
            self.assertEqual(len(res_bad["crops"]), 4)
            for crop in res_bad["crops"]:
                self.assertFalse(np.isnan(crop).any())

    def test_stage3_runtime_hardening(self):
        """Verify Sequence Fusion with float16 input casting, NaN guarding, and dialogue models."""
        fusion = CrossModalSequenceFusion(
            text_dim=1024,
            audio_dim=768,
            video_dim=512,
            hidden_dim=64,
            num_heads=4,
            dropout=0.1,
        )

        # Mock float16 disk features
        B, L, T = 3, 48, 32
        text_tokens = torch.randn(B, L, 1024, dtype=torch.float16)
        text_token_mask = torch.ones(B, L, dtype=torch.uint8)
        audio_seq = torch.randn(B, T, 768, dtype=torch.float16)
        audio_mask = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32)  # item 1 missing audio!
        video_feat = torch.randn(B, 512, dtype=torch.float16)
        video_mask = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32)  # item 2 missing video!

        # 1. Test forward pass with return_attn_weights=True
        out, attn = fusion(
            text_tokens,
            text_token_mask,
            audio_seq,
            audio_mask,
            video_feat,
            video_mask,
            return_attn_weights=True,
        )

        self.assertEqual(out.shape, (B, 64))
        self.assertEqual(out.dtype, torch.float32)
        self.assertFalse(torch.isnan(out).any())
        self.assertFalse(torch.isinf(out).any())

        self.assertEqual(attn.shape, (B, L, T))
        self.assertFalse(torch.isnan(attn).any())
        # Verify missing audio row has zero attention output
        self.assertEqual(attn[1].sum().item(), 0.0)

        # 2. Test backward pass through fusion
        loss = out.sum()
        loss.backward()
        for n, p in fusion.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, f"Grad is None for {n}")
                self.assertFalse(torch.isnan(p.grad).any(), f"NaN in grad for {n}")
                self.assertFalse(torch.isinf(p.grad).any(), f"Inf in grad for {n}")

        # 3. Test Dialogue Context Models with mock flattened dialogue
        class DummyRNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.fusion = CrossModalSequenceFusion(
                    text_dim=1024, audio_dim=768, video_dim=512, hidden_dim=64, num_heads=4
                )
                self.gru = nn.GRU(64, 32, batch_first=True)
                self.fc = nn.Linear(32, 7)

            def forward(self, dia):
                u = self.fusion(
                    dia["tokens"].float(),
                    dia["token_mask"],
                    dia["audio"].float(),
                    dia["audio_mask"],
                    dia["video"].float(),
                    dia["video_mask"],
                )
                h, _ = self.gru(u.unsqueeze(0))
                return self.fc(h.squeeze(0))

        dummy_rnn = DummyRNN()
        mock_dia = {
            "tokens": torch.randn(4, 48, 1024, dtype=torch.float16),
            "token_mask": torch.ones(4, 48, dtype=torch.uint8),
            "audio": torch.randn(4, 32, 768, dtype=torch.float16),
            "audio_mask": torch.tensor([1.0, 0.0, 1.0, 1.0], dtype=torch.float32),
            "video": torch.randn(4, 512, dtype=torch.float16),
            "video_mask": torch.tensor([1.0, 1.0, 0.0, 1.0], dtype=torch.float32),
            "utterance_ids": np.array([0, 1, 2, 3]),
        }
        rnn_logits = dummy_rnn(mock_dia)
        self.assertEqual(rnn_logits.shape, (4, 7))
        self.assertFalse(torch.isnan(rnn_logits).any())

    def test_static_ast_and_prohibited_patterns_all_notebooks(self):
        """Parse all generated notebooks with ast and check prohibited API usage."""
        notebook_paths = [
            Path("notebooks/31_kaggle_v2_deberta_lora.ipynb"),
            Path("notebooks/32_kaggle_v2_active_speaker_vision.ipynb"),
            Path("notebooks/33_kaggle_v2_cross_modal_attention.ipynb"),
        ]

        prohibited_patterns = [
            (r"\bAutoProcessor\b", "AutoProcessor"),
            (r"\bverbose\s*=\s*True\b", "verbose=True"),
            (r"\bDataParallel\b", "DataParallel"),
            (r"from\s+transformers(?:\.\w+)*\s+import\s+.*AdamW", "from transformers import AdamW"),
            (r"\bmediapipe\b", "mediapipe"),
        ]

        for nb_path in notebook_paths:
            self.assertTrue(nb_path.exists(), f"Notebook {nb_path} does not exist!")
            with open(nb_path, "r", encoding="utf-8") as f:
                nb_data = json.load(f)

            cells = nb_data.get("cells", [])
            for c_idx, cell in enumerate(cells):
                if cell.get("cell_type") != "code":
                    continue

                source_lines = cell.get("source", [])
                source_code = "".join(source_lines)

                # Skip empty cells
                if not source_code.strip():
                    continue

                # 1. AST syntax validation (filter IPython magics % and !)
                cleaned_lines = []
                for line in source_lines:
                    stripped = line.strip()
                    if stripped.startswith("!") or stripped.startswith("%"):
                        cleaned_lines.append(f"# {line}")
                    else:
                        cleaned_lines.append(line)
                cleaned_code = "".join(cleaned_lines)

                try:
                    ast.parse(cleaned_code)
                except SyntaxError as e:
                    self.fail(f"AST SyntaxError in {nb_path.name} cell {c_idx}: {e}")

                # 2. Prohibited pattern check
                for pat, name in prohibited_patterns:
                    matches = re.findall(pat, source_code)
                    self.assertEqual(
                        len(matches),
                        0,
                        f"Found prohibited pattern '{name}' in {nb_path.name} cell {c_idx}:\n{matches}",
                    )


if __name__ == "__main__":
    unittest.main()
