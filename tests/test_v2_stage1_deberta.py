"""
Unit tests for V2 Stage 1 DeBERTa-v3 Text Pipeline and Context Models.

Verifies:
  1. DeBERTa feature extraction with masked mean-pooling producing (4, 64) with zero NaNs.
  2. Fixed L=48 token padding/truncation producing (4, 48, 64) in float16 + (4, 48) uint8 mask.
  3. Downstream 1024-d V2DialogueRNN and V2DialogueGCN forward and backward pass with Dropout(0.4).
  4. Flexibility to accept both 768 and 1024 feature dimensions.
  5. Static verification of notebooks/31_kaggle_v2_deberta_lora.ipynb (AST clean, prohibited strings absent).
"""

import ast
import json
from pathlib import Path
import unittest

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DebertaV2Config, DebertaV2ForSequenceClassification

from src.models.v2_text_context import (
    V2DialogueRNN,
    V2DialogueGCN,
    DialogueRNN,
    DialogueGCN,
)


def masked_mean_pooling_tensor(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Masked mean-pooling over sequence dimension."""
    mask_exp = attention_mask.unsqueeze(-1).float()
    sum_h = torch.sum(hidden_states * mask_exp, dim=1)
    sum_m = torch.clamp(mask_exp.sum(dim=1), min=1e-9)
    return sum_h / sum_m


def pad_truncate_tokens_np(hidden_states: np.ndarray, attention_mask: np.ndarray, max_len: int = 48):
    """Pad or truncate token sequences to fixed max_len=48 in float16 + uint8 mask."""
    B, L, D = hidden_states.shape
    tokens = np.zeros((B, max_len, D), dtype=np.float16)
    mask = np.zeros((B, max_len), dtype=np.uint8)

    copy_len = min(L, max_len)
    tokens[:, :copy_len, :] = hidden_states[:, :copy_len, :].astype(np.float16)
    mask[:, :copy_len] = attention_mask[:, :copy_len].astype(np.uint8)
    return tokens, mask


class TestDebertaFeatureExtraction(unittest.TestCase):
    """Verify DeBERTa-v3 pooling and token sequence representation logic."""

    def setUp(self):
        # Tiny configuration for fast CPU execution
        self.config = DebertaV2Config(
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=128,
            num_labels=7,
            vocab_size=500,
        )
        self.model = DebertaV2ForSequenceClassification(self.config)
        self.model.eval()

    def test_masked_mean_pooling_produces_exact_shape_and_no_nans(self):
        """Verify masked mean-pooling produces (4, 64) with zero NaNs."""
        batch_size = 4
        seq_len = 30
        input_ids = torch.randint(0, 500, (batch_size, seq_len), dtype=torch.long)
        attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
        # Variable padding lengths
        attention_mask[0, 25:] = 0
        attention_mask[1, 18:] = 0
        attention_mask[2, 30:] = 0  # full length
        attention_mask[3, 12:] = 0

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            last_h = outputs.hidden_states[-1]  # (4, 30, 64)

        self.assertEqual(last_h.shape, (4, 30, 64))

        pooled = masked_mean_pooling_tensor(last_h, attention_mask)
        self.assertEqual(pooled.shape, (4, 64))
        self.assertFalse(torch.isnan(pooled).any().item())
        self.assertFalse(torch.isinf(pooled).any().item())

    def test_pad_truncate_tokens_produces_exact_fp16_uint8_shapes(self):
        """Verify fixed L=48 padding/truncation produces (4, 48, 64) in float16 + (4, 48) uint8 mask."""
        batch_size = 4
        # Test Case A: Sequence shorter than 48 (L=32) -> padded
        short_h = np.random.randn(batch_size, 32, 64).astype(np.float32)
        short_mask = np.ones((batch_size, 32), dtype=np.int64)
        short_mask[:, 24:] = 0

        toks_pad, mask_pad = pad_truncate_tokens_np(short_h, short_mask, max_len=48)
        self.assertEqual(toks_pad.shape, (4, 48, 64))
        self.assertEqual(toks_pad.dtype, np.float16)
        self.assertEqual(mask_pad.shape, (4, 48))
        self.assertEqual(mask_pad.dtype, np.uint8)
        self.assertFalse(np.isnan(toks_pad).any())
        # Check padding region is all zeros
        np.testing.assert_array_equal(toks_pad[:, 32:, :], 0.0)
        np.testing.assert_array_equal(mask_pad[:, 32:], 0)

        # Test Case B: Sequence longer than 48 (L=60) -> truncated
        long_h = np.random.randn(batch_size, 60, 64).astype(np.float32)
        long_mask = np.ones((batch_size, 60), dtype=np.int64)

        toks_trunc, mask_trunc = pad_truncate_tokens_np(long_h, long_mask, max_len=48)
        self.assertEqual(toks_trunc.shape, (4, 48, 64))
        self.assertEqual(toks_trunc.dtype, np.float16)
        self.assertEqual(mask_trunc.shape, (4, 48))
        self.assertEqual(mask_trunc.dtype, np.uint8)
        self.assertFalse(np.isnan(toks_trunc).any())


class TestV2ContextModels(unittest.TestCase):
    """Verify DialogueRNN and DialogueGCN wrappers with input_dim=1024, Dropout(0.4), and gradients."""

    def test_dialoguernn_forward_backward_1024d(self):
        """Verify 1024-d DialogueRNN forward and backward pass with Dropout(0.4)."""
        model = V2DialogueRNN(input_dim=1024, input_dropout=0.4)
        model.train()
        self.assertEqual(model.input_dropout.p, 0.4)

        num_turns = 6
        features = torch.randn(num_turns, 1024, requires_grad=True)
        party_ids = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)
        labels = torch.tensor([0, 3, 4, 1, 6, 2], dtype=torch.long)

        # Forward pass (unbatched dialogue)
        logits = model.forward_dialogue(features, party_ids=party_ids)
        self.assertEqual(logits.shape, (num_turns, 7))

        # Backward pass
        loss = F.cross_entropy(logits, labels)
        loss.backward()

        self.assertIsNotNone(features.grad)
        self.assertEqual(features.grad.shape, (num_turns, 1024))
        self.assertFalse(torch.isnan(features.grad).any().item())

        # Also test dictionary forward interface
        logits_dict = model({"features": features.detach(), "party_ids": party_ids})
        self.assertEqual(logits_dict.shape, (num_turns, 7))

    def test_dialoguegcn_forward_backward_1024d(self):
        """Verify 1024-d DialogueGCN forward and backward pass with Dropout(0.4)."""
        model = V2DialogueGCN(input_dim=1024, input_dropout=0.4)
        model.train()
        self.assertEqual(model.input_dropout.p, 0.4)

        num_turns = 6
        features = torch.randn(num_turns, 1024, requires_grad=True)
        party_ids = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)
        labels = torch.tensor([0, 3, 4, 1, 6, 2], dtype=torch.long)

        # Forward pass
        logits = model.forward_dialogue(features, party_ids=party_ids)
        self.assertEqual(logits.shape, (num_turns, 7))

        # Backward pass
        loss = F.cross_entropy(logits, labels)
        loss.backward()

        self.assertIsNotNone(features.grad)
        self.assertEqual(features.grad.shape, (num_turns, 1024))
        self.assertFalse(torch.isnan(features.grad).any().item())

        # Also test dictionary forward interface
        logits_dict = model({"features": features.detach(), "party_ids": party_ids})
        self.assertEqual(logits_dict.shape, (num_turns, 7))

    def test_arbitrary_dimension_support_768d(self):
        """Verify wrappers gracefully handle 768-d DistilBERT features."""
        rnn_768 = V2DialogueRNN(input_dim=768, input_dropout=0.4)
        gcn_768 = V2DialogueGCN(input_dim=768, input_dropout=0.4)

        features = torch.randn(5, 768)
        party_ids = torch.tensor([0, 1, 0, 1, 0], dtype=torch.long)

        logits_rnn = rnn_768(features, party_ids=party_ids)
        logits_gcn = gcn_768(features, party_ids=party_ids)

        self.assertEqual(logits_rnn.shape, (5, 7))
        self.assertEqual(logits_gcn.shape, (5, 7))


class TestNotebookIntegrity(unittest.TestCase):
    """Verify notebooks/31_kaggle_v2_deberta_lora.ipynb AST validity and absence of prohibited strings."""

    def test_notebook_ast_and_prohibited_patterns(self):
        nb_path = Path("notebooks/31_kaggle_v2_deberta_lora.ipynb")
        self.assertTrue(nb_path.exists(), "notebooks/31_kaggle_v2_deberta_lora.ipynb not found!")

        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)

        prohibited = ["verbose=True", "DataParallel", "AutoProcessor"]
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 5, "Expected at least 5 code cells in notebook.")

        for idx, cell in enumerate(code_cells):
            source = "".join(cell["source"])
            # 1. AST Parse Check (0 syntax errors)
            try:
                ast.parse(source)
            except SyntaxError as e:
                self.fail(f"Syntax error in notebook code cell {idx}: {e}")

            # 2. Prohibited Patterns Check
            for p in prohibited:
                self.assertNotIn(p, source, f"Prohibited string '{p}' found in code cell {idx}!")


if __name__ == "__main__":
    unittest.main()
