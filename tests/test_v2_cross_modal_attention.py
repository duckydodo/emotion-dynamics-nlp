"""
Unit tests for Sequence-Level Cross-Modal Multi-Head Attention Fusion (Stage 3).

Verifies:
  1. Batched forward + backward pass (B=4, L=48, T=32) produces finite output (4, 256)
     and finite gradients across all model parameters.
  2. All-Missing-Audio Stress Test: Audio mask = [1, 0, 1, 0] with garbage 1e6 values
     in missing slots produces zero NaNs in forward and backward passes, and proves exact
     invariance to garbage values in masked positions.
  3. Zero-Padding-Bleed Test: Verifies per-item valid_len slicing + adaptive_avg_pool1d(..., 32)
     is strictly invariant to right-padding.
  4. Dialogue-level CrossModalDialogueRNN and CrossModalDialogueGCN execution across
     padded dialogue batches (B_dia=2, MaxTurns=5).
"""

import unittest
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.cross_modal_attention import (
    CrossModalSequenceFusion,
    CrossModalDialogueRNN,
    CrossModalDialogueGCN,
)


class TestCrossModalSequenceFusion(unittest.TestCase):
    """Test sequence-level cross-modal multi-head attention fusion."""

    def setUp(self):
        self.B = 4
        self.L = 48
        self.T = 32
        self.text_dim = 1024
        self.audio_dim = 768
        self.video_dim = 512
        self.hidden_dim = 256
        self.num_heads = 4

        self.fusion = CrossModalSequenceFusion(
            text_dim=self.text_dim,
            audio_dim=self.audio_dim,
            video_dim=self.video_dim,
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            dropout=0.1,
        )

    def test_normal_batched_forward_and_backward(self):
        """Verify normal forward and backward pass produces finite output and gradients."""
        text_tokens = torch.randn(self.B, self.L, self.text_dim, requires_grad=True)
        text_mask = torch.ones(self.B, self.L)
        audio_seq = torch.randn(self.B, self.T, self.audio_dim, requires_grad=True)
        audio_mask = torch.ones(self.B)
        video_feat = torch.randn(self.B, self.video_dim, requires_grad=True)
        video_mask = torch.ones(self.B)

        # Forward pass
        u_final, attn_weights = self.fusion(
            text_tokens=text_tokens,
            text_token_mask=text_mask,
            audio_seq=audio_seq,
            audio_mask=audio_mask,
            video_feat=video_feat,
            video_mask=video_mask,
            return_attn_weights=True,
        )

        self.assertEqual(u_final.shape, (self.B, self.hidden_dim))
        self.assertEqual(attn_weights.shape, (self.B, self.L, self.T))
        self.assertFalse(torch.isnan(u_final).any().item())
        self.assertFalse(torch.isinf(u_final).any().item())

        # Backward pass
        loss = u_final.sum()
        loss.backward()

        self.assertIsNotNone(text_tokens.grad)
        self.assertIsNotNone(audio_seq.grad)
        self.assertIsNotNone(video_feat.grad)
        self.assertFalse(torch.isnan(text_tokens.grad).any().item())
        self.assertFalse(torch.isnan(audio_seq.grad).any().item())
        self.assertFalse(torch.isnan(video_feat.grad).any().item())

        for name, param in self.fusion.named_parameters():
            if param.requires_grad and param.grad is not None:
                self.assertFalse(torch.isnan(param.grad).any().item(), f"NaN gradient in {name}")

    def test_missing_audio_and_video_stress_test_with_garbage_invariance(self):
        """
        Stress test with audio_mask = [1, 0, 1, 0] and video_mask = [1, 1, 0, 0].
        Inject garbage 1e6 values into masked slots and assert:
          - Output is finite with zero NaNs.
          - Gradients are finite with zero NaNs.
          - Output is 100% mathematically invariant to garbage in masked positions.
        """
        audio_mask = torch.tensor([1, 0, 1, 0], dtype=torch.float32)
        video_mask = torch.tensor([1, 1, 0, 0], dtype=torch.float32)

        text_tokens = torch.randn(self.B, self.L, self.text_dim)
        text_mask = torch.ones(self.B, self.L)

        # Clean baseline inputs (zeros in masked slots)
        audio_clean = torch.randn(self.B, self.T, self.audio_dim)
        audio_clean[1] = 0.0
        audio_clean[3] = 0.0

        video_clean = torch.randn(self.B, self.video_dim)
        video_clean[2] = 0.0
        video_clean[3] = 0.0

        # Garbage inputs with 1e6 in masked positions
        audio_garbage = audio_clean.clone()
        audio_garbage[1] = 1e6
        audio_garbage[3] = -1e6

        video_garbage = video_clean.clone()
        video_garbage[2] = 1e6
        video_garbage[3] = -1e6

        # In eval mode (no dropout stochasticity)
        self.fusion.eval()
        with torch.no_grad():
            out_clean = self.fusion(
                text_tokens=text_tokens,
                text_token_mask=text_mask,
                audio_seq=audio_clean,
                audio_mask=audio_mask,
                video_feat=video_clean,
                video_mask=video_mask,
            )
            out_garbage = self.fusion(
                text_tokens=text_tokens,
                text_token_mask=text_mask,
                audio_seq=audio_garbage,
                audio_mask=audio_mask,
                video_feat=video_garbage,
                video_mask=video_mask,
            )

        # Invariance check: maximum absolute difference must be exactly 0.0
        diff = (out_clean - out_garbage).abs().max().item()
        self.assertAlmostEqual(diff, 0.0, places=5, msg=f"Output differed by {diff} when garbage was passed in masked slots!")

        # Gradient check with garbage in train mode
        self.fusion.train()
        audio_garbage.requires_grad = True
        text_tokens_var = text_tokens.clone().requires_grad_(True)

        out_train = self.fusion(
            text_tokens=text_tokens_var,
            text_token_mask=text_mask,
            audio_seq=audio_garbage,
            audio_mask=audio_mask,
            video_feat=video_garbage,
            video_mask=video_mask,
        )

        self.assertFalse(torch.isnan(out_train).any().item())
        loss = out_train.sum()
        loss.backward()

        self.assertFalse(torch.isnan(text_tokens_var.grad).any().item())
        for name, param in self.fusion.named_parameters():
            if param.requires_grad and param.grad is not None:
                self.assertFalse(torch.isnan(param.grad).any().item(), f"NaN in gradient of {name}")

    def test_zero_padding_bleed_invariance(self):
        """
        Verify that per-item valid_len slicing + adaptive_avg_pool1d(..., 32)
        produces identical representations regardless of batch right-padding length.
        """
        valid_len = 75
        raw_frames = torch.randn(valid_len, self.audio_dim)

        # Padded batch 1 (padded to 100 frames)
        padded_100 = torch.zeros(100, self.audio_dim)
        padded_100[:valid_len] = raw_frames

        # Padded batch 2 (padded to 250 frames)
        padded_250 = torch.zeros(250, self.audio_dim)
        padded_250[:valid_len] = raw_frames

        def extract_32_temporal_chunks(tensor, v_len):
            valid_h = tensor[:v_len, :]
            valid_h_T = valid_h.transpose(0, 1).unsqueeze(0)
            return F.adaptive_avg_pool1d(valid_h_T, output_size=32).squeeze(0).transpose(0, 1)

        chunks_100 = extract_32_temporal_chunks(padded_100, valid_len)
        chunks_250 = extract_32_temporal_chunks(padded_250, valid_len)

        diff = (chunks_100 - chunks_250).abs().max().item()
        self.assertEqual(diff, 0.0, "Zero padding bleed detected! Slicing must isolate valid frames.")


class TestCrossModalDialogueModels(unittest.TestCase):
    """Test full DialogueRNN and DialogueGCN with CrossModalSequenceFusion."""

    def test_dialogue_rnn_and_gcn_batched_dialogues(self):
        """Verify CrossModalDialogueRNN and DialogueGCN across padded dialogue batches."""
        B_dia = 2
        MaxTurns = 5
        L = 48
        T = 32
        text_dim = 1024
        audio_dim = 768
        video_dim = 512
        fusion_dim = 256

        # Dialogue 0 has 3 turns, Dialogue 1 has 4 turns
        turn_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.bool)
        party_ids = torch.tensor([[0, 1, 0, 0, 0], [0, 1, 0, 1, 0]], dtype=torch.long)
        lengths = torch.tensor([3, 4], dtype=torch.long)

        text_tokens = torch.randn(B_dia, MaxTurns, L, text_dim, requires_grad=True)
        text_mask = torch.ones(B_dia, MaxTurns, L)
        audio_seq = torch.randn(B_dia, MaxTurns, T, audio_dim, requires_grad=True)
        audio_mask = torch.ones(B_dia, MaxTurns)
        video_feat = torch.randn(B_dia, MaxTurns, video_dim, requires_grad=True)
        video_mask = torch.ones(B_dia, MaxTurns)

        # 1. Test CrossModalDialogueRNN
        rnn = CrossModalDialogueRNN(
            text_dim=text_dim,
            audio_dim=audio_dim,
            video_dim=video_dim,
            fusion_dim=fusion_dim,
            num_classes=7,
        )
        rnn.train()

        logits_rnn = rnn(
            text_tokens=text_tokens,
            text_token_mask=text_mask,
            audio_seq=audio_seq,
            audio_mask=audio_mask,
            party_ids=party_ids,
            turn_mask=turn_mask,
            lengths=lengths,
            video_feat=video_feat,
            video_mask=video_mask,
        )

        self.assertEqual(logits_rnn.shape, (B_dia, MaxTurns, 7))
        self.assertFalse(torch.isnan(logits_rnn[turn_mask]).any().item())

        loss_rnn = logits_rnn[turn_mask].sum()
        loss_rnn.backward()
        self.assertIsNotNone(text_tokens.grad)
        self.assertFalse(torch.isnan(text_tokens.grad).any().item())

        # 2. Test CrossModalDialogueGCN
        gcn = CrossModalDialogueGCN(
            text_dim=text_dim,
            audio_dim=audio_dim,
            video_dim=video_dim,
            fusion_dim=fusion_dim,
            num_classes=7,
        )
        gcn.train()

        text_tokens_gcn = torch.randn(B_dia, MaxTurns, L, text_dim, requires_grad=True)
        logits_gcn = gcn(
            text_tokens=text_tokens_gcn,
            text_token_mask=text_mask,
            audio_seq=audio_seq.detach(),
            audio_mask=audio_mask,
            party_ids=party_ids,
            turn_mask=turn_mask,
            lengths=lengths,
            video_feat=video_feat.detach(),
            video_mask=video_mask,
        )

        self.assertEqual(logits_gcn.shape, (B_dia, MaxTurns, 7))
        self.assertFalse(torch.isnan(logits_gcn[turn_mask]).any().item())

        loss_gcn = logits_gcn[turn_mask].sum()
        loss_gcn.backward()
        self.assertIsNotNone(text_tokens_gcn.grad)
        self.assertFalse(torch.isnan(text_tokens_gcn.grad).any().item())


if __name__ == "__main__":
    unittest.main()
