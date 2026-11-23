"""
Cross-Modal Sequence-Level Multi-Head Attention Fusion for Emotion Recognition in Conversation.

Implements:
  1. CrossModalSequenceFusion: Subword text tokens (L=48) attend directly over compact temporal
     WavLM acoustic states (T=32) via multi-head cross-attention, with NaN-safe missing audio
     guarding, residual connection, and gated visual fusion with active-speaker face features.
  2. CrossModalDialogueRNN: Conversational recurrent discourse tracking on cross-modally fused turns.
  3. CrossModalDialogueGCN: Relational graph convolution on cross-modally fused turns.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.dialoguernn import DialogueRNN, DialogueRNNConfig
from src.models.dialoguegcn import DialogueGCN, DialogueGCNConfig


class CrossModalSequenceFusion(nn.Module):
    """
    Sequence-Level Multi-Head Cross-Modal Attention Fusion.

    Projects text token sequences and temporal acoustic chunks into a shared latent space,
    applies multi-head cross-attention (Text Query attending over Audio Key/Value), guards
    against NaNs when audio is absent, pools across valid text tokens, and fuses active-speaker
    facial features via feature-wise sigmoid gating.
    """

    def __init__(
        self,
        text_dim: int = 1024,
        audio_dim: int = 768,
        video_dim: int = 512,
        hidden_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.text_dim = text_dim
        self.audio_dim = audio_dim
        self.video_dim = video_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.dropout_p = dropout

        # Text and Audio token projections
        self.text_proj = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.audio_proj = nn.Sequential(
            nn.LayerNorm(audio_dim),
            nn.Linear(audio_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Multi-Head Cross-Attention: Query = Text, Key/Value = Audio
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Audio modulation gate and post-attention LayerNorm
        self.audio_gate_fc = nn.Linear(hidden_dim, hidden_dim)
        self.post_attn_norm = nn.LayerNorm(hidden_dim)

        # Visual projection and feature-wise gating
        self.video_proj = nn.Sequential(
            nn.LayerNorm(video_dim),
            nn.Linear(video_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.video_gate_fc = nn.Linear(hidden_dim * 2, hidden_dim)

        # Final utterance transformation
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.final_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        text_tokens: torch.Tensor,
        text_token_mask: torch.Tensor,
        audio_seq: torch.Tensor,
        audio_mask: torch.Tensor,
        video_feat: Optional[torch.Tensor] = None,
        video_mask: Optional[torch.Tensor] = None,
        return_attn_weights: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass for cross-modal sequence fusion.

        Parameters
        ----------
        text_tokens : torch.Tensor of shape (B, L, text_dim)
            Subword token representations (e.g. from DeBERTa-v3-large).
        text_token_mask : torch.Tensor of shape (B, L)
            Binary mask (1 for valid token, 0 for padding).
        audio_seq : torch.Tensor of shape (B, T, audio_dim)
            Temporal acoustic representations (e.g. 32-step WavLM chunks).
        audio_mask : torch.Tensor of shape (B,)
            Binary indicator (1.0 if audio present, 0.0 if missing/corrupt).
        video_feat : Optional[torch.Tensor] of shape (B, video_dim)
            Active-speaker facial feature vector (e.g. 512-d CLIP crop).
        video_mask : Optional[torch.Tensor] of shape (B,)
            Binary indicator (1.0 if face detected, 0.0 if missing).
        return_attn_weights : bool
            If True, also returns cross-attention weight matrix of shape (B, L, T).

        Returns
        -------
        u_final : torch.Tensor of shape (B, hidden_dim)
            Fused multimodal utterance representation.
        attn_weights : Optional[torch.Tensor] of shape (B, L, T)
            Cross-attention weights (only if return_attn_weights=True).
        """
        B, L, _ = text_tokens.shape
        T = audio_seq.shape[1]
        device = text_tokens.device

        # Ensure masks and inputs are float32 on correct device to prevent Half != Float crash
        text_tokens = text_tokens.to(device).float()
        audio_seq = audio_seq.to(device).float()
        if video_feat is not None:
            video_feat = video_feat.to(device).float()
        a_mask = audio_mask.to(device).float().view(B)
        t_mask = text_token_mask.to(device).float()
        audio_valid = (a_mask > 0.5)  # [B] bool

        # 1. Project Text Tokens -> Q_t
        q_t = self.text_proj(text_tokens)  # (B, L, hidden_dim)


        # 2. Sanitize and Project Audio Chunks -> KV_a
        # Invariance guard: zero out any garbage values in missing audio slots before projection
        safe_audio = audio_seq.to(device) * a_mask.view(B, 1, 1)
        kv_a = self.audio_proj(safe_audio) * a_mask.view(B, 1, 1)  # (B, T, hidden_dim)

        # 3. NaN-Safe Multi-Head Cross-Attention
        # Standard key_padding_mask is True where key is padding/invalid
        base_key_padding = (~audio_valid).unsqueeze(1).repeat(1, T)  # (B, T)
        safe_key_padding = base_key_padding.clone()

        # CRITICAL NaN GUARD: For rows where audio is completely missing, unmask index 0
        # to avoid softmax(-inf) = NaN in PyTorch MHA.
        safe_key_padding[~audio_valid, 0] = False

        attn_out, attn_weights = self.cross_attn(
            query=q_t,
            key=kv_a,
            value=kv_a,
            key_padding_mask=safe_key_padding,
            need_weights=return_attn_weights,
        )

        # Strictly zero out attention output for utterances with missing audio
        attn_out = attn_out * a_mask.view(B, 1, 1)

        if return_attn_weights and attn_weights is not None:
            attn_weights = attn_weights * a_mask.view(B, 1, 1)

        # 4. Audio Gating and Residual Connection
        audio_gate = torch.sigmoid(self.audio_gate_fc(q_t)) * a_mask.view(B, 1, 1)
        h_ta = self.post_attn_norm(q_t + audio_gate * attn_out)  # (B, L, hidden_dim)

        # 5. Masked Mean-Pool over Valid Text Tokens -> u_ta (B, hidden_dim)
        t_mask_exp = t_mask.unsqueeze(-1)  # (B, L, 1)
        sum_h = torch.sum(h_ta * t_mask_exp, dim=1)
        sum_m = torch.clamp(torch.sum(t_mask_exp, dim=1), min=1e-9)
        u_ta = sum_h / sum_m  # (B, hidden_dim)

        # 6. Gated Active-Speaker Visual Fusion
        if video_feat is not None and video_mask is not None:
            v_mask = video_mask.to(device).float().view(B)
            safe_video = video_feat.to(device) * v_mask.unsqueeze(-1)
            h_v = self.video_proj(safe_video) * v_mask.unsqueeze(-1)  # (B, hidden_dim)

            combined = torch.cat([u_ta, h_v], dim=-1)
            video_gate = torch.sigmoid(self.video_gate_fc(combined)) * v_mask.unsqueeze(-1)
            u_fused = u_ta + video_gate * h_v
        else:
            u_fused = u_ta

        # 7. Final Normalization and MLP
        u_final = self.final_norm(u_fused + self.final_mlp(u_fused))

        if return_attn_weights:
            return u_final, attn_weights
        return u_final


class CrossModalDialogueRNN(nn.Module):
    """
    DialogueRNN with Sequence-Level Cross-Modal Multi-Head Attention Fusion.
    Flattens active turns across the dialogue batch before cross-attention to
    eliminate padding turn computation.
    """

    def __init__(
        self,
        text_dim: int = 1024,
        audio_dim: int = 768,
        video_dim: int = 512,
        fusion_dim: int = 256,
        num_heads: int = 4,
        fusion_dropout: float = 0.3,
        rnn_config: Optional[DialogueRNNConfig] = None,
        num_classes: int = 7,
    ):
        super().__init__()
        self.fusion = CrossModalSequenceFusion(
            text_dim=text_dim,
            audio_dim=audio_dim,
            video_dim=video_dim,
            hidden_dim=fusion_dim,
            num_heads=num_heads,
            dropout=fusion_dropout,
        )

        cfg = rnn_config or DialogueRNNConfig()
        cfg.feature_dim = fusion_dim
        cfg.num_classes = num_classes
        self.config = cfg
        self.rnn = DialogueRNN(config=self.config)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward_dialogue(
        self,
        text_tokens: torch.Tensor,
        text_token_mask: torch.Tensor,
        audio_seq: torch.Tensor,
        audio_mask: torch.Tensor,
        party_ids: torch.Tensor,
        video_feat: Optional[torch.Tensor] = None,
        video_mask: Optional[torch.Tensor] = None,
        return_attn_weights: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Single unbatched dialogue inference."""
        if return_attn_weights:
            u_t, attn_weights = self.fusion(
                text_tokens=text_tokens,
                text_token_mask=text_token_mask,
                audio_seq=audio_seq,
                audio_mask=audio_mask,
                video_feat=video_feat,
                video_mask=video_mask,
                return_attn_weights=True,
            )
            logits = self.rnn.forward_dialogue(u_t, party_ids=party_ids)
            return logits, attn_weights
        else:
            u_t = self.fusion(
                text_tokens=text_tokens,
                text_token_mask=text_token_mask,
                audio_seq=audio_seq,
                audio_mask=audio_mask,
                video_feat=video_feat,
                video_mask=video_mask,
                return_attn_weights=False,
            )
            return self.rnn.forward_dialogue(u_t, party_ids=party_ids)

    def forward(
        self,
        text_tokens: torch.Tensor,
        text_token_mask: torch.Tensor,
        audio_seq: torch.Tensor,
        audio_mask: torch.Tensor,
        party_ids: torch.Tensor,
        turn_mask: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
        video_feat: Optional[torch.Tensor] = None,
        video_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Batched dialogue inference over (B_dia, MaxTurns, ...).
        Flattens active turns prior to cross-attention for computational efficiency.
        """
        if text_tokens.dim() == 3:
            # Single dialogue passed: (T, L, D)
            return self.forward_dialogue(
                text_tokens=text_tokens,
                text_token_mask=text_token_mask,
                audio_seq=audio_seq,
                audio_mask=audio_mask,
                party_ids=party_ids,
                video_feat=video_feat,
                video_mask=video_mask,
            )

        B_dia, MaxTurns, L, D = text_tokens.shape
        device = text_tokens.device

        active = turn_mask.bool() if turn_mask is not None else torch.ones((B_dia, MaxTurns), dtype=torch.bool, device=device)

        flat_text = text_tokens[active]
        flat_t_mask = text_token_mask[active]
        flat_audio = audio_seq[active]
        flat_a_mask = audio_mask[active]
        flat_video = video_feat[active] if video_feat is not None else None
        flat_v_mask = video_mask[active] if video_mask is not None else None

        flat_u = self.fusion(
            text_tokens=flat_text,
            text_token_mask=flat_t_mask,
            audio_seq=flat_audio,
            audio_mask=flat_a_mask,
            video_feat=flat_video,
            video_mask=flat_v_mask,
            return_attn_weights=False,
        )

        fused_dialogues = torch.zeros((B_dia, MaxTurns, self.fusion.hidden_dim), device=device, dtype=flat_u.dtype)
        fused_dialogues[active] = flat_u

        return self.rnn.forward(fused_dialogues, party_ids=party_ids, mask=turn_mask, lengths=lengths)


class CrossModalDialogueGCN(nn.Module):
    """
    DialogueGCN with Sequence-Level Cross-Modal Multi-Head Attention Fusion.
    Flattens active turns across the dialogue batch before cross-attention to
    eliminate padding turn computation.
    """

    def __init__(
        self,
        text_dim: int = 1024,
        audio_dim: int = 768,
        video_dim: int = 512,
        fusion_dim: int = 256,
        num_heads: int = 4,
        fusion_dropout: float = 0.3,
        gcn_config: Optional[DialogueGCNConfig] = None,
        num_classes: int = 7,
    ):
        super().__init__()
        self.fusion = CrossModalSequenceFusion(
            text_dim=text_dim,
            audio_dim=audio_dim,
            video_dim=video_dim,
            hidden_dim=fusion_dim,
            num_heads=num_heads,
            dropout=fusion_dropout,
        )

        cfg = gcn_config or DialogueGCNConfig()
        cfg.feature_dim = fusion_dim
        cfg.num_classes = num_classes
        self.config = cfg
        self.gcn = DialogueGCN(config=self.config)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward_dialogue(
        self,
        text_tokens: torch.Tensor,
        text_token_mask: torch.Tensor,
        audio_seq: torch.Tensor,
        audio_mask: torch.Tensor,
        party_ids: torch.Tensor,
        video_feat: Optional[torch.Tensor] = None,
        video_mask: Optional[torch.Tensor] = None,
        return_attn_weights: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Single unbatched dialogue inference."""
        if return_attn_weights:
            u_t, attn_weights = self.fusion(
                text_tokens=text_tokens,
                text_token_mask=text_token_mask,
                audio_seq=audio_seq,
                audio_mask=audio_mask,
                video_feat=video_feat,
                video_mask=video_mask,
                return_attn_weights=True,
            )
            logits = self.gcn.forward(u_t, party_ids=party_ids)
            return logits, attn_weights
        else:
            u_t = self.fusion(
                text_tokens=text_tokens,
                text_token_mask=text_token_mask,
                audio_seq=audio_seq,
                audio_mask=audio_mask,
                video_feat=video_feat,
                video_mask=video_mask,
                return_attn_weights=False,
            )
            return self.gcn.forward(u_t, party_ids=party_ids)

    def forward(
        self,
        text_tokens: torch.Tensor,
        text_token_mask: torch.Tensor,
        audio_seq: torch.Tensor,
        audio_mask: torch.Tensor,
        party_ids: torch.Tensor,
        turn_mask: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
        video_feat: Optional[torch.Tensor] = None,
        video_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Batched dialogue inference over (B_dia, MaxTurns, ...).
        Flattens active turns prior to cross-attention for computational efficiency.
        """
        if text_tokens.dim() == 3:
            return self.forward_dialogue(
                text_tokens=text_tokens,
                text_token_mask=text_token_mask,
                audio_seq=audio_seq,
                audio_mask=audio_mask,
                party_ids=party_ids,
                video_feat=video_feat,
                video_mask=video_mask,
            )

        B_dia, MaxTurns, L, D = text_tokens.shape
        device = text_tokens.device

        active = turn_mask.bool() if turn_mask is not None else torch.ones((B_dia, MaxTurns), dtype=torch.bool, device=device)

        flat_text = text_tokens[active]
        flat_t_mask = text_token_mask[active]
        flat_audio = audio_seq[active]
        flat_a_mask = audio_mask[active]
        flat_video = video_feat[active] if video_feat is not None else None
        flat_v_mask = video_mask[active] if video_mask is not None else None

        flat_u = self.fusion(
            text_tokens=flat_text,
            text_token_mask=flat_t_mask,
            audio_seq=flat_audio,
            audio_mask=flat_a_mask,
            video_feat=flat_video,
            video_mask=flat_v_mask,
            return_attn_weights=False,
        )

        fused_dialogues = torch.zeros((B_dia, MaxTurns, self.fusion.hidden_dim), device=device, dtype=flat_u.dtype)
        fused_dialogues[active] = flat_u

        return self.gcn.forward(fused_dialogues, party_ids=party_ids, mask=turn_mask, lengths=lengths)


__all__ = [
    "CrossModalSequenceFusion",
    "CrossModalDialogueRNN",
    "CrossModalDialogueGCN",
]
