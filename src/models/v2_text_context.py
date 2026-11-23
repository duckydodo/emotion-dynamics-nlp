"""
V2 Text Context Models: DialogueRNN and DialogueGCN with Flexible Input Dimensions.

Supports arbitrary feature dimensionality (e.g. 768 for DistilBERT, 1024 for DeBERTa-v3-large)
and includes an explicit input Dropout(p=0.4) layer before recurrent/graph projection
to regularize against over-fitting on fine-tuned utterance representations.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn

from src.models.dialoguernn import DialogueRNN as BaselineDialogueRNN, DialogueRNNConfig
from src.models.dialoguegcn import DialogueGCN as BaselineDialogueGCN, DialogueGCNConfig


class V2DialogueRNN(nn.Module):
    """
    DialogueRNN wrapper supporting arbitrary input feature dimensions (e.g., 768 or 1024)
    with explicit input dropout regularization (p=0.4) before global and party state tracking.
    """

    def __init__(
        self,
        input_dim: int = 1024,
        input_dropout: float = 0.4,
        config: Optional[DialogueRNNConfig] = None,
        num_classes: int = 7,
        **kwargs,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.input_dropout_p = input_dropout
        self.input_dropout = nn.Dropout(p=input_dropout)

        cfg = config or DialogueRNNConfig()
        cfg.feature_dim = input_dim
        cfg.num_classes = num_classes
        for k, v in kwargs.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        self.config = cfg
        self.rnn = BaselineDialogueRNN(config=self.config)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward_dialogue(
        self,
        features: torch.Tensor,
        party_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Single unbatched dialogue inference."""
        features_dropped = self.input_dropout(features)
        return self.rnn.forward_dialogue(features_dropped, party_ids=party_ids)

    def forward(
        self,
        features_or_dia: Union[torch.Tensor, Dict[str, Any]],
        party_ids: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass supporting both tensor arguments and dialogue dict.
        """
        if isinstance(features_or_dia, dict):
            features = features_or_dia.get("text")
            if features is None:
                features = features_or_dia.get("features")
            if features is None:
                raise KeyError("Dialogue dict must contain 'text' or 'features' key.")
            party_ids = features_or_dia["party_ids"]

            if features.dim() == 2:
                return self.forward_dialogue(features, party_ids=party_ids)
        else:
            features = features_or_dia

        if party_ids is None:
            raise ValueError("party_ids must be provided.")

        if features.dim() == 2:
            return self.forward_dialogue(features, party_ids=party_ids)

        features_dropped = self.input_dropout(features)
        return self.rnn.forward(features_dropped, party_ids=party_ids, mask=mask, lengths=lengths)


class V2DialogueGCN(nn.Module):
    """
    DialogueGCN wrapper supporting arbitrary input feature dimensions (e.g., 768 or 1024)
    with explicit input dropout regularization (p=0.4) before BiGRU and RGCN layers.
    """

    def __init__(
        self,
        input_dim: int = 1024,
        input_dropout: float = 0.4,
        config: Optional[DialogueGCNConfig] = None,
        num_classes: int = 7,
        **kwargs,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.input_dropout_p = input_dropout
        self.input_dropout = nn.Dropout(p=input_dropout)

        cfg = config or DialogueGCNConfig()
        cfg.feature_dim = input_dim
        cfg.num_classes = num_classes
        for k, v in kwargs.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        self.config = cfg
        self.gcn = BaselineDialogueGCN(config=self.config)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward_dialogue(
        self,
        features: torch.Tensor,
        party_ids: Optional[torch.Tensor] = None,
        speakers: Optional[List[str]] = None,
    ) -> torch.Tensor:
        """Single unbatched dialogue inference."""
        features_dropped = self.input_dropout(features)
        return self.gcn.forward(features_dropped, party_ids=party_ids, speakers=speakers)

    def forward(
        self,
        features_or_dia: Union[torch.Tensor, Dict[str, Any]],
        party_ids: Optional[torch.Tensor] = None,
        speakers: Optional[Union[List[List[str]], List[str]]] = None,
        mask: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
        adj: Optional[torch.Tensor] = None,
        rel_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass supporting both tensor arguments and dialogue dict.
        """
        if isinstance(features_or_dia, dict):
            features = features_or_dia.get("text")
            if features is None:
                features = features_or_dia.get("features")
            if features is None:
                raise KeyError("Dialogue dict must contain 'text' or 'features' key.")
            party_ids = features_or_dia.get("party_ids")
            speakers = features_or_dia.get("speakers")

            if features.dim() == 2:
                return self.forward_dialogue(features, party_ids=party_ids, speakers=speakers)
        else:
            features = features_or_dia

        if features.dim() == 2:
            return self.forward_dialogue(features, party_ids=party_ids, speakers=speakers)

        features_dropped = self.input_dropout(features)
        return self.gcn.forward(
            features_dropped,
            party_ids=party_ids,
            speakers=speakers,
            mask=mask,
            lengths=lengths,
            adj=adj,
            rel_mask=rel_mask,
        )


# Aliases for convenience
DialogueRNN = V2DialogueRNN
DialogueGCN = V2DialogueGCN

__all__ = [
    "V2DialogueRNN",
    "V2DialogueGCN",
    "DialogueRNN",
    "DialogueGCN",
]
