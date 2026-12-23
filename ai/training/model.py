"""Small GRU classifier for isolated signs (CPU friendly, ~40k parameters)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass
class ModelConfig:
    input_dim: int
    num_classes: int
    hidden: int = 64
    layers: int = 1
    dropout: float = 0.2
    bidirectional: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class SignGRU(nn.Module):
    """Linear projection -> GRU -> [last state ; mean over time] -> logits.

    Feature standardisation (mean / std computed on the TRAINING split only) is
    stored as buffers so that the exported ONNX model takes raw features and the
    browser does not need to know the statistics.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("feat_mean", torch.zeros(cfg.input_dim))
        self.register_buffer("feat_std", torch.ones(cfg.input_dim))
        self.proj = nn.Sequential(nn.Linear(cfg.input_dim, cfg.hidden), nn.ReLU(), nn.Dropout(cfg.dropout))
        self.gru = nn.GRU(cfg.hidden, cfg.hidden, num_layers=cfg.layers, batch_first=True,
                          dropout=cfg.dropout if cfg.layers > 1 else 0.0, bidirectional=cfg.bidirectional)
        out_dim = cfg.hidden * (2 if cfg.bidirectional else 1)
        self.head = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(out_dim * 2, cfg.num_classes))

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(torch.clamp(std, min=1e-3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, D)
        x = (x - self.feat_mean) / self.feat_std
        h = self.proj(x)
        out, _ = self.gru(h)
        pooled = torch.cat([out[:, -1, :], out.mean(dim=1)], dim=-1)
        return self.head(pooled)


class ProbabilityWrapper(nn.Module):
    """Export wrapper: outputs softmax probabilities instead of logits."""

    def __init__(self, model: SignGRU):
        super().__init__()
        self.model = model

    def forward(self, landmarks: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.model(landmarks), dim=-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
