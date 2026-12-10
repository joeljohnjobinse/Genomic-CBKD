"""Teacher classifier: a deliberately simple MLP. The contribution of this
paper is the distillation objective, not the architecture -- see the
research protocol for why we keep this fixed and unglamorous."""
from __future__ import annotations
import torch
import torch.nn as nn


class MLPClassifier(nn.Module):
    def __init__(self, in_features: int, hidden_sizes=(512, 256, 128),
                 n_classes: int = 2, dropout: float = 0.2):
        super().__init__()
        layers = []
        prev = in_features
        for h in hidden_sizes:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)
        self.n_params = sum(p.numel() for p in self.parameters())

    def forward(self, x):
        return self.net(x)  # logits


def build_teacher(in_features: int, n_classes: int = 2) -> MLPClassifier:
    return MLPClassifier(in_features, hidden_sizes=(512, 256, 128), n_classes=n_classes)
