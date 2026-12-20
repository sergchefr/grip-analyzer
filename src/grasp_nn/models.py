"""The three architectures share the same inputs and output one logit."""

import torch
from torch import nn


def encoder(widths, kernels):
    layers = []
    for in_channels, out_channels, kernel in zip(widths[:-1], widths[1:], kernels, strict=True):
        layers.extend((nn.Conv1d(in_channels, out_channels, kernel, padding=kernel // 2),
                       nn.BatchNorm1d(out_channels), nn.ReLU()))
    return nn.Sequential(*layers, nn.AdaptiveAvgPool1d(5), nn.Flatten())


def cnn_head(width, dropout):
    return nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1))


class MLP(nn.Module):
    def __init__(self, dropout=0.2):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(255, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1),
        )

    def forward(self, upper, lower, scalars):
        return self.head(torch.cat((upper.flatten(1), lower.flatten(1), scalars), 1)).squeeze(-1)


class JointCNN(nn.Module):
    def __init__(self, dropout=0.2):
        super().__init__()
        self.encoder = encoder((10, 32, 64, 64), (3, 5, 3))
        self.head = cnn_head(325, dropout)

    def forward(self, upper, lower, scalars):
        encoded = self.encoder(torch.cat((upper, lower), 1))
        return self.head(torch.cat((encoded, scalars), 1)).squeeze(-1)


class SiameseCNN(nn.Module):
    def __init__(self, dropout=0.2):
        super().__init__()
        self.encoder = encoder((5, 32, 64), (3, 5))
        self.head = cnn_head(645, dropout)

    def forward(self, upper, lower, scalars):
        zu, zl = self.encoder(torch.cat((upper, lower), 0)).chunk(2, dim=0)
        return self.head(torch.cat((zu, zl, scalars), 1)).squeeze(-1)


MODELS = {"MLP": MLP, "Joint CNN": JointCNN, "Siamese CNN": SiameseCNN}
