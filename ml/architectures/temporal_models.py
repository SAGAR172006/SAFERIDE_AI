"""Lightweight GRU, LSTM, and Dilated TCN models for hand landmark sequence classification."""

from __future__ import annotations

import torch
import torch.nn as nn


class GestureGRU(nn.Module):
    def __init__(
        self,
        input_dim: int = 86,
        num_classes: int = 3,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        h = self.proj(x)
        out, _ = self.gru(h)
        # Pool last step + temporal mean for stable completion + context representation
        pooled = 0.5 * out[:, -1, :] + 0.5 * out.mean(dim=1)
        return self.head(pooled)


class GestureLSTM(nn.Module):
    def __init__(
        self,
        input_dim: int = 86,
        num_classes: int = 3,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        out, _ = self.lstm(h)
        pooled = 0.5 * out[:, -1, :] + 0.5 * out.mean(dim=1)
        return self.head(pooled)


class _TCNBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.2) -> None:
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class GestureTCN(nn.Module):
    def __init__(
        self,
        input_dim: int = 86,
        num_classes: int = 3,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            *[_TCNBlock(hidden_dim, kernel_size=3, dilation=2**i, dropout=dropout) for i in range(num_layers)]
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) -> (B, F, T)
        h = self.stem(x.transpose(1, 2))
        h = self.blocks(h)
        pooled = 0.5 * h[:, :, -1] + 0.5 * h.mean(dim=2)
        return self.head(pooled)


def build_temporal_model(
    architecture: str,
    input_dim: int = 86,
    num_classes: int = 3,
    hidden_dim: int = 64,
    num_layers: int = 2,
    dropout: float = 0.25,
) -> nn.Module:
    arch = architecture.strip().upper()
    if arch == "GRU":
        return GestureGRU(input_dim, num_classes, hidden_dim, num_layers, dropout)
    if arch == "LSTM":
        return GestureLSTM(input_dim, num_classes, hidden_dim, num_layers, dropout)
    if arch == "TCN":
        return GestureTCN(input_dim, num_classes, hidden_dim, max(2, num_layers), dropout)
    raise ValueError(f"Unsupported architecture '{architecture}'. Choose GRU, LSTM, or TCN.")
