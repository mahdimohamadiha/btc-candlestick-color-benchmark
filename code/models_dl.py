"""Steps 5.2, 6.2, 7: PyTorch DL architectures and cost-sensitive loss functions.

Architectures (all accept strictly causal sequence input (B, T, F) and output logit (B,)):
  1. LSTM
  2. CNN
  3. Hybrid_LSTM_CNN (starting configuration per Table 4 of Supervisor Protocol:
     Conv1D k=5 padding='same' -> MaxPool(2) -> Conv1D(128, k=5, same) -> MaxPool(2) ->
     BiLSTM(128) -> Dropout(0.5) -> BiLSTM(64) -> Dropout(0.5) -> Dense(64) -> Dropout(0.5) -> Dense(1))
  4. Transformer (linear projection + sinusoidal positional encoding + TransformerEncoder + GAP)
  5. TCN (causal dilated residual blocks with dilations [1, 2, 4, 8])

Loss functions:
  - Unweighted BCE
  - Weighted BCE (w1 = N/(2*N1), w0 = N/(2*N0))
  - Binary Focal Loss (gamma in {1.5, 2.0}, alpha_t tuned on validation)
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedBCELoss(nn.Module):
    """Sample-weighted BCE with w1 = N/(2*N1) and w0 = N/(2*N0) per Step 5.2."""

    def __init__(self, w0: float, w1: float) -> None:
        super().__init__()
        self.w0 = float(w0)
        self.w1 = float(w1)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        weights = torch.where(targets > 0.5, self.w1, self.w0)
        return (bce * weights).mean()


class BinaryFocalLoss(nn.Module):
    """Binary Focal Loss with tunable alpha_t and gamma (1.5 or 2.0) per Step 5.2."""

    def __init__(self, gamma: float = 2.0, alpha: float = 0.5) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.alpha = float(alpha)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = torch.where(targets > 0.5, probs, 1.0 - probs)
        alpha_t = torch.where(targets > 0.5, self.alpha, 1.0 - self.alpha)
        focal_weight = alpha_t * ((1.0 - p_t).clamp(min=1e-6) ** self.gamma)
        return (focal_weight * bce).mean()


def build_loss_fn(
    loss_name: str,
    n_pos: int,
    n_neg: int,
    focal_alpha: float = 0.5,
) -> nn.Module:
    """Factory for Step 5.2 loss configurations."""
    n_total = max(1, n_pos + n_neg)
    w1 = n_total / (2.0 * max(1, n_pos))
    w0 = n_total / (2.0 * max(1, n_neg))

    if loss_name == "bce":
        return nn.BCEWithLogitsLoss()
    if loss_name == "weighted_bce":
        return WeightedBCELoss(w0=w0, w1=w1)
    if loss_name == "focal_1.5":
        return BinaryFocalLoss(gamma=1.5, alpha=focal_alpha)
    if loss_name == "focal_2.0":
        return BinaryFocalLoss(gamma=2.0, alpha=focal_alpha)
    raise ValueError(f"Unknown loss_name: {loss_name}")


class LSTMClassifier(nn.Module):
    """2-layer Bidirectional LSTM baseline."""

    def __init__(self, in_features: int, hidden_size: int = 64, dropout: float = 0.5) -> None:
        super().__init__()
        self.lstm1 = nn.LSTM(
            input_size=in_features,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(
            input_size=hidden_size * 2,
            hidden_size=hidden_size // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.drop2 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size, 64)
        self.drop3 = nn.Dropout(dropout)
        self.fc_out = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm1(x)
        h = self.drop1(h)
        h, _ = self.lstm2(h)
        h = self.drop2(h[:, -1, :])
        h = F.relu(self.fc1(h))
        h = self.drop3(h)
        return self.fc_out(h).squeeze(-1)


class CNNClassifier(nn.Module):
    """1D CNN over causal time window with k=5 and same padding."""

    def __init__(self, in_features: int, dropout: float = 0.5) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_features, 64, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(64)
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(128)
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        self.drop1 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(128, 64)
        self.drop2 = nn.Dropout(dropout)
        self.fc_out = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) -> (B, F, T)
        h = x.transpose(1, 2)
        h = self.pool1(F.relu(self.bn1(self.conv1(h))))
        h = self.pool2(F.relu(self.bn2(self.conv2(h))))
        h = h.mean(dim=-1)  # Global average pooling over time
        h = self.drop1(h)
        h = F.relu(self.fc1(h))
        h = self.drop2(h)
        return self.fc_out(h).squeeze(-1)


class HybridLSTMCNN(nn.Module):
    """Hybrid LSTM-CNN matching Table 4 of Supervisor Protocol (Step 7.1)."""

    def __init__(self, in_features: int, dropout: float = 0.5) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_features, 64, kernel_size=5, padding=2)
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        self.bilstm1 = nn.LSTM(
            input_size=128,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.drop1 = nn.Dropout(dropout)
        self.bilstm2 = nn.LSTM(
            input_size=256,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.drop2 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(128, 64)
        self.drop3 = nn.Dropout(dropout)
        self.fc_out = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        h = x.transpose(1, 2)
        h = self.pool1(F.relu(self.conv1(h)))
        h = self.pool2(F.relu(self.conv2(h)))
        h = h.transpose(1, 2)  # (B, T', 128)
        h, _ = self.bilstm1(h)
        h = self.drop1(h)
        h, _ = self.bilstm2(h)
        h = self.drop2(h[:, -1, :])  # (B, 128)
        h = F.relu(self.fc1(h))
        h = self.drop3(h)
        return self.fc_out(h).squeeze(-1)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class TransformerClassifier(nn.Module):
    """Transformer encoder classifier per Step 7.2."""

    def __init__(
        self,
        in_features: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(in_features, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.fc_out = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.pos_enc(h)
        h = self.encoder(h)
        h = self.norm(h).mean(dim=1)  # Global average pooling
        h = self.drop(h)
        return self.fc_out(h).squeeze(-1)


class CausalConvBlock(nn.Module):
    """Strictly causal dilated residual block for TCN (no right-side future padding)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.drop1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.drop2 = nn.Dropout(dropout)
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, (self.pad, 0))
        h = self.drop1(F.relu(self.bn1(self.conv1(h))))
        h = F.pad(h, (self.pad, 0))
        h = self.drop2(F.relu(self.bn2(self.conv2(h))))
        return F.relu(h + self.downsample(x))


class TCNClassifier(nn.Module):
    """Causal TCN with 4 residual blocks and dilations [1, 2, 4, 8] per Step 7.3."""

    def __init__(
        self,
        in_features: int,
        channels: Tuple[int, ...] = (64, 64, 128, 128),
        kernel_size: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        layers = []
        in_ch = in_features
        for i, out_ch in enumerate(channels):
            dilation = 2 ** i  # 1, 2, 4, 8
            layers.append(
                CausalConvBlock(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
            )
            in_ch = out_ch
        self.network = nn.Sequential(*layers)
        self.fc1 = nn.Linear(in_ch, 64)
        self.drop = nn.Dropout(dropout)
        self.fc_out = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)  # (B, F, T)
        h = self.network(h)
        h = h[:, :, -1]  # Strictly causal last timestep
        h = self.drop(F.relu(self.fc1(h)))
        return self.fc_out(h).squeeze(-1)


DL_MODEL_REGISTRY = {
    "LSTM": LSTMClassifier,
    "CNN": CNNClassifier,
    "Hybrid_LSTM_CNN": HybridLSTMCNN,
    "Transformer": TransformerClassifier,
    "TCN": TCNClassifier,
}


def build_dl_model(model_name: str, in_features: int) -> nn.Module:
    if model_name not in DL_MODEL_REGISTRY:
        raise ValueError(f"Unknown DL model: {model_name}")
    return DL_MODEL_REGISTRY[model_name](in_features=in_features)
