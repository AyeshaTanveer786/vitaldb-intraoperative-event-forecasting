"""Multi-task and single-task neural networks with fixed and learned uncertainty weights."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.calibration import IsotonicRegression
from torch.utils.data import DataLoader, TensorDataset

from anesthesia_aml.baselines import build_preprocessor


class SharedTrunkMLP(nn.Module):
    """Shared tabular MLP with dual task heads and learned homoscedastic task weights."""

    def __init__(self, in_features: int, hidden_dim: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.head_hypo = nn.Linear(hidden_dim // 2, 1)
        self.head_desat = nn.Linear(hidden_dim // 2, 1)
        self.log_var_hypo = nn.Parameter(torch.zeros(1))
        self.log_var_desat = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        return self.head_hypo(h).squeeze(-1), self.head_desat(h).squeeze(-1)


@dataclass
class TrainedNNBundle:
    preprocessor: Any
    state_dict: dict[str, Any]
    in_features: int
    calibrators: dict[str, IsotonicRegression]
    mode: str
    seed: int

    def predict_proba(self, df: pd.DataFrame, feature_cols: list[str]) -> dict[str, np.ndarray]:
        X = self.preprocessor.transform(df[feature_cols]).astype(np.float32)
        model = SharedTrunkMLP(self.in_features)
        model.load_state_dict(self.state_dict)
        model.eval()
        with torch.no_grad():
            logits_h, logits_d = model(torch.from_numpy(X))
            raw_h = torch.sigmoid(logits_h).numpy()
            raw_d = torch.sigmoid(logits_d).numpy()
        return {
            "hypotension": np.clip(self.calibrators["hypotension"].transform(raw_h), 0.0, 1.0),
            "desaturation": np.clip(self.calibrators["desaturation"].transform(raw_d), 0.0, 1.0),
        }


def train_neural_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    *,
    mode: str = "multitask_learned",
    seed: int = 42,
    epochs: int = 16,
    batch_size: int = 512,
    lr: float = 1e-3,
) -> TrainedNNBundle:
    """Train 'single_hypo', 'single_desat', 'multitask_fixed', or 'multitask_learned'."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    pre = build_preprocessor(feature_cols, scale_numeric=True)
    X_train = pre.fit_transform(train_df[feature_cols]).astype(np.float32)
    X_val = pre.transform(val_df[feature_cols]).astype(np.float32)

    yh_train = train_df["hypotension"].to_numpy(dtype=np.float32)
    yd_train = train_df["desaturation"].to_numpy(dtype=np.float32)
    yh_val = val_df["hypotension"].to_numpy(dtype=np.float32)
    yd_val = val_df["desaturation"].to_numpy(dtype=np.float32)

    pos_w_h = torch.tensor([min((yh_train == 0).sum() / max(yh_train.sum(), 1.0), 15.0)])
    pos_w_d = torch.tensor([min((yd_train == 0).sum() / max(yd_train.sum(), 1.0), 40.0)])
    bce_h = nn.BCEWithLogitsLoss(pos_weight=pos_w_h)
    bce_d = nn.BCEWithLogitsLoss(pos_weight=pos_w_d)

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_train),
            torch.from_numpy(yh_train),
            torch.from_numpy(yd_train),
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    model = SharedTrunkMLP(in_features=X_train.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    X_val_t = torch.from_numpy(X_val)
    yh_val_t = torch.from_numpy(yh_val)
    yd_val_t = torch.from_numpy(yd_val)

    for _ in range(epochs):
        model.train()
        for bx, byh, byd in train_loader:
            optimizer.zero_grad()
            lh, ld = model(bx)
            loss_h = bce_h(lh, byh)
            loss_d = bce_d(ld, byd)

            if mode == "single_hypo":
                loss = loss_h
            elif mode == "single_desat":
                loss = loss_d
            elif mode == "multitask_fixed":
                loss = 0.5 * loss_h + 0.5 * loss_d
            elif mode == "multitask_learned":
                prec_h = torch.exp(-model.log_var_hypo)
                prec_d = torch.exp(-model.log_var_desat)
                loss = (prec_h * loss_h + model.log_var_hypo) + (
                    prec_d * loss_d + model.log_var_desat
                )
            else:
                raise ValueError(f"Unknown mode: {mode}")

            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            vlh, vld = model(X_val_t)
            v_loss_h = float(bce_h(vlh, yh_val_t).item())
            v_loss_d = float(bce_d(vld, yd_val_t).item())
            val_loss = (
                v_loss_h
                if mode == "single_hypo"
                else v_loss_d
                if mode == "single_desat"
                else 0.5 * (v_loss_h + v_loss_d)
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        vlh, vld = model(X_val_t)
        raw_val_h = torch.sigmoid(vlh).numpy()
        raw_val_d = torch.sigmoid(vld).numpy()

    cal_h = IsotonicRegression(out_of_bounds="clip").fit(raw_val_h, yh_val)
    cal_d = IsotonicRegression(out_of_bounds="clip").fit(raw_val_d, yd_val)

    return TrainedNNBundle(
        preprocessor=pre,
        state_dict=best_state,
        in_features=X_train.shape[1],
        calibrators={"hypotension": cal_h, "desaturation": cal_d},
        mode=mode,
        seed=seed,
    )