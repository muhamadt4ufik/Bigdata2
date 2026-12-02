"""PyTorch LSTM architecture, baseline models, evaluation metrics, and MC-Dropout forecasting."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

SEASONAL_FEATURES = ["rainfall_mm", "sin_month", "cos_month"]
MULTIVAR_FEATURES = [
    "rainfall_mm",
    "tmax_c",
    "tmin_c",
    "rh_pct",
    "wind_ms",
    "pressure_hpa",
    "temp_range",
    "sin_month",
    "cos_month",
]


class RainfallLSTM(nn.Module):
    """Sequence-to-one LSTM network for monthly rainfall forecasting."""

    def __init__(self, input_dim: int, hidden_dim: int = 32, num_layers: int = 1, dropout: float = 0.2):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout_rate = dropout

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_hidden = self.dropout(out[:, -1, :])
        return self.head(last_hidden).squeeze(-1)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute RMSE, MAE, R2, MAPE, and sMAPE."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-6, None))) * 100.0)
    smape = float(
        np.mean(2.0 * np.abs(y_true - y_pred) / np.clip(np.abs(y_true) + np.abs(y_pred), 1e-6, None)) * 100.0
    )
    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "mape": round(mape, 2),
        "smape": round(smape, 2),
    }


def classify_rainfall_intensity(mm_per_day: float) -> str:
    """Categorize monthly average daily rainfall intensity."""
    if mm_per_day < 3.5:
        return "Rendah"
    if mm_per_day < 7.0:
        return "Menengah"
    if mm_per_day < 10.5:
        return "Tinggi"
    return "Sangat Tinggi"


def train_lstm_model(
    X_train: np.ndarray,
    y_train_sc: np.ndarray,
    X_val: np.ndarray,
    y_val_sc: np.ndarray,
    hidden_dim: int = 32,
    num_layers: int = 1,
    dropout: float = 0.2,
    lr: float = 2e-3,
    weight_decay: float = 1e-3,
    epochs: int = 250,
    batch_size: int = 16,
    seed: int = 42,
) -> Tuple[RainfallLSTM, Dict]:
    """Train a RainfallLSTM model with best-validation checkpointing."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = RainfallLSTM(
        input_dim=X_train.shape[-1],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=15
    )
    criterion = nn.MSELoss()

    dataset = TensorDataset(
        torch.from_numpy(X_train.astype(np.float32)),
        torch.from_numpy(y_train_sc.astype(np.float32)),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    X_val_t = torch.from_numpy(X_val.astype(np.float32))
    y_val_t = torch.from_numpy(y_val_sc.astype(np.float32))
    X_tr_t = torch.from_numpy(X_train.astype(np.float32))
    y_tr_t = torch.from_numpy(y_train_sc.astype(np.float32))

    best_val_loss = float("inf")
    best_epoch = 1
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    train_losses: List[float] = []
    val_losses: List[float] = []

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            tr_loss = float(criterion(model(X_tr_t), y_tr_t).item())
            va_loss = float(criterion(model(X_val_t), y_val_t).item())

        train_losses.append(round(tr_loss, 5))
        val_losses.append(round(va_loss, 5))
        scheduler.step(va_loss)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    history = {
        "epochs": list(range(1, epochs + 1)),
        "train_loss": train_losses,
        "val_loss": val_losses,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
    }
    return model, history


def predict_lstm(model: RainfallLSTM, X: np.ndarray, scaler_y: StandardScaler) -> np.ndarray:
    """Run deterministic LSTM inference and inverse-transform to mm/day."""
    model.eval()
    with torch.no_grad():
        preds_sc = model(torch.from_numpy(X.astype(np.float32))).numpy().reshape(-1, 1)
    preds = scaler_y.inverse_transform(preds_sc).ravel()
    return np.clip(preds, 0.0, None)


def fit_ridge_baseline(
    X_train: np.ndarray, y_train_raw: np.ndarray, alpha: float = 100.0
) -> Ridge:
    """Fit a Ridge Regression baseline on flattened lookback windows."""
    ridge = Ridge(alpha=alpha, random_state=42)
    ridge.fit(X_train.reshape(len(X_train), -1), y_train_raw)
    return ridge


def forecast_future_seasonal_lstm(
    model: RainfallLSTM,
    cont_df: pd.DataFrame,
    scaler_x: StandardScaler,
    scaler_y: StandardScaler,
    lookback: int,
    horizon: int,
    residual_std: float,
    mc_samples: int = 80,
    seed: int = 42,
) -> List[Dict]:
    """Generate recursive multi-step rainfall forecast with MC Dropout + residual uncertainty."""
    tail_df = cont_df.tail(lookback).copy()
    last_date = pd.to_datetime(tail_df["date"].iloc[-1])

    base_raw = tail_df[SEASONAL_FEATURES].values.astype(np.float32)
    det_window = scaler_x.transform(base_raw).astype(np.float32)
    det_preds: List[float] = []
    future_dates = [last_date + pd.DateOffset(months=step) for step in range(1, horizon + 1)]

    model.eval()
    curr_win = det_window.copy()
    with torch.no_grad():
        for dt in future_dates:
            inp = torch.from_numpy(curr_win[None, :, :])
            pred_sc = float(model(inp).item())
            pred_mm = float(max(0.0, scaler_y.inverse_transform([[pred_sc]])[0, 0]))
            det_preds.append(pred_mm)

            m = dt.month
            next_raw = np.array(
                [[pred_mm, np.sin(2.0 * np.pi * m / 12.0), np.cos(2.0 * np.pi * m / 12.0)]],
                dtype=np.float32,
            )
            next_sc = scaler_x.transform(next_raw).astype(np.float32)
            curr_win = np.vstack([curr_win[1:], next_sc])

    torch.manual_seed(seed)
    mc_trajectories = np.zeros((mc_samples, horizon), dtype=np.float64)

    model.train()
    with torch.no_grad():
        for s_idx in range(mc_samples):
            w = det_window.copy()
            for step_idx, dt in enumerate(future_dates):
                inp = torch.from_numpy(w[None, :, :])
                pred_sc = float(model(inp).item())
                pred_mm = float(max(0.0, scaler_y.inverse_transform([[pred_sc]])[0, 0]))
                mc_trajectories[s_idx, step_idx] = pred_mm

                m = dt.month
                next_raw = np.array(
                    [[pred_mm, np.sin(2.0 * np.pi * m / 12.0), np.cos(2.0 * np.pi * m / 12.0)]],
                    dtype=np.float32,
                )
                next_sc = scaler_x.transform(next_raw).astype(np.float32)
                w = np.vstack([w[1:], next_sc])
    model.eval()

    forecasts = []
    for step_idx, dt in enumerate(future_dates):
        pred_mm = det_preds[step_idx]
        mc_std = float(np.std(mc_trajectories[:, step_idx]))
        total_std = float(np.sqrt(mc_std ** 2 + (residual_std * (1.0 + 0.03 * step_idx)) ** 2))
        lower_95 = max(0.0, pred_mm - 1.96 * total_std)
        upper_95 = pred_mm + 1.96 * total_std
        days_in_month = int(dt.days_in_month)
        forecasts.append({
            "month": dt.strftime("%Y-%m"),
            "horizon_step": step_idx + 1,
            "pred_mm_day": round(pred_mm, 3),
            "est_monthly_total_mm": round(pred_mm * days_in_month, 1),
            "lower_95": round(lower_95, 3),
            "upper_95": round(upper_95, 3),
            "category": classify_rainfall_intensity(pred_mm),
        })

    return forecasts


def simulate_multivar_what_if(
    model_mv: RainfallLSTM,
    cont_df: pd.DataFrame,
    scaler_mv_x: StandardScaler,
    scaler_y: StandardScaler,
    lookback: int,
    overrides: Dict[str, float],
) -> Dict:
    """Run live Multivariate LSTM prediction with modified latest-month meteorological conditions."""
    tail_df = cont_df.tail(lookback).copy()
    last_date = pd.to_datetime(tail_df["date"].iloc[-1])
    next_date = last_date + pd.DateOffset(months=1)

    baseline_window = scaler_mv_x.transform(tail_df[MULTIVAR_FEATURES].values).astype(np.float32)
    base_pred = float(predict_lstm(model_mv, baseline_window[None, :, :], scaler_y)[0])

    sim_df = tail_df.copy()
    for col in ["rainfall_mm", "tmax_c", "tmin_c", "rh_pct", "wind_ms", "pressure_hpa"]:
        if col in overrides and overrides[col] is not None:
            delta = float(overrides[col]) - float(sim_df[col].iloc[-1])
            sim_df.iloc[-1, sim_df.columns.get_loc(col)] = float(overrides[col])
            if lookback >= 3:
                sim_df.iloc[-2, sim_df.columns.get_loc(col)] += 0.5 * delta
                sim_df.iloc[-3, sim_df.columns.get_loc(col)] += 0.25 * delta

    sim_df["temp_range"] = sim_df["tmax_c"] - sim_df["tmin_c"]
    sim_window = scaler_mv_x.transform(sim_df[MULTIVAR_FEATURES].values).astype(np.float32)
    sim_pred = float(predict_lstm(model_mv, sim_window[None, :, :], scaler_y)[0])

    return {
        "target_month": next_date.strftime("%Y-%m"),
        "baseline_pred_mm": round(base_pred, 3),
        "simulated_pred_mm": round(sim_pred, 3),
        "delta_mm": round(sim_pred - base_pred, 3),
        "category": classify_rainfall_intensity(sim_pred),
        "latest_actual": {
            "month": str(tail_df["month"].iloc[-1]),
            "rainfall_mm": round(float(tail_df["rainfall_mm"].iloc[-1]), 3),
            "tmax_c": round(float(tail_df["tmax_c"].iloc[-1]), 2),
            "tmin_c": round(float(tail_df["tmin_c"].iloc[-1]), 2),
            "rh_pct": round(float(tail_df["rh_pct"].iloc[-1]), 2),
            "wind_ms": round(float(tail_df["wind_ms"].iloc[-1]), 2),
            "pressure_hpa": round(float(tail_df["pressure_hpa"].iloc[-1]), 2),
        },
    }

