"""End-to-end training, evaluation, and artifact serialization pipeline."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
import torch

from src.data_utils import (
    BASE_WEATHER_COLS,
    build_supervised_sequences,
    prepare_data,
)
from src.models import (
    MULTIVAR_FEATURES,
    SEASONAL_FEATURES,
    compute_metrics,
    fit_ridge_baseline,
    forecast_future_seasonal_lstm,
    predict_lstm,
    train_lstm_model,
)

DEFAULT_EXCEL = Path("DTA_Toba_Rata_Rata_Bulanan.xlsx")
ARTIFACTS_DIR = Path("artifacts")


def run_training_pipeline(
    excel_path: str | Path = DEFAULT_EXCEL,
    sheet_name: Optional[Union[str, int]] = None,
    artifacts_dir: str | Path = ARTIFACTS_DIR,
    lookback: int = 12,
    hidden_dim: int = 32,
    num_layers: int = 1,
    dropout: float = 0.2,
    epochs: int = 250,
    lr: float = 2e-3,
    forecast_horizon: int = 12,
) -> Dict:
    """Train Seasonal LSTM, Multivariate LSTM, and baselines, then export artifacts."""
    artifacts_path = Path(artifacts_dir)
    artifacts_path.mkdir(parents=True, exist_ok=True)

    prepared = prepare_data(excel_path, sheet_name=sheet_name)
    cont_df = prepared.continuous_df
    train_end_idx = prepared.train_end_idx
    val_end_idx = prepared.val_end_idx
    scaler_y = prepared.scaler_y

    # Ensure lookback fits training length
    lookback = min(lookback, max(3, train_end_idx - 12))

    ds_seas = build_supervised_sequences(
        cont_df, SEASONAL_FEATURES, lookback, train_end_idx, val_end_idx, scaler_y
    )
    ds_mv = build_supervised_sequences(
        cont_df, MULTIVAR_FEATURES, lookback, train_end_idx, val_end_idx, scaler_y
    )

    y_train_raw = ds_seas["y_train_raw"]
    y_val_raw = ds_seas["y_val_raw"]
    y_test_raw = ds_seas["y_test_raw"]

    # Seasonal Naive (t - 12, or fallback to t - lookback)
    y_all = cont_df["rainfall_mm"].values
    lag_step = 12 if train_end_idx > 12 else lookback
    naive_val = y_all[train_end_idx - lag_step : val_end_idx - lag_step]
    naive_test = y_all[val_end_idx - lag_step : len(cont_df) - lag_step]

    # Ridge Regression baseline
    ridge = fit_ridge_baseline(ds_mv["X_train"], y_train_raw, alpha=100.0)
    ridge_train = np.clip(ridge.predict(ds_mv["X_train"].reshape(len(ds_mv["X_train"]), -1)), 0.0, None)
    ridge_val = np.clip(ridge.predict(ds_mv["X_val"].reshape(len(ds_mv["X_val"]), -1)), 0.0, None)
    ridge_test = np.clip(ridge.predict(ds_mv["X_test"].reshape(len(ds_mv["X_test"]), -1)), 0.0, None)

    # Multivariate LSTM
    mv_hidden = max(hidden_dim, 48)
    mv_layers = max(num_layers, 2)
    mv_dropout = max(dropout, 0.25)
    mv_model, mv_history = train_lstm_model(
        ds_mv["X_train"],
        ds_mv["y_train_sc"],
        ds_mv["X_val"],
        ds_mv["y_val_sc"],
        hidden_dim=mv_hidden,
        num_layers=mv_layers,
        dropout=mv_dropout,
        lr=1.5e-3,
        weight_decay=1e-3,
        epochs=epochs,
    )
    mv_train_pred = predict_lstm(mv_model, ds_mv["X_train"], scaler_y)
    mv_val_pred = predict_lstm(mv_model, ds_mv["X_val"], scaler_y)
    mv_test_pred = predict_lstm(mv_model, ds_mv["X_test"], scaler_y)

    # Primary Model: Seasonal LSTM
    seas_model, seas_history = train_lstm_model(
        ds_seas["X_train"],
        ds_seas["y_train_sc"],
        ds_seas["X_val"],
        ds_seas["y_val_sc"],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        lr=lr,
        weight_decay=1e-3,
        epochs=epochs,
    )
    seas_train_pred = predict_lstm(seas_model, ds_seas["X_train"], scaler_y)
    seas_val_pred = predict_lstm(seas_model, ds_seas["X_val"], scaler_y)
    seas_test_pred = predict_lstm(seas_model, ds_seas["X_test"], scaler_y)

    val_residuals = y_val_raw - seas_val_pred
    residual_std = float(np.std(val_residuals, ddof=1)) if len(val_residuals) > 1 else float(np.std(val_residuals))

    future_forecast = forecast_future_seasonal_lstm(
        model=seas_model,
        cont_df=cont_df,
        scaler_x=ds_seas["scaler_x"],
        scaler_y=scaler_y,
        lookback=lookback,
        horizon=forecast_horizon,
        residual_std=residual_std,
    )

    model_comparison = [
        {
            "id": "seasonal_naive",
            "name": "Seasonal Naive (t-12)",
            "type": "Baseline Statistik",
            "train": None,
            "val": compute_metrics(y_val_raw, naive_val),
            "test": compute_metrics(y_test_raw, naive_test),
        },
        {
            "id": "ridge",
            "name": "Ridge Regression",
            "type": "Baseline ML Linear",
            "train": compute_metrics(y_train_raw, ridge_train),
            "val": compute_metrics(y_val_raw, ridge_val),
            "test": compute_metrics(y_test_raw, ridge_test),
        },
        {
            "id": "multivar_lstm",
            "name": "Multivariate LSTM",
            "type": "Deep Learning (6 Fitur Cuaca)",
            "train": compute_metrics(y_train_raw, mv_train_pred),
            "val": compute_metrics(y_val_raw, mv_val_pred),
            "test": compute_metrics(y_test_raw, mv_test_pred),
        },
        {
            "id": "seasonal_lstm",
            "name": "Seasonal LSTM (Terpilih)",
            "type": "Deep Learning (Curah Hujan + Siklikal)",
            "train": compute_metrics(y_train_raw, seas_train_pred),
            "val": compute_metrics(y_val_raw, seas_val_pred),
            "test": compute_metrics(y_test_raw, seas_test_pred),
        },
    ]

    pred_lookup = {}
    for m_str, pred_v, split_lbl in (
        list(zip(ds_seas["months_train"], seas_train_pred, ["train"] * len(seas_train_pred)))
        + list(zip(ds_seas["months_val"], seas_val_pred, ["val"] * len(seas_val_pred)))
        + list(zip(ds_seas["months_test"], seas_test_pred, ["test"] * len(seas_test_pred)))
    ):
        pred_lookup[m_str] = {"pred": round(float(pred_v), 3), "split": split_lbl}

    mv_test_lookup = {m_str: round(float(v), 3) for m_str, v in zip(ds_mv["months_test"], mv_test_pred)}
    ridge_test_lookup = {m_str: round(float(v), 3) for m_str, v in zip(ds_mv["months_test"], ridge_test)}
    cont_months = set(cont_df["month"].tolist())

    records = []
    for _, row in prepared.full_df.iterrows():
        m_str = row["month"]
        p_info = pred_lookup.get(m_str)
        records.append({
            "month": m_str,
            "rainfall_mm": round(float(row["rainfall_mm"]), 3),
            "tmax_c": round(float(row["tmax_c"]), 2),
            "tmin_c": round(float(row["tmin_c"]), 2),
            "rh_pct": round(float(row["rh_pct"]), 2),
            "wind_ms": round(float(row["wind_ms"]), 2),
            "pressure_hpa": round(float(row["pressure_hpa"]), 2),
            "temp_range": round(float(row["temp_range"]), 2),
            "split": p_info["split"] if p_info else ("warmup" if m_str in cont_months else "pre_gap"),
            "lstm_pred": p_info["pred"] if p_info else None,
            "mv_lstm_pred": mv_test_lookup.get(m_str),
            "ridge_pred": ridge_test_lookup.get(m_str),
        })

    test_residuals_series = [
        {
            "month": m_str,
            "actual": round(float(a), 3),
            "predicted": round(float(p), 3),
            "residual": round(float(a - p), 3),
        }
        for m_str, a, p in zip(ds_seas["months_test"], y_test_raw, seas_test_pred)
    ]

    latest_row = cont_df.iloc[-1]

    # Preprocessing summary (strictly fit on Train split)
    mv_scaler = ds_mv["scaler_x"]
    scaling_summary = []
    for idx_col, col_name in enumerate(MULTIVAR_FEATURES[:7]):
        raw_vals = cont_df.loc[: train_end_idx - 1, col_name].values
        sc_vals = (raw_vals - mv_scaler.mean_[idx_col]) / mv_scaler.scale_[idx_col]
        scaling_summary.append({
            "feature": col_name,
            "raw_mean": round(float(mv_scaler.mean_[idx_col]), 3),
            "raw_std": round(float(mv_scaler.scale_[idx_col]), 3),
            "raw_range": f"{float(np.min(raw_vals)):.2f} .. {float(np.max(raw_vals)):.2f}",
            "scaled_range": f"{float(np.min(sc_vals)):.2f} .. {float(np.max(sc_vals)):.2f}",
        })

    preprocessing_info = {
        "total_rows": prepared.eda_summary["total_rows"],
        "continuous_rows": prepared.eda_summary["continuous_rows"],
        "missing_months_count": prepared.eda_summary["missing_months_count"],
        "missing_months_label": (
            f"{prepared.missing_months[0]} s.d. {prepared.missing_months[-1]}"
            if prepared.missing_months else "Tidak ada"
        ),
        "null_count": prepared.eda_summary["null_count"],
        "outlier_count": prepared.eda_summary["outlier_count"],
        "sequence_counts": {
            "train": int(len(ds_seas["X_train"])),
            "val": int(len(ds_seas["X_val"])),
            "test": int(len(ds_seas["X_test"])),
            "lookback": int(lookback),
        },
        "engineered_features": [
            "temp_range = tmax_c - tmin_c",
            "sin_month = sin(2*pi*bulan/12)",
            "cos_month = cos(2*pi*bulan/12)",
        ],
        "scaler_method": "StandardScaler (Z-score, di-fit hanya pada data Train)",
        "scaling_summary": scaling_summary,
    }

    # Overfitting & Generalization diagnostics
    seas_comp = model_comparison[-1]
    mv_comp = model_comparison[-2]
    seas_tr_rmse = seas_comp["train"]["rmse"]
    seas_va_rmse = seas_comp["val"]["rmse"]
    seas_te_rmse = seas_comp["test"]["rmse"]
    val_train_ratio = round(seas_va_rmse / max(seas_tr_rmse, 1e-6), 3)
    best_ep = seas_history["best_epoch"]
    best_tr_loss = seas_history["train_loss"][best_ep - 1]
    best_va_loss = seas_history["val_loss"][best_ep - 1]
    loss_gap = round(float(best_va_loss - best_tr_loss), 5)

    if seas_comp["test"]["r2"] < 0:
        diag_status = "Underfitting"
    elif val_train_ratio <= 1.25:
        diag_status = "Good Fit (Terkendali)"
    else:
        diag_status = "Overfitting Ringan"

    overfitting_diagnostics = {
        "status": diag_status,
        "seasonal_lstm": {
            "train_rmse": seas_tr_rmse,
            "val_rmse": seas_va_rmse,
            "test_rmse": seas_te_rmse,
            "val_train_ratio": val_train_ratio,
            "best_epoch": best_ep,
            "total_epochs": epochs,
            "train_loss_at_best": best_tr_loss,
            "val_loss_at_best": best_va_loss,
            "loss_gap": loss_gap,
        },
        "multivar_lstm": {
            "train_rmse": mv_comp["train"]["rmse"],
            "val_rmse": mv_comp["val"]["rmse"],
            "test_rmse": mv_comp["test"]["rmse"],
            "val_train_ratio": round(mv_comp["val"]["rmse"] / max(mv_comp["train"]["rmse"], 1e-6), 3),
            "best_epoch": mv_history["best_epoch"],
        },
        "regularization": [
            f"Dropout ({dropout} pada Seasonal, {mv_dropout} pada Multivariate)",
            "AdamW Weight Decay (1e-3)",
            "Gradient Clipping (max_norm = 1.0)",
            "ReduceLROnPlateau (factor = 0.5, patience = 15)",
            "Early Checkpointing pada Validation MSE minimum",
        ],
    }

    dashboard_data = {
        "source": {
            "dataset_name": prepared.dataset_name,
            "sheet_name": prepared.sheet_name,
            "excel_path": str(Path(excel_path).as_posix()),
        },
        "config": {
            "lookback": lookback,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "epochs": epochs,
            "lr": lr,
            "mv_hidden_dim": mv_hidden,
            "mv_num_layers": mv_layers,
            "mv_dropout": mv_dropout,
            "residual_std": round(residual_std, 4),
            "forecast_horizon": forecast_horizon,
        },
        "eda": prepared.eda_summary,
        "preprocessing": preprocessing_info,
        "overfitting": overfitting_diagnostics,
        "model_comparison": model_comparison,
        "training_history": {
            "seasonal_lstm": seas_history,
            "multivar_lstm": mv_history,
        },
        "timeline": records,
        "test_details": test_residuals_series,
        "future_forecast": future_forecast,
        "latest_observation": {
            "month": str(latest_row["month"]),
            **{col: round(float(latest_row[col]), 3) for col in BASE_WEATHER_COLS},
        },
    }

    torch.save(
        {
            "seas_state": seas_model.state_dict(),
            "seas_config": {
                "input_dim": len(SEASONAL_FEATURES),
                "hidden_dim": hidden_dim,
                "num_layers": num_layers,
                "dropout": dropout,
            },
            "mv_state": mv_model.state_dict(),
            "mv_config": {
                "input_dim": len(MULTIVAR_FEATURES),
                "hidden_dim": mv_hidden,
                "num_layers": mv_layers,
                "dropout": mv_dropout,
            },
            "lookback": lookback,
            "residual_std": residual_std,
            "excel_path": str(excel_path),
            "sheet_name": prepared.sheet_name,
        },
        artifacts_path / "models_bundle.pt",
    )

    with open(artifacts_path / "scalers.pkl", "wb") as f:
        pickle.dump(
            {
                "scaler_y": scaler_y,
                "scaler_seas_x": ds_seas["scaler_x"],
                "scaler_mv_x": ds_mv["scaler_x"],
            },
            f,
        )

    with open(artifacts_path / "dashboard_data.json", "w", encoding="utf-8") as f:
        json.dump(dashboard_data, f, ensure_ascii=False, indent=2)

    return dashboard_data

