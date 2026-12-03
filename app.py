"""Flask web server and PyTorch LSTM inference API for the DTA Toba Rainfall Dashboard."""

from __future__ import annotations

import json
import pickle
import uuid
from pathlib import Path
from typing import Dict

import torch
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from src.data_utils import list_excel_sheets, prepare_data
from src.models import (
    RainfallLSTM,
    forecast_future_seasonal_lstm,
    simulate_multivar_what_if,
)
from src.pipeline import ARTIFACTS_DIR, DEFAULT_EXCEL, run_training_pipeline

app = Flask(__name__)
UPLOADS_DIR = Path("uploads")
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


class ModelRegistry:
    """Holds loaded PyTorch LSTM models, scalers, and cached dashboard payload."""

    def __init__(self) -> None:
        self.dashboard_data: Dict = {}
        self.seas_model: RainfallLSTM | None = None
        self.mv_model: RainfallLSTM | None = None
        self.scalers: Dict = {}
        self.lookback: int = 12
        self.residual_std: float = 2.0
        self.excel_path: Path = DEFAULT_EXCEL
        self.sheet_name: str | None = None
        self.prepared = None

    def load(self) -> None:
        bundle_path = ARTIFACTS_DIR / "models_bundle.pt"
        scalers_path = ARTIFACTS_DIR / "scalers.pkl"
        data_path = ARTIFACTS_DIR / "dashboard_data.json"

        if not (bundle_path.exists() and scalers_path.exists() and data_path.exists()):
            run_training_pipeline(excel_path=self.excel_path, sheet_name=self.sheet_name, artifacts_dir=ARTIFACTS_DIR)

        try:
            with open(data_path, "r", encoding="utf-8") as f:
                self.dashboard_data = json.load(f)
            with open(scalers_path, "rb") as f:
                self.scalers = pickle.load(f)
            bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
        except Exception:
            run_training_pipeline(excel_path=self.excel_path, sheet_name=self.sheet_name, artifacts_dir=ARTIFACTS_DIR)
            with open(data_path, "r", encoding="utf-8") as f:
                self.dashboard_data = json.load(f)
            with open(scalers_path, "rb") as f:
                self.scalers = pickle.load(f)
            bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)

        self.seas_model = RainfallLSTM(**bundle["seas_config"])
        self.seas_model.load_state_dict(bundle["seas_state"])
        self.seas_model.eval()

        self.mv_model = RainfallLSTM(**bundle["mv_config"])
        self.mv_model.load_state_dict(bundle["mv_state"])
        self.mv_model.eval()

        self.lookback = int(bundle["lookback"])
        self.residual_std = float(bundle["residual_std"])
        saved_excel = Path(bundle.get("excel_path", str(DEFAULT_EXCEL)))
        self.excel_path = saved_excel if saved_excel.exists() else DEFAULT_EXCEL
        self.sheet_name = bundle.get("sheet_name")
        self.prepared = prepare_data(self.excel_path, sheet_name=self.sheet_name)


registry = ModelRegistry()
registry.load()


@app.route("/")
def index():
    """Render the interactive HTML dashboard."""
    return render_template("index.html")


@app.route("/api/dashboard", methods=["GET"])
def api_dashboard():
    """Return full EDA, model comparison, historical series, and default forecast."""
    return jsonify(registry.dashboard_data)


@app.route("/api/inspect-excel", methods=["POST"])
def api_inspect_excel():
    """Inspect uploaded .xlsx file and return available sheet names."""
    if "file" not in request.files:
        return jsonify({"error": "File .xlsx belum dipilih."}), 400
    f = request.files["file"]
    if not f or not f.filename:
        return jsonify({"error": "Nama file kosong."}), 400
    safe_name = secure_filename(f.filename)
    if not safe_name.lower().endswith(".xlsx"):
        return jsonify({"error": "Format file harus .xlsx"}), 400

    temp_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
    saved_path = UPLOADS_DIR / temp_name
    f.save(saved_path)

    try:
        sheets = list_excel_sheets(saved_path)
    except Exception as exc:
        saved_path.unlink(missing_ok=True)
        return jsonify({"error": f"Gagal membaca file Excel: {exc}"}), 400

    return jsonify({
        "filename": f.filename,
        "temp_file": temp_name,
        "sheets": sheets,
    })


@app.route("/api/upload-process", methods=["POST"])
def api_upload_process():
    """Process selected Excel file + sheet with Python LSTM pipeline and refresh dashboard."""
    try:
        temp_file = request.form.get("temp_file", "").strip()
        sheet_name = request.form.get("sheet_name", "").strip() or None
        horizon = max(1, min(24, int(request.form.get("horizon", 12))))

        if "file" in request.files and request.files["file"].filename:
            f = request.files["file"]
            safe_name = secure_filename(f.filename)
            if not safe_name.lower().endswith(".xlsx"):
                return jsonify({"error": "Format file harus .xlsx"}), 400
            target_path = UPLOADS_DIR / f"{uuid.uuid4().hex[:8]}_{safe_name}"
            f.save(target_path)
        elif temp_file:
            target_path = UPLOADS_DIR / Path(temp_file).name
            if not target_path.exists():
                return jsonify({"error": "File sementara tidak ditemukan. Silakan Browse ulang."}), 400
        else:
            return jsonify({"error": "Silakan pilih file .xlsx terlebih dahulu."}), 400

        run_training_pipeline(
            excel_path=target_path,
            sheet_name=sheet_name,
            artifacts_dir=ARTIFACTS_DIR,
            forecast_horizon=horizon,
        )
        registry.excel_path = target_path
        registry.sheet_name = sheet_name
        registry.load()
        return jsonify(registry.dashboard_data)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/forecast", methods=["GET"])
def api_forecast():
    """Generate live multi-step Seasonal LSTM forecast for requested horizon (1-24 months)."""
    horizon = request.args.get("horizon", default=12, type=int)
    horizon = max(1, min(24, horizon))
    forecasts = forecast_future_seasonal_lstm(
        model=registry.seas_model,
        cont_df=registry.prepared.continuous_df,
        scaler_x=registry.scalers["scaler_seas_x"],
        scaler_y=registry.scalers["scaler_y"],
        lookback=registry.lookback,
        horizon=horizon,
        residual_std=registry.residual_std,
    )
    return jsonify({"horizon": horizon, "forecast": forecasts})


@app.route("/api/simulate", methods=["POST"])
def api_simulate():
    """Run live Multivariate LSTM What-If scenario simulation."""
    payload = request.get_json(silent=True) or {}
    allowed = ("rainfall_mm", "tmax_c", "tmin_c", "rh_pct", "wind_ms", "pressure_hpa")
    overrides = {}
    for key in allowed:
        if key in payload and payload[key] is not None:
            overrides[key] = float(payload[key])

    result = simulate_multivar_what_if(
        model_mv=registry.mv_model,
        cont_df=registry.prepared.continuous_df,
        scaler_mv_x=registry.scalers["scaler_mv_x"],
        scaler_y=registry.scalers["scaler_y"],
        lookback=registry.lookback,
        overrides=overrides,
    )
    return jsonify(result)


@app.route("/api/retrain", methods=["POST"])
def api_retrain():
    """Retrain LSTM models with custom hyperparameters and reload registry."""
    payload = request.get_json(silent=True) or {}
    lookback = max(3, min(24, int(payload.get("lookback", 12))))
    hidden_dim = max(8, min(128, int(payload.get("hidden_dim", 32))))
    epochs = max(50, min(400, int(payload.get("epochs", 250))))
    dropout = max(0.0, min(0.5, float(payload.get("dropout", 0.2))))
    horizon = max(1, min(24, int(payload.get("horizon", 12))))

    run_training_pipeline(
        excel_path=registry.excel_path,
        sheet_name=registry.sheet_name,
        artifacts_dir=ARTIFACTS_DIR,
        lookback=lookback,
        hidden_dim=hidden_dim,
        dropout=dropout,
        epochs=epochs,
        forecast_horizon=horizon,
    )
    registry.load()
    return jsonify(registry.dashboard_data)


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    app.run(host=host, port=port, debug=False)
