"""Data loading, sheet inspection, gap detection, EDA statistics, and chronological sequence builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import openpyxl
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler

BASE_WEATHER_COLS = [
    "rainfall_mm",
    "tmax_c",
    "tmin_c",
    "rh_pct",
    "wind_ms",
    "pressure_hpa",
]

FEATURE_LABELS_ID = {
    "rainfall_mm": "Curah Hujan (mm/hari)",
    "tmax_c": "Suhu Maksimum (°C)",
    "tmin_c": "Suhu Minimum (°C)",
    "rh_pct": "Kelembapan Relatif (%)",
    "wind_ms": "Kecepatan Angin (m/s)",
    "pressure_hpa": "Tekanan Udara (hPa)",
    "temp_range": "Rentang Suhu (°C)",
}

MONTH_NAMES_ID = [
    "Jan", "Feb", "Mar", "Apr", "Mei", "Jun",
    "Jul", "Agu", "Sep", "Okt", "Nov", "Des",
]


@dataclass
class PreparedData:
    """Container for cleaned dataset, chronological splits, scalers, and EDA."""

    full_df: pd.DataFrame
    continuous_df: pd.DataFrame
    missing_months: List[str]
    train_end_idx: int
    val_end_idx: int
    scaler_y: StandardScaler
    eda_summary: Dict
    dataset_name: str
    sheet_name: str


def list_excel_sheets(excel_path: str | Path) -> List[str]:
    """Return all sheet names inside an .xlsx workbook."""
    wb = openpyxl.load_workbook(excel_path, read_only=True, data_only=True)
    try:
        return list(wb.sheetnames)
    finally:
        wb.close()


def load_rainfall_excel(
    excel_path: str | Path,
    sheet_name: Optional[Union[str, int]] = None,
) -> Tuple[pd.DataFrame, List[str], str]:
    """Load the specified Excel sheet, sort chronologically, and detect missing monthly gaps."""
    sheets = list_excel_sheets(excel_path)
    if not sheets:
        raise ValueError("File Excel tidak memiliki sheet.")

    if sheet_name is None or sheet_name == "":
        target_sheet = sheets[0]
    elif isinstance(sheet_name, int):
        target_sheet = sheets[sheet_name]
    else:
        if sheet_name not in sheets:
            raise ValueError(f"Sheet '{sheet_name}' tidak ditemukan. Sheet tersedia: {sheets}")
        target_sheet = sheet_name

    df = pd.read_excel(excel_path, sheet_name=target_sheet)
    expected_cols = ["month", *BASE_WEATHER_COLS]
    missing_cols = [c for c in expected_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Kolom wajib tidak ditemukan pada sheet '{target_sheet}': {missing_cols}. "
            f"Kolom yang diharapkan: {expected_cols}"
        )

    df = df.copy()
    # Normalize month column to YYYY-MM whether stored as text or Excel date
    parsed_date = pd.to_datetime(df["month"].astype(str).str.slice(0, 10), errors="coerce")
    if parsed_date.isna().any():
        parsed_date = pd.to_datetime(df["month"], errors="coerce")
    if parsed_date.isna().any():
        raise ValueError("Format kolom 'month' tidak valid. Gunakan format YYYY-MM (misal 2020-01).")

    df["date"] = parsed_date.dt.to_period("M").dt.to_timestamp()
    df["month"] = df["date"].dt.strftime("%Y-%m")

    for col in BASE_WEATHER_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["date", "rainfall_mm"]).sort_values("date").drop_duplicates(subset=["month"]).reset_index(drop=True)
    # Interpolate any occasional missing auxiliary weather values
    aux_cols = [c for c in BASE_WEATHER_COLS if c != "rainfall_mm"]
    df[aux_cols] = df[aux_cols].interpolate(method="linear", limit_direction="both")

    df["temp_range"] = df["tmax_c"] - df["tmin_c"]
    cal_m = df["date"].dt.month
    df["cal_month"] = cal_m
    df["sin_month"] = np.sin(2.0 * np.pi * cal_m / 12.0)
    df["cos_month"] = np.cos(2.0 * np.pi * cal_m / 12.0)

    full_range = pd.date_range(df["date"].min(), df["date"].max(), freq="MS")
    missing_dates = full_range.difference(df["date"])
    missing_months = [d.strftime("%Y-%m") for d in missing_dates]
    return df, missing_months, target_sheet


def extract_longest_contiguous_segment(df: pd.DataFrame) -> pd.DataFrame:
    """Find the longest gap-free monthly segment so LSTM windows never jump over missing months."""
    if len(df) <= 1:
        return df.copy()
    month_ord = df["date"].dt.year * 12 + df["date"].dt.month
    is_new_block = month_ord.diff().fillna(1) != 1
    block_ids = is_new_block.cumsum()
    best_block = block_ids.value_counts().idxmax()
    return df[block_ids == best_block].reset_index(drop=True)


def compute_eda_summary(full_df: pd.DataFrame, cont_df: pd.DataFrame, missing_months: List[str]) -> Dict:
    """Compute descriptive statistics, seasonality, correlations, and stationarity test."""
    y = cont_df["rainfall_mm"].values

    # Simple Dickey-Fuller (lag=0) stationarity check on continuous block
    dy = np.diff(y)
    y_lag = y[:-1]
    X_df = np.column_stack([np.ones_like(y_lag), y_lag])
    beta, _, _, _ = np.linalg.lstsq(X_df, dy, rcond=None)
    resid = dy - X_df @ beta
    s2 = float(np.sum(resid ** 2) / max(len(dy) - 2, 1))
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X_df.T @ X_df)))
    df_t_stat = float(beta[1] / se[1])

    t_idx = np.arange(len(y), dtype=np.float64)
    slope, _, _, p_val, _ = stats.linregress(t_idx, y)

    y_ser = pd.Series(y)
    acf = {}
    for lag in [1, 2, 3, 6, 12, 24]:
        if lag < len(y) - 2:
            acf[str(lag)] = round(float(y_ser.autocorr(lag=lag)), 4)

    season_grp = full_df.groupby("cal_month")["rainfall_mm"].agg(["count", "mean", "std", "min", "max"])
    seasonality = []
    for m_idx in range(1, 13):
        if m_idx in season_grp.index:
            row = season_grp.loc[m_idx]
            seasonality.append({
                "month_num": m_idx,
                "label": MONTH_NAMES_ID[m_idx - 1],
                "count": int(row["count"]),
                "mean": round(float(row["mean"]), 3),
                "std": round(float(0.0 if pd.isna(row["std"]) else row["std"]), 3),
                "min": round(float(row["min"]), 3),
                "max": round(float(row["max"]), 3),
            })

    corr_cols = [*BASE_WEATHER_COLS, "temp_range"]
    corr_series = full_df[corr_cols].corr()["rainfall_mm"].drop("rainfall_mm").fillna(0.0)
    correlations = [
        {
            "feature": col,
            "label": FEATURE_LABELS_ID[col],
            "corr": round(float(val), 4),
        }
        for col, val in corr_series.sort_values(key=lambda s: s.abs(), ascending=False).items()
    ]

    desc_stats = {}
    for col in corr_cols:
        s = full_df[col]
        desc_stats[col] = {
            "label": FEATURE_LABELS_ID[col],
            "mean": round(float(s.mean()), 3),
            "std": round(float(s.std()), 3),
            "min": round(float(s.min()), 3),
            "median": round(float(s.median()), 3),
            "max": round(float(s.max()), 3),
        }

    q1, q3 = full_df["rainfall_mm"].quantile([0.25, 0.75])
    iqr = q3 - q1
    outlier_count = int(((full_df["rainfall_mm"] < q1 - 1.5 * iqr) | (full_df["rainfall_mm"] > q3 + 1.5 * iqr)).sum())

    return {
        "total_rows": int(len(full_df)),
        "continuous_rows": int(len(cont_df)),
        "date_start": str(full_df["month"].iloc[0]),
        "date_end": str(full_df["month"].iloc[-1]),
        "continuous_start": str(cont_df["month"].iloc[0]),
        "continuous_end": str(cont_df["month"].iloc[-1]),
        "missing_months_count": len(missing_months),
        "missing_months": missing_months,
        "null_count": int(full_df[BASE_WEATHER_COLS].isna().sum().sum()),
        "duplicate_count": int(full_df["month"].duplicated().sum()),
        "outlier_count": outlier_count,
        "stationarity": {
            "df_t_stat": round(df_t_stat, 3),
            "critical_5pct": -2.87,
            "is_stationary": bool(df_t_stat < -2.87),
            "trend_per_year": round(float(slope * 12.0), 4),
            "trend_p_value": round(float(p_val), 4),
        },
        "autocorrelation": acf,
        "seasonality": seasonality,
        "correlations": correlations,
        "feature_stats": desc_stats,
    }


def prepare_data(
    excel_path: str | Path,
    sheet_name: Optional[Union[str, int]] = None,
    train_end_date: str = "2019-12-01",
    val_end_date: str = "2022-12-01",
) -> PreparedData:
    """Prepare longest continuous chronological segment and train-only target scaler."""
    full_df, missing_months, resolved_sheet = load_rainfall_excel(excel_path, sheet_name=sheet_name)
    cont_df = extract_longest_contiguous_segment(full_df)

    if len(cont_df) < 36:
        raise ValueError(
            f"Data kontinu pada sheet '{resolved_sheet}' hanya {len(cont_df)} bulan. "
            "Minimal dibutuhkan 36 bulan kontinu untuk pelatihan LSTM."
        )

    # Use canonical 2019-12 / 2022-12 split when applicable; otherwise proportional 73% / 12% / 15%
    cand_train = int((cont_df["date"] <= pd.Timestamp(train_end_date)).sum())
    cand_val = int((cont_df["date"] <= pd.Timestamp(val_end_date)).sum())
    if cand_train >= 36 and cand_val > cand_train + 6 and (len(cont_df) - cand_val) >= 6:
        train_end_idx = cand_train
        val_end_idx = cand_val
    else:
        n = len(cont_df)
        train_end_idx = max(24, int(round(n * 0.72)))
        val_end_idx = min(n - 6, max(train_end_idx + 6, int(round(n * 0.85))))

    scaler_y = StandardScaler()
    scaler_y.fit(cont_df.loc[: train_end_idx - 1, ["rainfall_mm"]].values)

    eda_summary = compute_eda_summary(full_df, cont_df, missing_months)
    eda_summary["splits"] = {
        "train_count": train_end_idx,
        "train_range": f"{cont_df['month'].iloc[0]} s.d. {cont_df['month'].iloc[train_end_idx - 1]}",
        "val_count": val_end_idx - train_end_idx,
        "val_range": f"{cont_df['month'].iloc[train_end_idx]} s.d. {cont_df['month'].iloc[val_end_idx - 1]}",
        "test_count": len(cont_df) - val_end_idx,
        "test_range": f"{cont_df['month'].iloc[val_end_idx]} s.d. {cont_df['month'].iloc[-1]}",
    }

    return PreparedData(
        full_df=full_df,
        continuous_df=cont_df,
        missing_months=missing_months,
        train_end_idx=train_end_idx,
        val_end_idx=val_end_idx,
        scaler_y=scaler_y,
        eda_summary=eda_summary,
        dataset_name=Path(excel_path).name,
        sheet_name=resolved_sheet,
    )


def build_supervised_sequences(
    cont_df: pd.DataFrame,
    feature_cols: List[str],
    lookback: int,
    train_end_idx: int,
    val_end_idx: int,
    scaler_y: StandardScaler,
) -> Dict:
    """Scale features strictly on train split and construct chronological lookback sequences."""
    scaler_x = StandardScaler()
    scaler_x.fit(cont_df.loc[: train_end_idx - 1, feature_cols].values)
    X_scaled_all = scaler_x.transform(cont_df[feature_cols].values)

    y_raw_all = cont_df["rainfall_mm"].values.astype(np.float32)
    y_scaled_all = scaler_y.transform(y_raw_all.reshape(-1, 1)).ravel().astype(np.float32)
    months_all = cont_df["month"].tolist()

    def slice_window(start_idx: int, end_idx: int):
        X_list, y_sc_list, y_raw_list, m_list = [], [], [], []
        for i in range(start_idx, end_idx):
            X_list.append(X_scaled_all[i - lookback : i])
            y_sc_list.append(y_scaled_all[i])
            y_raw_list.append(y_raw_all[i])
            m_list.append(months_all[i])
        return (
            np.array(X_list, dtype=np.float32),
            np.array(y_sc_list, dtype=np.float32),
            np.array(y_raw_list, dtype=np.float32),
            m_list,
        )

    X_train, y_train_sc, y_train_raw, m_train = slice_window(lookback, train_end_idx)
    X_val, y_val_sc, y_val_raw, m_val = slice_window(train_end_idx, val_end_idx)
    X_test, y_test_sc, y_test_raw, m_test = slice_window(val_end_idx, len(cont_df))

    return {
        "scaler_x": scaler_x,
        "X_train": X_train,
        "y_train_sc": y_train_sc,
        "y_train_raw": y_train_raw,
        "months_train": m_train,
        "X_val": X_val,
        "y_val_sc": y_val_sc,
        "y_val_raw": y_val_raw,
        "months_val": m_val,
        "X_test": X_test,
        "y_test_sc": y_test_sc,
        "y_test_raw": y_test_raw,
        "months_test": m_test,
    }

