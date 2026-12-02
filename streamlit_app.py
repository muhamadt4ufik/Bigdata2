"""Streamlit Community Cloud entrypoint for the DTA Toba LSTM Rainfall Dashboard."""

from __future__ import annotations

import base64
import json
import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

from src.data_utils import list_excel_sheets, prepare_data
from src.models import (
    RainfallLSTM,
    forecast_future_seasonal_lstm,
    simulate_multivar_what_if,
)
from src.pipeline import ARTIFACTS_DIR, DEFAULT_EXCEL, run_training_pipeline

st.set_page_config(
    page_title="Dashboard Prediksi Curah Hujan DTA Toba — LSTM",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

UPLOADS_DIR = Path("uploads")
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


BG_URL = ""  # opsional: isi URL GitHub Pages, mis. "https://username.github.io/repo/nature.jpg"


def _load_bg_layer() -> str:
    """Latar gambar: pakai BG_URL kalau diisi, jika tidak cari file di folder static/."""
    if BG_URL:
        return f"url('{BG_URL}') center center / cover fixed no-repeat,"
    for name in ("nature.jpg", "nature.jpeg", "bg_toba_nature.jpg"):
        path = Path("static") / name
        if path.exists():
            b64 = base64.b64encode(path.read_bytes()).decode("ascii")
            return f"url('data:image/jpeg;base64,{b64}') center center / cover fixed no-repeat,"
    return ""


def inject_futuristic_theme() -> None:
    bg_layer = _load_bg_layer()
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Orbitron:wght@600;700;800&family=Rajdhani:wght@500;600;700&display=swap');

        header[data-testid="stHeader"] {{
            background: rgba(3, 9, 22, 0.35) !important;
            backdrop-filter: blur(6px);
        }}
        [data-testid="stAppViewContainer"] {{
            background:
                linear-gradient(180deg, rgba(3, 10, 24, 0.46) 0%, rgba(5, 16, 38, 0.58) 55%, rgba(3, 9, 22, 0.74) 100%),
                {bg_layer}
                #030916 !important;
            color: #eaf4ff;
            font-family: 'Rajdhani', 'Segoe UI', sans-serif;
        }}
        [data-testid="stMain"] {{
            background: transparent !important;
        }}
        .block-container {{
            max-width: 1380px;
            padding-top: 3.6rem !important;
            padding-bottom: 2.5rem;
        }}
        @keyframes pulseBeacon {{
            0%, 100% {{ opacity: 1; transform: scale(1); box-shadow: 0 0 8px #22c55e, 0 0 16px #22c55e; }}
            50% {{ opacity: 0.35; transform: scale(0.82); box-shadow: 0 0 3px #22c55e; }}
        }}
        @keyframes tickerScroll {{
            0% {{ transform: translateX(0); }}
            100% {{ transform: translateX(-50%); }}
        }}
        @keyframes holoSweep {{
            0% {{ transform: translateX(-120%) skewX(-18deg); }}
            100% {{ transform: translateX(240%) skewX(-18deg); }}
        }}
        @keyframes cardReveal {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        .cyber-ticker {{
            display: flex; align-items: center; gap: 12px; padding: 8px 14px;
            background: linear-gradient(90deg, rgba(7,20,43,0.92), rgba(13,35,76,0.9), rgba(7,20,43,0.92));
            border: 1px solid rgba(255,215,0,0.45); border-radius: 10px;
            margin-bottom: 12px; overflow: hidden; backdrop-filter: blur(10px);
        }}
        .ticker-tag {{
            display: inline-flex; align-items: center; gap: 8px; padding: 3px 10px;
            border-radius: 6px; background: rgba(255,215,0,0.12); border: 1px solid rgba(255,215,0,0.45);
            color: #ffd700; font-family: 'Orbitron', sans-serif; font-size: 0.68rem; font-weight: 700;
            letter-spacing: 0.08em; flex-shrink: 0;
        }}
        .online-beacon {{
            width: 9px; height: 9px; border-radius: 50%; background: #22c55e; display: inline-block;
            animation: pulseBeacon 1.3s ease-in-out infinite;
        }}
        .ticker-viewport {{ flex: 1; overflow: hidden; }}
        .ticker-track {{
            display: inline-flex; white-space: nowrap; gap: 36px;
            font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; color: #00e5ff;
            animation: tickerScroll 34s linear infinite;
        }}
        .cyber-ticker:hover .ticker-track {{ animation-play-state: paused; }}

        .hud-header {{
            position: relative; overflow: hidden;
            padding: 18px 22px; border-radius: 14px;
            background: linear-gradient(145deg, rgba(12, 34, 74, 0.78), rgba(5, 14, 34, 0.84));
            border: 1px solid rgba(56, 189, 248, 0.3); border-top: 2px solid #ffd700;
            backdrop-filter: blur(10px); margin-bottom: 12px;
            display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
            animation: cardReveal 0.45s ease both;
        }}
        .hud-header::before {{
            content: ""; position: absolute; top: 0; left: 0; width: 35%; height: 100%;
            background: linear-gradient(90deg, transparent, rgba(255, 215, 0, 0.09), rgba(0, 229, 255, 0.11), transparent);
            animation: holoSweep 6.5s ease-in-out infinite; pointer-events: none;
        }}
        .hud-title {{
            font-family: 'Orbitron', sans-serif; font-size: 1.25rem; font-weight: 800;
            background: linear-gradient(90deg, #ffffff 0%, #38bdf8 50%, #ffd700 100%);
            -webkit-background-clip: text; background-clip: text; color: transparent;
            margin: 0;
        }}
        .hud-sub {{ color: #93b4d8; font-size: 0.9rem; margin-top: 4px; }}
        .online-pill {{
            display: inline-flex; align-items: center; gap: 8px; padding: 5px 12px;
            border-radius: 999px; font-family: 'Orbitron', sans-serif; font-size: 0.7rem;
            font-weight: 700; color: #4ade80; background: rgba(34,197,94,0.12);
            border: 1px solid rgba(34,197,94,0.48);
        }}
        .acad-banner {{
            padding: 14px 20px; border-radius: 14px;
            background: linear-gradient(125deg, rgba(10, 28, 66, 0.86), rgba(16, 40, 84, 0.82));
            border: 1px solid rgba(255, 215, 0, 0.38); border-left: 4px solid #ffd700;
            backdrop-filter: blur(10px); margin-bottom: 14px;
            display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
        }}
        .kpi-card {{
            padding: 14px 16px; border-radius: 12px;
            background: linear-gradient(145deg, rgba(12, 34, 74, 0.76), rgba(5, 14, 34, 0.84));
            border: 1px solid rgba(56, 189, 248, 0.28); border-top: 3px solid #ffd700;
            backdrop-filter: blur(10px);
            transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
            animation: cardReveal 0.65s ease both;
        }}
        .kpi-card:hover {{
            transform: translateY(-4px);
            border-color: rgba(255, 215, 0, 0.75);
            box-shadow: 0 0 22px rgba(255, 215, 0, 0.28), 0 0 14px rgba(0, 229, 255, 0.18);
        }}
        .kpi-lbl {{ font-family: 'Orbitron', sans-serif; font-size: 0.66rem; color: #93b4d8; letter-spacing: 0.06em; }}
        .kpi-val {{ font-family: 'Orbitron', sans-serif; font-size: 1.25rem; font-weight: 800; color: #ffffff; margin-top: 4px; }}
        .kpi-sub {{ font-size: 0.82rem; color: #ffd700; font-weight: 600; margin-top: 2px; }}
        /* ===== FIX KONTRAS: paksa tampilan gelap di light/system mode ===== */
        :root, .stApp, [data-testid="stAppViewContainer"] {{ color-scheme: dark; }}
        [data-testid="stAppViewContainer"] p,
        [data-testid="stAppViewContainer"] li,
        [data-testid="stAppViewContainer"] label,
        [data-testid="stAppViewContainer"] h1, h2, h3, h4,
        [data-testid="stMarkdownContainer"] {{ color: #eaf4ff; }}
        [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label {{ color: #cfe2f7 !important; }}
        /* Tab */
        .stTabs [data-baseweb="tab-list"] {{ border-bottom: 1px solid rgba(56,189,248,0.25); }}
        .stTabs [data-baseweb="tab"] p {{ color: #b8cfe8 !important; font-weight: 600; }}
        .stTabs [aria-selected="true"] p {{ color: #ffd700 !important; }}
        .stTabs [data-baseweb="tab-highlight"] {{ background-color: #ffd700 !important; }}
        /* Selectbox (kotak putih "Horizon Proyeksi") + dropdown-nya */
        [data-baseweb="select"] > div {{
            background: rgba(10, 28, 66, 0.92) !important;
            border: 1px solid rgba(56,189,248,0.35) !important;
            color: #eaf4ff !important;
        }}
        [data-baseweb="select"] * {{ color: #eaf4ff !important; }}
        [data-baseweb="select"] svg {{ fill: #eaf4ff !important; }}
        [data-baseweb="popover"] ul, [data-baseweb="popover"] li,
        [data-baseweb="menu"] {{ background: #0a1c42 !important; color: #eaf4ff !important; }}
        [data-baseweb="popover"] li:hover {{ background: rgba(56,189,248,0.2) !important; }}
        /* Expander & uploader */
        [data-testid="stExpander"] {{
            background: rgba(10, 28, 66, 0.6); border: 1px solid rgba(56,189,248,0.3); border-radius: 10px;
        }}
        [data-testid="stExpander"] summary, [data-testid="stExpander"] summary p {{ color: #eaf4ff !important; }}
        [data-testid="stFileUploaderDropzone"] {{ background: rgba(10, 28, 66, 0.8) !important; }}
        [data-testid="stFileUploaderDropzone"] * {{ color: #cfe2f7 !important; }}
        /* Slider */
        [data-testid="stSlider"] [data-testid="stTickBarMin"],
        [data-testid="stSlider"] [data-testid="stTickBarMax"],
        [data-testid="stSlider"] [data-testid="stThumbValue"] {{ color: #cfe2f7 !important; }}
        /* Tombol */
        .stButton > button, .stDownloadButton > button {{
            background: rgba(10, 28, 66, 0.92) !important; color: #eaf4ff !important;
            border: 1px solid rgba(255,215,0,0.5) !important;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            border-color: #ffd700 !important; color: #ffd700 !important;
        }}
        /* Tabel */
        [data-testid="stDataFrame"] {{ color-scheme: dark; }}

        /* ===== ANIMASI & INTERAKSI ===== */
        @keyframes tabFade {{ from {{ opacity: 0; transform: translateY(12px); }} to {{ opacity: 1; transform: translateY(0); }} }}
        @keyframes titleShift {{ 0% {{ background-position: 0% 50%; }} 100% {{ background-position: 100% 50%; }} }}
        @keyframes simGlow {{
            0%, 100% {{ box-shadow: 0 0 6px rgba(255,215,0,0.15); }}
            50% {{ box-shadow: 0 0 24px rgba(255,215,0,0.45), 0 0 12px rgba(0,229,255,0.25); }}
        }}
        @keyframes lineGlow {{ 0%, 100% {{ opacity: 0.55; }} 50% {{ opacity: 1; }} }}

        /* judul bergerak */
        .hud-title {{ background-size: 200% auto; animation: titleShift 5s ease-in-out infinite alternate; }}

        /* kartu KPI muncul bergantian */
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(1) .kpi-card,
        [data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(1) .kpi-card {{ animation-delay: 0.05s; }}
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) .kpi-card,
        [data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(2) .kpi-card {{ animation-delay: 0.18s; }}
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) .kpi-card,
        [data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(3) .kpi-card {{ animation-delay: 0.31s; }}
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(4) .kpi-card,
        [data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(4) .kpi-card {{ animation-delay: 0.44s; }}
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(5) .kpi-card,
        [data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(5) .kpi-card {{ animation-delay: 0.57s; }}
        .kpi-card .kpi-val {{ transition: text-shadow 0.25s ease, letter-spacing 0.25s ease; }}
        .kpi-card:hover .kpi-val {{ text-shadow: 0 0 14px rgba(0,229,255,0.65); letter-spacing: 0.02em; }}

        /* isi tab fade-in saat berpindah */
        [data-baseweb="tab-panel"] {{ animation: tabFade 0.5s ease both; }}
        .stTabs [data-baseweb="tab"] {{ transition: transform 0.2s ease, background 0.2s ease; border-radius: 8px 8px 0 0; }}
        .stTabs [data-baseweb="tab"]:hover {{ background: rgba(56,189,248,0.12) !important; transform: translateY(-2px); }}
        .stTabs [data-baseweb="tab-highlight"] {{ box-shadow: 0 0 10px #ffd700; animation: lineGlow 2s ease-in-out infinite; }}

        /* chart & tabel: glow saat di-hover */
        [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {{
            border-radius: 12px; border: 1px solid rgba(56,189,248,0.18);
            transition: box-shadow 0.3s ease, border-color 0.3s ease;
            animation: cardReveal 0.6s ease both;
        }}
        [data-testid="stPlotlyChart"]:hover, [data-testid="stDataFrame"]:hover {{
            border-color: rgba(255,215,0,0.55);
            box-shadow: 0 0 22px rgba(0,229,255,0.2), 0 0 10px rgba(255,215,0,0.18);
        }}

        /* tombol, selectbox, slider */
        .stButton > button, .stDownloadButton > button {{ transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease; }}
        .stButton > button:hover, .stDownloadButton > button:hover {{ transform: translateY(-2px); box-shadow: 0 0 16px rgba(255,215,0,0.35); }}
        .stButton > button:active, .stDownloadButton > button:active {{ transform: scale(0.96); }}
        [data-baseweb="select"] > div {{ transition: box-shadow 0.2s ease, border-color 0.2s ease; }}
        [data-baseweb="select"] > div:hover, [data-baseweb="select"] > div:focus-within {{
            border-color: #ffd700 !important; box-shadow: 0 0 14px rgba(255,215,0,0.35);
        }}
        [data-testid="stSlider"] [role="slider"] {{ transition: box-shadow 0.2s ease, transform 0.2s ease; }}
        [data-testid="stSlider"] [role="slider"]:hover {{ transform: scale(1.25); box-shadow: 0 0 14px #ffd700; }}
        [data-testid="stExpander"] {{ transition: box-shadow 0.25s ease, border-color 0.25s ease; }}
        [data-testid="stExpander"]:hover {{ border-color: rgba(255,215,0,0.5); box-shadow: 0 0 16px rgba(255,215,0,0.18); }}

        /* kartu simulasi "hidup" */
        .sim-live {{ animation: cardReveal 0.5s ease both, simGlow 2.4s ease-in-out infinite; }}

        @media (prefers-reduced-motion: reduce) {{
            * {{ animation: none !important; transition: none !important; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_initial_bundle() -> Dict:
    bundle_path = ARTIFACTS_DIR / "models_bundle.pt"
    scalers_path = ARTIFACTS_DIR / "scalers.pkl"
    data_path = ARTIFACTS_DIR / "dashboard_data.json"
    if not (bundle_path.exists() and scalers_path.exists() and data_path.exists()):
        run_training_pipeline(excel_path=DEFAULT_EXCEL, artifacts_dir=ARTIFACTS_DIR)
    with open(data_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_models_from_disk():
    bundle = torch.load(ARTIFACTS_DIR / "models_bundle.pt", map_location="cpu", weights_only=True)
    with open(ARTIFACTS_DIR / "scalers.pkl", "rb") as f:
        scalers = pickle.load(f)
    seas_model = RainfallLSTM(**bundle["seas_config"])
    seas_model.load_state_dict(bundle["seas_state"])
    seas_model.eval()
    mv_model = RainfallLSTM(**bundle["mv_config"])
    mv_model.load_state_dict(bundle["mv_state"])
    mv_model.eval()
    excel_p = Path(bundle.get("excel_path", str(DEFAULT_EXCEL)))
    if not excel_p.exists():
        excel_p = DEFAULT_EXCEL
    prepared = prepare_data(excel_p, sheet_name=bundle.get("sheet_name"))
    return seas_model, mv_model, scalers, int(bundle["lookback"]), float(bundle["residual_std"]), prepared


def plotly_layout(fig: go.Figure, title: str = "", y_title: str = "") -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        hoverlabel=dict(bgcolor="#0a1c42", bordercolor="#ffd700", font=dict(color="#eaf4ff", size=13)),
        transition=dict(duration=500, easing="cubic-in-out"),
        title=dict(text=title, font=dict(color="#eaf4ff", size=15), y=0.96, yanchor="top"),
        paper_bgcolor="rgba(7, 20, 46, 0.72)",
        plot_bgcolor="rgba(3, 9, 22, 0.60)",
        font=dict(color="#cfe2f7", family="Rajdhani, sans-serif"),
        yaxis=dict(title=y_title, gridcolor="rgba(56,189,248,0.14)", tickfont=dict(color="#cfe2f7"), title_font=dict(color="#cfe2f7")),
        xaxis=dict(gridcolor="rgba(56,189,248,0.10)", tickfont=dict(color="#cfe2f7")),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0, font=dict(color="#eaf4ff", size=13)),
        margin=dict(l=48, r=20, t=82, b=40),
        height=395,
    )
    return fig


def main() -> None:
    inject_futuristic_theme()

    if "dashboard_data" not in st.session_state:
        st.session_state["dashboard_data"] = load_initial_bundle()

    data = st.session_state["dashboard_data"]
    eda = data["eda"]
    src = data.get("source", {"dataset_name": "DTA_Toba_Rata_Rata_Bulanan.xlsx", "sheet_name": "Rata-Rata Bulanan"})
    comp = data["model_comparison"]
    best_model = next((m for m in comp if m["id"] == "seasonal_lstm"), comp[-1])
    next_f = (data.get("future_forecast") or [None])[0]
    ov_status = data.get("overfitting", {}).get("status", "Terkendali")

    ticker_msg = (
        f"⚡ SYSTEM ONLINE · PYTORCH LSTM ENGINE · DATASET: {src['dataset_name']} [SHEET: {src['sheet_name']}] · "
        f"TEST RMSE: {best_model['test']['rmse']:.3f} · R²: {best_model['test']['r2']:.3f} · "
        f"PROYEKSI: {next_f['month'] if next_f else '-'} ({next_f['pred_mm_day']:.2f} mm/hari) · "
        f"GENERALISASI: {ov_status.upper()} · MUHAMAD TAUFIK (NIM. 251012000115) · UNIVERSITAS PAMULANG · "
    )

    st.markdown(
        f"""
        <div class="cyber-ticker">
          <div class="ticker-tag"><span class="online-beacon"></span>LIVE TELEMETRY</div>
          <div class="ticker-viewport">
            <div class="ticker-track"><span>{ticker_msg}</span><span>{ticker_msg}</span></div>
          </div>
        </div>
        <div class="hud-header">
          <div>
            <h1 class="hud-title">DASHBOARD PREDIKSI CURAH HUJAN DTA TOBA (LSTM)</h1>
            <div class="hud-sub">Dataset: <b>{src['dataset_name']}</b> · Sheet: <b>{src['sheet_name']}</b> ({eda['date_start']} s.d. {eda['date_end']}, {eda['total_rows']} bulan)</div>
          </div>
          <div class="online-pill"><span class="online-beacon"></span>ONLINE</div>
        </div>
        <div class="acad-banner">
          <div>
            <div style="font-family:'Orbitron',sans-serif;font-weight:700;color:#ffffff;">Muhamad Taufik <span style="color:#ffd700;font-size:0.82rem;margin-left:8px;">NIM. 251012000115</span></div>
            <div style="color:#93b4d8;font-size:0.88rem;margin-top:3px;"><b style="color:#00e5ff;">Mata Kuliah:</b> Big Data Analysis And Data Visualisation &nbsp;•&nbsp; <b style="color:#00e5ff;">Dosen Pengampu:</b> Dr. Tukiyat M.Si</div>
          </div>
          <div style="text-align:right;">
            <div style="font-family:'Orbitron',sans-serif;font-size:0.8rem;font-weight:700;color:#ffd700;">PROGRAM STUDI TEKNIK INFORMATIKA S-2</div>
            <div style="font-size:0.82rem;color:#00e5ff;font-weight:700;">PROGRAM PASCASARJANA · UNIVERSITAS PAMULANG · TAHUN 2026</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Browse & Sheet Upload Section
    with st.expander("📂 Input Data Excel (.xlsx) — Browse & Pilih Sheet untuk Diproses PyTorch LSTM", expanded=False):
        up_file = st.file_uploader("Pilih file Excel (.xlsx)", type=["xlsx"])
        if up_file is not None:
            saved_path = UPLOADS_DIR / f"st_{up_file.name}"
            saved_path.write_bytes(up_file.getbuffer())
            sheets = list_excel_sheets(saved_path)
            chosen_sheet = st.selectbox("Pilih Sheet:", sheets)
            if st.button("Proses Sheet & Latih LSTM", type="primary"):
                with st.spinner("Memproses sheet Excel & melatih PyTorch LSTM..."):
                    new_data = run_training_pipeline(excel_path=saved_path, sheet_name=chosen_sheet, artifacts_dir=ARTIFACTS_DIR)
                    st.session_state["dashboard_data"] = new_data
                    st.success(f"Berhasil memperbarui dashboard dari {up_file.name} (Sheet: {chosen_sheet})!")
                    st.rerun()

    # KPI Row
    r_stats = eda["feature_stats"]["rainfall_mm"]
    top_corr = eda["correlations"][0]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(f"<div class='kpi-card'><div class='kpi-lbl'>Rata-Rata Curah Hujan</div><div class='kpi-val'>{r_stats['mean']:.2f} mm/hr</div><div class='kpi-sub'>Min {r_stats['min']:.2f} · Maks {r_stats['max']:.2f}</div></div>", unsafe_allow_html=True)
    k2.markdown(f"<div class='kpi-card'><div class='kpi-lbl'>Akurasi Uji (Test)</div><div class='kpi-val'>RMSE {best_model['test']['rmse']:.3f}</div><div class='kpi-sub'>MAE {best_model['test']['mae']:.3f} · R² {best_model['test']['r2']:.3f}</div></div>", unsafe_allow_html=True)
    if next_f:
        k3.markdown(f"<div class='kpi-card'><div class='kpi-lbl'>Proyeksi Bulan Berikutnya</div><div class='kpi-val'>{next_f['pred_mm_day']:.2f} mm/hr</div><div class='kpi-sub'>{next_f['month']} ({next_f['category']}) · CI {next_f['lower_95']:.1f}–{next_f['upper_95']:.1f}</div></div>", unsafe_allow_html=True)
    k4.markdown(f"<div class='kpi-card'><div class='kpi-lbl'>Korelasi Terkuat</div><div class='kpi-val'>r = +{top_corr['corr']:.3f}</div><div class='kpi-sub'>{top_corr['feature']}</div></div>", unsafe_allow_html=True)
    k5.markdown(f"<div class='kpi-card'><div class='kpi-lbl'>Integritas Deret Waktu</div><div class='kpi-val'>{eda['continuous_rows']} bln kontinu</div><div class='kpi-sub'>{eda['missing_months_count']} bln gap diisolasi aman</div></div>", unsafe_allow_html=True)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Ringkasan & Proyeksi",
        "EDA & Pola Musiman",
        "Evaluasi, Overfitting & Preprocessing",
        "Simulasi Cuaca & Pelatihan",
    ])

    with tab1:
        horizon = st.selectbox("Horizon Proyeksi (bulan ke depan)", [6, 12, 18, 24], index=1)
        if hasattr(st, "toast"):
            if st.session_state.get("_last_horizon") not in (None, horizon):
                st.toast(f"Proyeksi diperbarui: {horizon} bulan ke depan", icon="📈")
            st.session_state["_last_horizon"] = horizon
        seas_model, mv_model, scalers, lookback, res_std, prepared = load_models_from_disk()
        forecast_rows = forecast_future_seasonal_lstm(
            seas_model, prepared.continuous_df, scalers["scaler_seas_x"], scalers["scaler_y"], lookback, horizon, res_std
        )

        tl_df = pd.DataFrame(data["timeline"])
        fc_df = pd.DataFrame(forecast_rows)

        fig_main = go.Figure()
        fig_main.add_trace(go.Scatter(x=tl_df["month"], y=tl_df["rainfall_mm"], name="Aktual", line=dict(color="#00e5ff", width=2)))
        fig_main.add_trace(go.Scatter(x=tl_df["month"], y=tl_df["lstm_pred"], name="Prediksi LSTM", line=dict(color="#ffd700", width=1.8)))
        fig_main.add_trace(go.Scatter(x=fc_df["month"], y=fc_df["pred_mm_day"], name="Proyeksi", line=dict(color="#2dd4bf", width=2.5)))
        fig_main.add_trace(go.Scatter(
            x=pd.concat([fc_df["month"], fc_df["month"][::-1]]),
            y=pd.concat([fc_df["upper_95"], fc_df["lower_95"][::-1]]),
            fill="toself", fillcolor="rgba(45, 212, 191, 0.18)", line=dict(color="rgba(0,0,0,0)"),
            name="95% CI",
        ))
        fig_main.update_layout(hovermode="x unified")
        st.plotly_chart(plotly_layout(fig_main, "Deret Waktu Historis & Proyeksi LSTM", "mm/hari"), use_container_width=True, theme=None)

        c_left, c_right = st.columns([1.3, 1])
        with c_left:
            st.dataframe(fc_df, use_container_width=True, hide_index=True)
            st.download_button("Ekspor Proyeksi CSV", fc_df.to_csv(index=False).encode("utf-8"), "prediksi_curah_hujan_toba_lstm.csv", "text/csv")
        with c_right:
            td_df = pd.DataFrame(data["test_details"])
            fig_test = go.Figure()
            fig_test.add_trace(go.Scatter(x=td_df["month"], y=td_df["actual"], name="Aktual Test", line=dict(color="#00e5ff", width=2)))
            fig_test.add_trace(go.Scatter(x=td_df["month"], y=td_df["predicted"], name="Prediksi LSTM", line=dict(color="#ffd700", width=2)))
            fig_test.update_layout(hovermode="x unified")
            st.plotly_chart(plotly_layout(fig_test, "Fokus Test Set (Out-of-Sample)", "mm/hari"), use_container_width=True, theme=None)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            seas_df = pd.DataFrame(eda["seasonality"])
            fig_s = go.Figure(go.Bar(x=seas_df["label"], y=seas_df["mean"], marker_color="#00e5ff", name="Rata-rata"))
            st.plotly_chart(plotly_layout(fig_s, "Profil Musiman Bulanan (Jan–Des)", "mm/hari"), use_container_width=True, theme=None)
        with c2:
            corr_df = pd.DataFrame(eda["correlations"])
            colors = ["#2dd4bf" if v >= 0 else "#fb7185" for v in corr_df["corr"]]
            fig_c = go.Figure(go.Bar(x=corr_df["corr"], y=corr_df["label"], orientation="h", marker_color=colors))
            st.plotly_chart(plotly_layout(fig_c, "Korelasi Variabel Cuaca vs Curah Hujan", "Pearson r"), use_container_width=True, theme=None)

    with tab3:
        comp_rows = [
            {
                "Model": m["name"],
                "Pendekatan": m["type"],
                "Val RMSE": m["val"]["rmse"],
                "Val R²": m["val"]["r2"],
                "Test RMSE": m["test"]["rmse"],
                "Test MAE": m["test"]["mae"],
                "Test R²": m["test"]["r2"],
                "Test MAPE (%)": m["test"]["mape"],
            }
            for m in comp
        ]
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            hist = data["training_history"]["seasonal_lstm"]
            fig_l = go.Figure()
            fig_l.add_trace(go.Scatter(x=hist["epochs"], y=hist["train_loss"], name="Train Loss", line=dict(color="#00e5ff")))
            fig_l.add_trace(go.Scatter(x=hist["epochs"], y=hist["val_loss"], name="Val Loss", line=dict(color="#ffd700")))
            fig_l.update_layout(hovermode="x unified")
            st.plotly_chart(plotly_layout(fig_l, f"Kurva Pelatihan (Best Epoch: {hist['best_epoch']})", "MSE"), use_container_width=True, theme=None)
        with c2:
            ov = data.get("overfitting", {})
            rmse_fig = go.Figure()
            for m in comp:
                if m.get("train"):
                    rmse_fig.add_trace(go.Bar(name=m["name"], x=["Train", "Validation", "Test"], y=[m["train"]["rmse"], m["val"]["rmse"], m["test"]["rmse"]]))
            st.plotly_chart(plotly_layout(rmse_fig, f"Overfitting Check — Status: {ov.get('status', '-')}", "RMSE"), use_container_width=True, theme=None)

        prep = data.get("preprocessing", {})
        if prep:
            st.markdown(f"**Preprocessing:** {prep['scaler_method']} · Jendela (Train/Val/Test): `{prep['sequence_counts']['train']}/{prep['sequence_counts']['val']}/{prep['sequence_counts']['test']}` (Lookback `{prep['sequence_counts']['lookback']}`)")
            st.dataframe(pd.DataFrame(prep["scaling_summary"]), use_container_width=True, hide_index=True)

    with tab4:
        obs = data["latest_observation"]
        c1, c2 = st.columns([1.4, 1])
        with c1:
            rh = st.slider("Kelembapan Relatif (rh_pct)", 72.0, 94.0, float(obs["rh_pct"]), 0.2)
            tmax = st.slider("Suhu Maksimum (tmax_c)", 21.5, 26.5, float(obs["tmax_c"]), 0.1)
            tmin = st.slider("Suhu Minimum (tmin_c)", 15.5, 20.0, float(obs["tmin_c"]), 0.1)
            wind = st.slider("Kecepatan Angin (wind_ms)", 0.3, 1.6, float(obs["wind_ms"]), 0.05)
            pres = st.slider("Tekanan Udara (pressure_hpa)", 882.0, 886.5, float(obs["pressure_hpa"]), 0.1)
            rain = st.slider("Curah Hujan Bulan Terakhir (mm/hr)", 1.5, 15.0, float(obs["rainfall_mm"]), 0.1)
        with c2:
            sim_res = simulate_multivar_what_if(
                mv_model, prepared.continuous_df, scalers["scaler_mv_x"], scalers["scaler_y"], lookback,
                {"rh_pct": rh, "tmax_c": tmax, "tmin_c": tmin, "wind_ms": wind, "pressure_hpa": pres, "rainfall_mm": rain},
            )
            st.markdown(
                f"""
                <div class="kpi-card sim-live">
                  <div class="kpi-lbl">Simulasi Live Multivariate LSTM ({sim_res['target_month']})</div>
                  <div class="kpi-val" style="color:#ffd700;font-size:1.8rem;">{sim_res['simulated_pred_mm']:.2f} mm/hari</div>
                  <div class="kpi-sub">Kategori: {sim_res['category']} · Baseline: {sim_res['baseline_pred_mm']:.2f} · Delta: <b style="color:{'#4ade80' if sim_res['delta_mm'] >= 0 else '#fb7185'};">{'▲' if sim_res['delta_mm'] >= 0 else '▼'} {sim_res['delta_mm']:+.2f}</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()

