"""Lightweight UI styling, Vietnamese feature localization, and Plotly helpers for app.py."""

import html
from typing import Literal

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Unified Light Executive Palette (Stripe / Linear Light / IQAir inspired)
COLOR_REF = "#0F172A"                  # Dark navy/slate: Ground-truth Reference
COLOR_CQR = "#0F766E"                  # Deep Teal: AI Calibrated (q50) / Healthy
COLOR_BAND = "rgba(15, 118, 110, 0.14)"  # Soft Teal fill: CQR [q10, q90]
COLOR_RAW = "#E11D48"                  # Sharp Rose-Red: Raw sensor / Hard fault
COLOR_HUMID = "rgba(59, 130, 246, 0.08)"  # Soft Blue tint: RH >= 85% condensation risk
COLOR_AMBER = "#D97706"                # Amber: Suspect Drift / Warning
COLOR_PURPLE = "#7C3AED"               # Violet: Flatline
COLOR_SLATE_MUTED = "#94A3B8"          # Muted Gray: Inactive historical stations
COLOR_GRID = "#E2E8F0"                 # Subtle horizontal gridlines
MAP_STYLE = "carto-positron"           # Clean, light, minimal basemap

FEATURE_LABELS_VI: dict[str, str] = {
    "pm25_raw": "PM2.5 đo thô tại cảm biến",
    "pm25_roll_mean_6h": "PM2.5 trung bình 6 giờ trước",
    "pm25_roll_std_6h": "Độ biến động PM2.5 6 giờ trước",
    "pm25_roll_mean_24h": "PM2.5 trung bình 24 giờ trước",
    "pm25_lag_1h": "PM2.5 giờ liền trước",
    "pm25_lag_3h": "PM2.5 cách đây 3 giờ",
    "pm25_lag_6h": "PM2.5 cách đây 6 giờ",
    "pm25_lag_24h": "PM2.5 cùng giờ hôm qua (24h)",
    "pm25_x_rh": "Tương tác PM2.5 × Độ ẩm (%)",
    "pm25_x_hygro": "Tương tác PM2.5 × Hệ số hút ẩm",
    "pm25_minus_cams": "Chênh lệch đo thô vs Nền vệ tinh CAMS",
    "temperature_2m": "Nhiệt độ không khí (°C)",
    "relative_humidity_2m": "Độ ẩm không khí (%)",
    "dew_point_2m": "Nhiệt độ điểm sương (°C)",
    "dew_point_depression": "Độ chênh nhiệt độ - điểm sương (nguy cơ nồm)",
    "is_high_humidity": "Cờ ngày nồm ẩm (RH ≥ 85%)",
    "hygroscopic_factor": "Hệ số phồng hạt hút ẩm",
    "surface_pressure": "Áp suất khí quyển (hPa)",
    "precipitation": "Lượng mưa theo giờ (mm)",
    "wind_u": "Thành phần gió Đông–Tây",
    "wind_v": "Thành phần gió Bắc–Nam",
    "rh_delta_1h": "Biến thiên độ ẩm 1 giờ",
    "rh_delta_3h": "Biến thiên độ ẩm 3 giờ",
    "temp_delta_3h": "Biến thiên nhiệt độ 3 giờ",
    "hour_sin": "Chu kỳ giờ trong ngày (Sin)",
    "hour_cos": "Chu kỳ giờ trong ngày (Cos)",
    "doy_sin": "Chu kỳ mùa trong năm (Sin)",
    "doy_cos": "Chu kỳ mùa trong năm (Cos)",
    "is_weekend": "Cờ cuối tuần",
    "cams_pm2_5": "Nền bụi mịn vệ tinh CAMS",
    "cams_pm10": "Nền bụi thô vệ tinh CAMS (PM10)",
    "cams_dust": "Bụi khoáng khu vực CAMS",
    "cams_aerosol_optical_depth": "Độ dày quang học khí dung (AOD)",
    "cams_pm_ratio": "Tỷ lệ bụi mịn PM2.5 / PM10 (CAMS)",
    "dist_to_center_km": "Khoảng cách tới trung tâm Hà Nội (km)",
    "ref_idw_pm25": "Nội suy cụm trạm chuẩn lân cận (IDW)",
    "ref_nearest_pm25": "Nồng độ trạm chuẩn gần nhất",
    "ref_nearest_dist_km": "Khoảng cách tới trạm chuẩn gần nhất (km)",
    "active_ref_neighbors_count": "Số trạm chuẩn hoạt động lân cận",
    "ref_neighbors_std": "Độ phân tán giữa các trạm chuẩn",
    "cams_minus_idw": "Chênh lệch CAMS vs Mạng lưới mặt đất",
    "ref_nearest_minus_idw": "Độ dốc không gian cục bộ",
}


STATION_SHORT_NAMES_VI: dict[str, str] = {
    "Số 1 đường Giải Phóng - phường Bạch Mai - ĐHBK": "ĐHBK - Giải Phóng",
    "Công viên Nhân Chính - Khuất Duy Tiến": "CV Nhân Chính",
    "Số 46, phố Lưu Quang Vũ": "46 Lưu Quang Vũ",
    "Minh Khai - Bắc Từ Liêm": "Minh Khai (BTL)",
    "556 Nguyễn Văn Cừ": "556 Nguyễn Văn Cừ",
    "Dragon": "Dragon",
}


def shorten_station_name(name: str) -> str:
    """Shorten verbose station names for compact dashboard tables while keeping tooltips full."""
    cleaned = str(name).strip()
    if cleaned in STATION_SHORT_NAMES_VI:
        return STATION_SHORT_NAMES_VI[cleaned]
    if len(cleaned) <= 22:
        return cleaned
    return cleaned[:20].rstrip() + "…"


def translate_feature_name(feature_name: str) -> str:
    """Translate technical snake_case feature name to clear natural Vietnamese."""
    return FEATURE_LABELS_VI.get(feature_name, feature_name)


def inject_executive_css() -> None:
    """Inject clean Light Executive SaaS CSS hiding boilerplate toolbar chrome."""
    st.markdown(
        """
        <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        .stDeployButton, [data-testid="stToolbar"] {
            display: none !important;
        }
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }
        .exec-topbar-brand {
            font-size: 1.65rem;
            font-weight: 800;
            color: #0F172A;
            letter-spacing: -0.02em;
            line-height: 1.15;
            margin: 0;
        }
        .exec-topbar-sub {
            font-size: 0.88rem;
            color: #64748B;
            margin-top: 4px;
            margin-bottom: 0;
        }
        .exec-topbar-badges {
            display: flex;
            flex-wrap: wrap;
            justify-content: flex-end;
            align-items: center;
            gap: 8px;
            padding-top: 4px;
        }
        .exec-pill-neutral {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            background-color: #FFFFFF;
            color: #0F172A;
            border: 1px solid #E2E8F0;
            font-weight: 600;
            font-size: 0.80rem;
        }
        [data-testid="stButtonGroup"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 4px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stButtonGroup"] button {
            border-radius: 8px !important;
            border: none !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            color: #475569 !important;
            background-color: transparent !important;
            transition: all 0.15s ease;
        }
        [data-testid="stButtonGroup"] button:hover {
            background-color: #F1F5F9 !important;
            color: #0F172A !important;
        }
        [data-testid="stButtonGroup"] button[aria-pressed="true"],
        [data-testid="stButtonGroup"] button[aria-checked="true"],
        [data-testid="stButtonGroup"] button[kind*="Active"] {
            background-color: #0F766E !important;
            color: #FFFFFF !important;
            box-shadow: 0 1px 2px rgba(15, 118, 110, 0.25);
        }
        .exec-kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            margin-bottom: 0.75rem;
        }
        .exec-kpi-label {
            font-size: 0.82rem;
            font-weight: 600;
            color: #64748B;
            letter-spacing: 0.01em;
            margin-bottom: 6px;
        }
        .exec-kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
            margin-bottom: 6px;
        }
        .exec-kpi-delta {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 2px 8px;
            border-radius: 999px;
        }
        .exec-delta-positive {
            background-color: #ECFDF5;
            color: #0F766E;
        }
        .exec-delta-negative {
            background-color: #FFF1F2;
            color: #E11D48;
        }
        .exec-delta-warning {
            background-color: #FFFBEB;
            color: #B45309;
        }
        .exec-delta-neutral {
            background-color: #F1F5F9;
            color: #475569;
        }
        .exec-callout {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0F766E;
            border-radius: 10px;
            padding: 14px 16px;
            color: #0F172A;
            font-size: 0.9rem;
            line-height: 1.5;
        }
        .exec-banner-real {
            background-color: #F0FDFA;
            border: 1px solid #99F6E4;
            color: #0F766E;
            border-radius: 10px;
            padding: 10px 14px;
            font-size: 0.88rem;
            font-weight: 500;
            margin-bottom: 1rem;
        }
        .exec-pill-ok {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            background-color: #ECFDF5;
            color: #0F766E;
            border: 1px solid #99F6E4;
            font-weight: 700;
            font-size: 0.82rem;
        }
        .exec-pill-warn {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            background-color: #FFF1F2;
            color: #E11D48;
            border: 1px solid #FECDD3;
            font-weight: 700;
            font-size: 0.82rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    delta_text: str = "",
    delta_type: Literal["positive", "negative", "warning", "neutral"] = "neutral",
) -> None:
    """Render a high-contrast light executive KPI card using custom HTML/CSS."""
    safe_label = html.escape(str(label)).replace("$", "&#36;")
    safe_value = html.escape(str(value)).replace("$", "&#36;")
    delta_html = ""
    if delta_text:
        safe_delta = html.escape(str(delta_text)).replace("$", "&#36;")
        delta_html = f'<div class="exec-kpi-delta exec-delta-{delta_type}">{safe_delta}</div>'
    st.markdown(
        f"""
        <div class="exec-kpi-card">
            <div class="exec-kpi-label">{safe_label}</div>
            <div class="exec-kpi-value">{safe_value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_figure(
    fig: go.Figure,
    height: int = 390,
    xaxis_title: str = "",
    yaxis_title: str = "",
    title: str | None = None,
    show_legend: bool = True,
) -> go.Figure:
    """Apply crisp white executive styling to any Plotly figure."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="sans-serif", color="#0F172A", size=12),
        title=dict(text=title, font=dict(size=14, color="#0F172A"), x=0.0) if title else None,
        height=height,
        margin=dict(l=16, r=20, t=48 if (title or show_legend) else 18, b=20),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255,255,255,0)",
        ),
        xaxis=dict(
            title=xaxis_title,
            showgrid=False,
            linecolor=COLOR_GRID,
            zeroline=False,
        ),
        yaxis=dict(
            title=yaxis_title,
            showgrid=True,
            gridcolor=COLOR_GRID,
            gridwidth=1,
            zeroline=False,
            showline=False,
        ),
    )
    return fig


def contiguous_high_rh_spans(
    df: pd.DataFrame,
    rh_threshold: float,
    step_hours: int = 1,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Merge consecutive high-humidity rows into contiguous rectangles for fast clean shading."""
    if df.empty or "relative_humidity_2m" not in df.columns:
        return []
    sub = df.sort_values("timestamp_utc").reset_index(drop=True)
    is_humid = (sub["relative_humidity_2m"] >= rh_threshold).to_numpy()
    ts = sub["timestamp_utc"].to_numpy()
    spans: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    start_idx: int | None = None
    for i, flag in enumerate(is_humid):
        if flag and start_idx is None:
            start_idx = i
        elif not flag and start_idx is not None:
            spans.append(
                (pd.Timestamp(ts[start_idx]), pd.Timestamp(ts[i - 1]) + pd.Timedelta(hours=step_hours))
            )
            start_idx = None
    if start_idx is not None:
        spans.append(
            (pd.Timestamp(ts[start_idx]), pd.Timestamp(ts[-1]) + pd.Timedelta(hours=step_hours))
        )
    return spans


def resample_for_display(
    df: pd.DataFrame,
    resolution_mode: str,
    numeric_cols: list[str],
) -> tuple[pd.DataFrame, str, int]:
    """Resample time-series smoothly when >21 days to avoid spaghetti plots."""
    if df.empty:
        return df, "1 giờ", 1
    ordered = df.sort_values("timestamp_utc").copy()
    if resolution_mode == "Chi tiết từng giờ":
        return ordered, "1 giờ", 1

    span_days = (ordered["timestamp_utc"].max() - ordered["timestamp_utc"].min()).total_seconds() / 86400.0
    if span_days <= 21.0:
        return ordered, "1 giờ", 1

    if span_days <= 120.0:
        freq, label, step_h = "6h", "Trung bình 6 giờ", 6
    else:
        freq, label, step_h = "1D", "Trung bình ngày (24h)", 24

    avail_cols = [c for c in numeric_cols if c in ordered.columns]
    resampled = (
        ordered.set_index("timestamp_utc")[avail_cols]
        .resample(freq)
        .mean()
        .dropna(how="all")
        .reset_index()
    )
    return resampled, label, step_h
