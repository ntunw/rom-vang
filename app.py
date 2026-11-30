"""Air Sensor Control System — Light Executive SaaS Dashboard."""

import json
import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import load_config
from src.calibration import check_retrain_required
from src.decision_engine import compute_network_roi, rank_optimal_station_locations
from src.schemas import SensorStatus
from src.stress_engine import (
    evaluate_track_a_window,
    explain_single_hour_shap,
    inject_controlled_fault,
    run_scale_latency_benchmark,
    simulate_degraded_api_mode,
    simulate_station_blackout,
)
from src.ui_helpers import (
    COLOR_AMBER,
    COLOR_BAND,
    COLOR_CQR,
    COLOR_HUMID,
    COLOR_PURPLE,
    COLOR_RAW,
    COLOR_REF,
    COLOR_SLATE_MUTED,
    MAP_STYLE,
    contiguous_high_rh_spans,
    inject_executive_css,
    render_kpi_card,
    resample_for_display,
    shorten_station_name,
    style_plotly_figure,
    translate_feature_name,
)

NAV_SCREENS = [
    "Tổng quan",
    "Hiệu chuẩn AI",
    "Chẩn đoán Lỗi",
    "Quy hoạch & ROI",
    "Stress Lab",
]

STATION_TYPE_VI = {
    "REFERENCE": "Chuẩn (Ref)",
    "LOW_COST": "Giá rẻ (Low-Cost)",
}

STATION_TYPE_COMPACT_VI = {
    "REFERENCE": "Chuẩn",
    "LOW_COST": "Giá rẻ",
}


st.set_page_config(
    page_title="Air Sensor Control System — Hệ thống Quan trắc & Hiệu chuẩn PM2.5 Hà Nội",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_executive_css()


@st.cache_resource(show_spinner=False)
def load_cached_models(config_path: str = "config.yaml") -> dict[str, Any]:
    """Load pre-trained Track A and Track B CQR models into memory once."""
    cfg = load_config(config_path)
    paths_cfg = cfg["paths"]
    return {
        "track_a": joblib.load(paths_cfg["track_a_model_joblib"]),
        "track_b": joblib.load(paths_cfg["track_b_model_joblib"]),
    }


@st.cache_data(show_spinner=False)
def load_cached_artifacts(config_path: str = "config.yaml") -> dict[str, Any]:
    """Load pre-computed Gold/Silver Parquet, CSV, and JSON artifacts offline."""
    cfg = load_config(config_path)
    paths_cfg = cfg["paths"]

    gold_df = pd.read_parquet(paths_cfg["features_gold_parquet"])
    gold_df["timestamp_utc"] = pd.to_datetime(gold_df["timestamp_utc"], utc=True)

    preds_a = pd.read_parquet(paths_cfg["track_a_predictions_parquet"])
    preds_a["timestamp_utc"] = pd.to_datetime(preds_a["timestamp_utc"], utc=True)

    preds_b = pd.read_parquet(paths_cfg["track_b_predictions_parquet"])
    preds_b["timestamp_utc"] = pd.to_datetime(preds_b["timestamp_utc"], utc=True)

    fault_summary = pd.read_csv(paths_cfg["fault_audit_summary_csv"])
    fault_summary["station_name"] = fault_summary["station_name"].astype(str).str.strip()

    stations_audit = pd.read_parquet(paths_cfg["stations_audit_parquet"])
    stations_audit["name"] = stations_audit["name"].astype(str).str.strip()

    benchmark_report = json.loads(
        Path(paths_cfg["calibration_benchmark_report_json"]).read_text(encoding="utf-8")
    )
    placement_plan = json.loads(
        Path(paths_cfg["station_placement_plan_json"]).read_text(encoding="utf-8")
    )
    duty_sim = json.loads(
        Path(paths_cfg["duty_cycle_simulation_json"]).read_text(encoding="utf-8")
    )

    return {
        "config": cfg,
        "gold_df": gold_df,
        "preds_a": preds_a,
        "preds_b": preds_b,
        "fault_summary": fault_summary,
        "stations_audit": stations_audit,
        "benchmark_report": benchmark_report,
        "placement_plan": placement_plan,
        "duty_sim": duty_sim,
    }


@st.cache_data(show_spinner=False)
def cached_rank_placement(
    mode_key: str, w_u: float, w_p: float, config_path: str = "config.yaml"
) -> pd.DataFrame:
    """Cache greedy station placement rankings; return precomputed JSON immediately at default weights."""
    artifacts = load_cached_artifacts(config_path)
    cfg = artifacts["config"]
    default_wu = float(cfg["decision_engine"]["placement"]["uncertainty_weight"])
    default_wp = float(cfg["decision_engine"]["placement"]["population_weight"])

    if abs(w_u - default_wu) < 1e-6 and abs(w_p - default_wp) < 1e-6:
        plan_key = "expansion_plan_top5" if mode_key == "expansion" else "revival_plan_top5"
        return pd.DataFrame(artifacts["placement_plan"][plan_key])

    models = load_cached_models(config_path)
    ranked_df = rank_optimal_station_locations(
        stations_df=artifacts["stations_audit"],
        candidate_grid_df=None,
        config_path=cfg,
        gold_df=artifacts["gold_df"],
        track_b_model=models["track_b"],
        uncertainty_weight=w_u,
        population_weight=w_p,
        mode=mode_key,
    )
    assert isinstance(ranked_df, pd.DataFrame)
    return ranked_df


def _render_top_bar(artifacts: dict[str, Any]) -> str:
    """Render compact SaaS Top Bar with status pills and horizontal 5-screen pill navigation."""
    cfg = artifacts["config"]
    gold_df = artifacts["gold_df"]
    preds_a = artifacts["preds_a"]
    mon_cfg = cfg["calibration"]["retrain_monitor"]

    holdout_preds = preds_a.loc[preds_a["split_type"] == "holdout"].sort_values("timestamp_utc")
    monitor_res = check_retrain_required(
        y_true=holdout_preds["y_true"],
        q10=holdout_preds["q10"],
        q90=holdout_preds["q90"],
        timestamps=holdout_preds["timestamp_utc"],
        window_days=int(mon_cfg["window_days"]),
        min_coverage=float(mon_cfg["min_coverage"]),
        max_coverage=float(mon_cfg["max_coverage"]),
    )

    latest_cov = monitor_res["latest_window_coverage"] * 100.0
    hours_label = f"{len(gold_df):,}".replace(",", ".") + " giờ dữ liệu thật"
    if monitor_res["retrain_required"]:
        status_badge = f'<span class="exec-pill-warn">CẦN HUẤN LUYỆN LẠI · {latest_cov:.1f}%</span>'
    else:
        status_badge = f'<span class="exec-pill-ok">ỔN ĐỊNH · Độ phủ {latest_cov:.1f}%</span>'

    col_brand, col_badges = st.columns([2.2, 1.0])
    with col_brand:
        st.markdown(
            '<div class="exec-topbar-brand">Air Sensor Control System</div>'
            '<div class="exec-topbar-sub">Giám sát Thực địa · Hiệu chuẩn Conformal Mùa Nồm · Quy hoạch Mạng lưới PM2.5 Hà Nội</div>',
            unsafe_allow_html=True,
        )
    with col_badges:
        st.markdown(
            f'<div class="exec-topbar-badges">'
            f'<span class="exec-pill-neutral">{hours_label}</span>'
            f'{status_badge}'
            f"</div>",
            unsafe_allow_html=True,
        )

    selected_screen = st.segmented_control(
        "Điều hướng hệ thống:",
        options=NAV_SCREENS,
        default=NAV_SCREENS[0],
        required=True,
        key="nav_screen",
        label_visibility="collapsed",
        width="stretch",
    )
    return str(selected_screen or NAV_SCREENS[0])


def _render_screen_overview(artifacts: dict[str, Any]) -> None:
    """Screen 1: High-level Executive Overview (KPI cards, light map, cohort table)."""
    cfg = artifacts["config"]
    fault_summary = artifacts["fault_summary"]
    stations_audit = artifacts["stations_audit"]
    report = artifacts["benchmark_report"]
    duty_sim = artifacts["duty_sim"]

    st.subheader("Tổng quan Mạng lưới Quan trắc Hà Nội")
    st.caption("Hiệu quả hiệu chuẩn AI mùa nồm ẩm, sức khỏe trạm thực địa và tối ưu đầu tư hạ tầng.")

    active_ref_ids = set(int(s) for s in cfg["decision_engine"]["placement"]["active_reference_sensor_ids"])
    cohort_active_df = fault_summary.loc[fault_summary["cohort"] == "cohort_active_2025_2026"].copy()
    total_ref_stations = int((stations_audit["station_type"] == "REFERENCE").sum())

    wf_rh = report["track_a"]["walk_forward_high_rh"]
    raw_rh_mae = float(wf_rh["raw_sensor"]["mae"])
    cqr_rh_mae = float(wf_rh["conformal_lgbm"]["mae"])
    rh_mae_drop_pct = (raw_rh_mae - cqr_rh_mae) / raw_rh_mae * 100.0

    loso_cqr = report["track_b"]["loso_full"]["conformal_lgbm"]
    roi_base = duty_sim["roi_25_nodes_5_anchors"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Trạm chuẩn hoạt động xuyên suốt",
            f"{len(active_ref_ids)} / {total_ref_stations} trạm",
            f"Cụm 2025–2026: {len(cohort_active_df)} trạm theo dõi",
            "warning",
        )
    with k2:
        render_kpi_card(
            "Giảm sai số Mùa Nồm (RH ≥ 85%)",
            f"-{rh_mae_drop_pct:.1f}%",
            f"MAE: {raw_rh_mae:.1f} → {cqr_rh_mae:.1f} µg/m³",
            "positive",
        )
    with k3:
        render_kpi_card(
            "Độ phủ Dải tin cậy Không gian",
            f"{float(loso_cqr['coverage_pct']):.1f}%",
            f"Mục tiêu 80% · MAE: {float(loso_cqr['mae']):.1f} µg/m³",
            "positive",
        )
    with k4:
        render_kpi_card(
            "Tiết kiệm Ngân sách 3 Năm",
            f"{float(roi_base['savings_pct']):.1f}%",
            f"Tiết kiệm ${float(roi_base['savings_usd']):,.0f} (Mạng 25 trạm)",
            "positive",
        )

    col_map, col_right = st.columns([1.25, 1.0])

    # Build lightweight spatial map on Carto Positron
    active_cohort_ids = set(cohort_active_df["sensor_id"].astype(int))
    score_lookup = (
        fault_summary.sort_values(["cohort", "sensor_id"])
        .drop_duplicates(subset=["sensor_id"], keep="first")
        .loc[:, ["sensor_id", "health_score"]]
    )
    map_df = stations_audit.drop_duplicates(subset=["sensor_id"], keep="first").merge(
        score_lookup, on="sensor_id", how="left"
    )
    map_df["is_active_cohort"] = map_df["sensor_id"].astype(int).isin(active_cohort_ids)
    map_df["type_vi"] = map_df["station_type"].map(lambda t: STATION_TYPE_VI.get(str(t), str(t)))

    fig_map = go.Figure()
    hist_sub = map_df.loc[~map_df["is_active_cohort"]]
    if not hist_sub.empty:
        fig_map.add_trace(
            go.Scattermap(
                lat=hist_sub["lat"],
                lon=hist_sub["lon"],
                mode="markers",
                marker=dict(size=9, color=COLOR_SLATE_MUTED, opacity=0.7),
                name="Trạm lịch sử / Tạm ngừng",
                text=[
                    f"<b>{r['name']}</b><br>Loại: {r['type_vi']}<br>Sức khỏe: {float(r['health_score']) if pd.notna(r['health_score']) else 0.0:.1f}/100"
                    for _, r in hist_sub.iterrows()
                ],
                hoverinfo="text",
            )
        )

    act_sub = map_df.loc[map_df["is_active_cohort"]]
    if not act_sub.empty:
        fig_map.add_trace(
            go.Scattermap(
                lat=act_sub["lat"],
                lon=act_sub["lon"],
                mode="markers",
                marker=dict(
                    size=15,
                    color=act_sub["health_score"].fillna(0.0),
                    colorscale=[[0.0, COLOR_RAW], [0.55, COLOR_AMBER], [1.0, COLOR_CQR]],
                    cmin=0,
                    cmax=100,
                    colorbar=dict(title="Sức khỏe", thickness=12, len=0.7),
                ),
                name="Cụm hoạt động 2025–2026",
                text=[
                    f"<b>{r['name']}</b><br>Loại: {r['type_vi']}<br>Sức khỏe: {float(r['health_score']) if pd.notna(r['health_score']) else 0.0:.1f}/100"
                    for _, r in act_sub.iterrows()
                ],
                hoverinfo="text",
            )
        )

    fig_map.update_layout(
        map=dict(
            style=MAP_STYLE,
            center=dict(
                lat=float(cfg["region"]["center_lat"]),
                lon=float(cfg["region"]["center_lon"]),
            ),
            zoom=10.3,
        ),
        height=440,
        margin=dict(l=0, r=0, t=34, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0.0, bgcolor="rgba(255,255,255,0)"),
    )

    with col_map:
        st.markdown("##### Bản đồ Cụm Quan trắc Hà Nội")
        st.plotly_chart(fig_map, width="stretch")

    with col_right:
        st.markdown("##### Sức khỏe Cụm Trạm 2025–2026")
        exec_table = cohort_active_df.sort_values("health_score", ascending=False).loc[
            :, ["station_name", "station_type", "completeness_pct", "health_score"]
        ].copy()
        exec_table["station_name"] = exec_table["station_name"].map(shorten_station_name)
        exec_table["station_type"] = exec_table["station_type"].map(
            lambda t: STATION_TYPE_COMPACT_VI.get(str(t), str(t))
        )
        exec_table.columns = ["Tên trạm", "Loại", "Đầy đủ", "Điểm sức khỏe"]
        st.dataframe(
            exec_table,
            width="stretch",
            hide_index=True,
            column_config={
                "Tên trạm": st.column_config.TextColumn("Tên trạm", width="medium"),
                "Loại": st.column_config.TextColumn("Loại", width="small"),
                "Đầy đủ": st.column_config.NumberColumn("Đầy đủ", format="%.1f%%", width="small"),
                "Điểm sức khỏe": st.column_config.ProgressColumn(
                    "Điểm sức khỏe", min_value=0, max_value=100, format="%.0f", width="small"
                ),
            },
        )

        st.markdown(
            """
            <div class="exec-callout">
                <strong>Kết luận Thực địa Chính:</strong>
                <ul style="margin: 6px 0 0 18px; padding: 0;">
                    <li>Mùa nồm ẩm (RH ≥ 85%) thổi phồng cảm biến giá rẻ lên <b>+17,2 µg/m³</b>; mô hình AI Conformal cắt giảm <b>51,0%</b> sai số tuyệt đối.</li>
                    <li>Mạng chuẩn hiện chỉ còn <b>4 trạm</b> chạy xuyên suốt cuối 2026, tạo vùng mù bất định tại Đông Anh, Long Biên, Hoàng Mai, Hà Đông.</li>
                    <li>Phối hợp 5 trạm chuẩn neo + 20 cảm biến AI tiết kiệm <b>79,3%</b> chi phí đầu tư & vận hành trong 3 năm.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_screen_calibration(artifacts: dict[str, Any], models: dict[str, Any]) -> None:
    """Screen 2: Humid calibration performance and localized single-hour TreeSHAP inspector."""
    cfg = artifacts["config"]
    preds_a = artifacts["preds_a"]
    gold_df = artifacts["gold_df"]
    track_a_model = models["track_a"]
    high_rh_threshold = float(cfg["quality_control"]["high_humidity_threshold"])

    st.subheader("Hiệu chuẩn AI & Khử nhiễu Mùa Nồm")
    st.caption(
        f"Đánh giá mô hình Conformal Quantile Regression trên cảm biến giá rẻ Dragon (ID: {int(cfg['calibration']['target_sensor_id'])}) tại Hà Nội."
    )

    wf_df = preds_a.loc[preds_a["split_type"] == "walk_forward"]
    ho_df = preds_a.loc[preds_a["split_type"] == "holdout"]
    min_date = preds_a["timestamp_utc"].min().date()
    max_date = preds_a["timestamp_utc"].max().date()

    c_preset, c_res = st.columns([2.1, 1.4])
    preset = c_preset.selectbox(
        "Khung thời gian kiểm định:",
        options=[
            "Đỉnh Nồm 14 ngày (02/2026)",
            "Cả Mùa Nồm (02–03/2026)",
            "Kiểm định Độc lập (09–11/2026)",
            "Toàn bộ Walk-Forward 2026",
            "Tùy chọn khoảng ngày",
        ],
        index=0,
    )
    resolution_mode = c_res.radio(
        "Độ phân giải hiển thị:",
        options=["Tự động làm mượt (6h/ngày)", "Chi tiết từng giờ"],
        index=0,
        horizontal=True,
    )

    if preset == "Đỉnh Nồm 14 ngày (02/2026)":
        start_d, end_d = pd.Timestamp("2026-02-01").date(), pd.Timestamp("2026-02-15").date()
        source_preds = wf_df
    elif preset == "Cả Mùa Nồm (02–03/2026)":
        start_d, end_d = pd.Timestamp("2026-02-01").date(), pd.Timestamp("2026-03-31").date()
        source_preds = wf_df
    elif preset == "Kiểm định Độc lập (09–11/2026)":
        start_d, end_d = ho_df["timestamp_utc"].min().date(), ho_df["timestamp_utc"].max().date()
        source_preds = ho_df
    elif preset == "Toàn bộ Walk-Forward 2026":
        start_d, end_d = wf_df["timestamp_utc"].min().date(), wf_df["timestamp_utc"].max().date()
        source_preds = wf_df
    else:
        picked = st.date_input(
            "Chọn khoảng ngày kiểm định (UTC):",
            value=(pd.Timestamp("2026-02-01").date(), pd.Timestamp("2026-02-15").date()),
            min_value=min_date,
            max_value=max_date,
        )
        if isinstance(picked, tuple) and len(picked) == 2:
            start_d, end_d = picked[0], picked[1]
        else:
            start_d, end_d = min_date, max_date
        source_preds = preds_a

    win_res = evaluate_track_a_window(
        source_preds,
        start_utc=f"{start_d}T00:00:00Z",
        end_utc=f"{end_d}T23:59:59Z",
        high_rh_threshold=high_rh_threshold,
    )
    full_m = win_res["full"]
    rh_m = win_res["high_rh"]

    raw_mae = full_m["raw_sensor"]["mae"]
    cqr_mae = full_m["conformal_lgbm"]["mae"]
    mae_drop_pct = ((raw_mae - cqr_mae) / raw_mae * 100.0) if (raw_mae and cqr_mae is not None) else 0.0
    cqr_cov = full_m["conformal_lgbm"]["coverage_pct"]
    cqr_width = full_m["conformal_lgbm"]["mean_width"]
    raw_rh_bias = rh_m["raw_sensor"]["bias"]
    cqr_rh_bias = rh_m["conformal_lgbm"]["bias"]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card(
            "Sai số Cảm biến Thô (MAE)",
            f"{raw_mae:.2f} µg/m³" if raw_mae is not None else "N/A",
            f"Lệch dương mùa nồm: {raw_rh_bias:+.1f} µg/m³" if raw_rh_bias is not None else "",
            "negative",
        )
    with m2:
        render_kpi_card(
            "Sai số AI Hiệu chuẩn (CQR)",
            f"{cqr_mae:.2f} µg/m³" if cqr_mae is not None else "N/A",
            f"-{mae_drop_pct:.1f}% sai số" if raw_mae else "",
            "positive",
        )
    with m3:
        render_kpi_card(
            "Độ phủ Dải tin cậy (q10–q90)",
            f"{cqr_cov:.1f}%" if cqr_cov is not None else "N/A",
            f"Độ rộng TB: {cqr_width:.1f} µg/m³" if cqr_width is not None else "",
            "neutral",
        )
    with m4:
        render_kpi_card(
            "Thiên lệch AI Mùa Nồm",
            f"{cqr_rh_bias:+.2f} µg/m³" if cqr_rh_bias is not None else "N/A",
            f"Thô lệch tới {raw_rh_bias:+.1f} µg/m³" if raw_rh_bias is not None else "",
            "positive",
        )

    plot_df = win_res["filtered_df"]
    if plot_df.empty:
        st.warning("Không có dữ liệu kiểm định trong khung ngày đã chọn.")
        return

    plot_ready, res_label, step_hours = resample_for_display(
        plot_df,
        resolution_mode,
        ["y_true", "q50", "q10", "q90", "raw", "relative_humidity_2m"],
    )

    fig_ts = go.Figure()
    for t0, t1 in contiguous_high_rh_spans(plot_ready, high_rh_threshold, step_hours=step_hours):
        fig_ts.add_vrect(x0=t0, x1=t1, fillcolor=COLOR_HUMID, line_width=0, layer="below")

    fig_ts.add_trace(
        go.Scatter(
            x=plot_ready["timestamp_utc"],
            y=plot_ready["q90"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig_ts.add_trace(
        go.Scatter(
            x=plot_ready["timestamp_utc"],
            y=plot_ready["q10"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=COLOR_BAND,
            name="Dải tin cậy AI (q10–q90)",
        )
    )
    fig_ts.add_trace(
        go.Scatter(
            x=plot_ready["timestamp_utc"],
            y=plot_ready["raw"],
            mode="lines",
            line=dict(color=COLOR_RAW, width=1.1, dash="dot"),
            opacity=0.65,
            name="Cảm biến thô (Dragon)",
        )
    )
    fig_ts.add_trace(
        go.Scatter(
            x=plot_ready["timestamp_utc"],
            y=plot_ready["y_true"],
            mode="lines",
            line=dict(color=COLOR_REF, width=2.1),
            name="Trạm chuẩn đối chứng",
        )
    )
    fig_ts.add_trace(
        go.Scatter(
            x=plot_ready["timestamp_utc"],
            y=plot_ready["q50"],
            mode="lines",
            line=dict(color=COLOR_CQR, width=2.3),
            name="AI Hiệu chuẩn (q50)",
        )
    )

    fig_ts = style_plotly_figure(
        fig_ts,
        height=400,
        xaxis_title="Thời gian (UTC)",
        yaxis_title="Nồng độ PM2.5 (µg/m³)",
        title=f"So sánh Chuỗi Thời gian PM2.5 ({res_label})",
    )
    fig_ts.update_layout(hovermode="x unified")
    st.plotly_chart(fig_ts, width="stretch")
    st.caption(
        "Vùng nền xanh nhạt đánh dấu các khung giờ độ ẩm ≥ 85% (hạt ẩm gây cảm biến quang học báo vọt giả). KPI phía trên luôn tính trên dữ liệu 1 giờ gốc."
    )

    st.divider()
    st.markdown("### Giải thích Quyết định AI Từng giờ (TreeSHAP)")

    dragon_gold = gold_df.loc[
        (gold_df["sensor_id"] == int(cfg["calibration"]["target_sensor_id"]))
        & (gold_df["cohort"] == str(cfg["calibration"]["target_cohort"]))
        & (gold_df["timestamp_utc"].isin(plot_df["timestamp_utc"]))
    ].sort_values("timestamp_utc")

    if dragon_gold.empty:
        st.info("Không tìm thấy dữ liệu Gold khớp cho giờ giải thích trong khung chọn.")
        return

    humid_rows = dragon_gold.loc[dragon_gold["relative_humidity_2m"] >= high_rh_threshold].copy()
    if not humid_rows.empty and "ref_idw_pm25" in humid_rows.columns:
        humid_rows["abs_raw_err"] = (humid_rows["pm25_raw"] - humid_rows["ref_idw_pm25"]).abs()
        default_ts = humid_rows.sort_values("abs_raw_err", ascending=False).iloc[0]["timestamp_utc"]
    else:
        default_ts = dragon_gold.iloc[0]["timestamp_utc"]

    ts_options = dragon_gold["timestamp_utc"].tolist()
    default_idx = ts_options.index(default_ts) if default_ts in ts_options else 0

    col_info, col_shap = st.columns([1.0, 1.8])
    with col_info:
        selected_ts = st.selectbox(
            "Chọn mốc giờ phân tích (UTC):",
            options=ts_options,
            index=default_idx,
            format_func=lambda t: t.strftime("%d/%m/%Y %H:%M UTC"),
        )
        row_gold = dragon_gold.loc[dragon_gold["timestamp_utc"] == selected_ts].iloc[[0]]
        shap_res = explain_single_hour_shap(track_a_model, row_gold)

        raw_val = float(row_gold["pm25_raw"].iloc[0])
        ref_val = float(row_gold["ref_idw_pm25"].iloc[0]) if ("ref_idw_pm25" in row_gold.columns and pd.notna(row_gold["ref_idw_pm25"].iloc[0])) else None
        rh_val = float(row_gold["relative_humidity_2m"].iloc[0])

        render_kpi_card("Cảm biến Thô lúc đo", f"{raw_val:.1f} µg/m³", f"Độ ẩm môi trường: {rh_val:.0f}%", "negative" if rh_val >= high_rh_threshold else "neutral")
        render_kpi_card(
            "AI Hiệu chuẩn (q50)",
            f"{shap_res['q50']:.1f} µg/m³",
            f"Khoảng tin cậy: [{shap_res['q10']:.1f}, {shap_res['q90']:.1f}] µg/m³",
            "positive",
        )
        render_kpi_card(
            "Trạm chuẩn Đối chứng",
            f"{ref_val:.1f} µg/m³" if ref_val is not None else "N/A",
            f"Cụm Độ ẩm/Sương đóng góp: {shap_res['humidity_adjustment_ugm3']:+.1f} µg/m³",
            "neutral",
        )

    with col_shap:
        top_contrib = shap_res["contributions_df"].head(8).iloc[::-1]
        y_labels = [
            f"{translate_feature_name(str(r['feature']))} ({r['feature_value']:.1f})"
            if r["feature_value"] is not None
            else translate_feature_name(str(r["feature"]))
            for _, r in top_contrib.iterrows()
        ]
        bar_colors = [COLOR_CQR if v < 0 else COLOR_RAW for v in top_contrib["contribution_ugm3"]]

        fig_shap = go.Figure(
            go.Bar(
                x=top_contrib["contribution_ugm3"],
                y=y_labels,
                orientation="h",
                marker_color=bar_colors,
                text=[f"{v:+.1f}" for v in top_contrib["contribution_ugm3"]],
                textposition="outside",
            )
        )
        fig_shap = style_plotly_figure(
            fig_shap,
            height=380,
            xaxis_title="Mức đóng góp vào dự báo PM2.5 (µg/m³)",
            yaxis_title="",
            title=f"8 Yếu tố Ảnh hưởng Lớn nhất (Nền: {shap_res['base_value']:.1f} → Dự báo AI: {shap_res['q50']:.1f} µg/m³)",
            show_legend=False,
        )
        fig_shap.update_layout(margin=dict(l=16, r=42, t=44, b=24))
        st.plotly_chart(fig_shap, width="stretch")


def _render_screen_fault_diagnosis(artifacts: dict[str, Any]) -> None:
    """Screen 3: Fault state-machine audit table & crisp per-station fault timeline."""
    fault_summary = artifacts["fault_summary"]
    gold_df = artifacts["gold_df"]

    st.subheader("Chẩn đoán Lỗi Cảm biến 5 Cấp độ")
    st.caption("Phân loại nhân quả trực tuyến: Khỏe mạnh · Trôi nền kéo dài · Đứng hình (kẹt giá trị) · Nhảy vọt bất thường · Mất tín hiệu.")

    cohort_map = {
        "Cụm Hoạt động 2025–2026": "cohort_active_2025_2026",
        "Cụm Lịch sử 2024–2025": "cohort_dense_2024_2025",
        "Toàn bộ 2 giai đoạn": "ALL",
    }

    f_col1, f_col2, f_col3 = st.columns([1.2, 2.0, 1.3])
    cohort_label = f_col1.selectbox("Giai đoạn mạng lưới:", options=list(cohort_map.keys()), index=0)
    cohort_key = cohort_map[cohort_label]

    filtered_summary = (
        fault_summary
        if cohort_key == "ALL"
        else fault_summary.loc[fault_summary["cohort"] == cohort_key]
    ).copy()

    station_source = gold_df if cohort_key == "ALL" else gold_df.loc[gold_df["cohort"] == cohort_key]
    station_choices = sorted(
        station_source[["cohort", "sensor_id", "station_name"]].drop_duplicates().to_dict(orient="records"),
        key=lambda r: (r["cohort"], str(r["station_name"]).strip()),
    )
    default_idx = next(
        (i for i, r in enumerate(station_choices) if int(r["sensor_id"]) == 7772087),
        0,
    )
    picked_station = f_col2.selectbox(
        "Chọn trạm cần soi chuỗi lỗi:",
        options=station_choices,
        index=default_idx,
        format_func=lambda r: f"{str(r['station_name']).strip()} (ID: {int(r['sensor_id'])})",
    )
    res_mode = f_col3.radio(
        "Độ phân giải nền:",
        options=["Tự động làm mượt (6h/ngày)", "Chi tiết từng giờ"],
        index=0,
        horizontal=True,
    )

    st_stats = fault_summary.loc[
        (fault_summary["cohort"] == picked_station["cohort"])
        & (fault_summary["sensor_id"] == int(picked_station["sensor_id"]))
    ]
    if not st_stats.empty:
        row_s = st_stats.iloc[0]
        hard_faults = int(row_s["fault_flatline_count"]) + int(row_s["fault_spike_count"])
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Độ đầy đủ dữ liệu", f"{float(row_s['completeness_pct']):.1f}%", f"{int(row_s['valid_rows']):,} giờ hợp lệ", "neutral")
        with c2:
            render_kpi_card("Tỷ lệ giờ Khỏe mạnh", f"{float(row_s['healthy_pct']):.1f}%", f"Trôi nền: {int(row_s['suspect_drift_count']):,} giờ", "positive")
        with c3:
            render_kpi_card(
                "Lỗi cứng (Đứng hình / Nhảy vọt)",
                f"{hard_faults} giờ",
                f"Đứng hình {int(row_s['fault_flatline_count'])}h · Nhảy vọt {int(row_s['fault_spike_count'])}h",
                "negative" if hard_faults > 0 else "positive",
            )
        with c4:
            h_score = float(row_s["health_score"])
            render_kpi_card("Điểm Sức khỏe Trạm", f"{h_score:.1f} / 100", "Trọng số đầy đủ & độ sạch", "positive" if h_score >= 70 else "warning")

    st_df = gold_df.loc[
        (gold_df["cohort"] == picked_station["cohort"])
        & (gold_df["sensor_id"] == int(picked_station["sensor_id"]))
    ].sort_values("timestamp_utc")

    bg_df, bg_label, _ = resample_for_display(st_df, res_mode, ["pm25_raw", "ref_idw_pm25"])

    fig_fault = go.Figure()
    if "ref_idw_pm25" in bg_df.columns:
        fig_fault.add_trace(
            go.Scatter(
                x=bg_df["timestamp_utc"],
                y=bg_df["ref_idw_pm25"],
                mode="lines",
                line=dict(color=COLOR_REF, width=1.4),
                opacity=0.5,
                name="Mặt bằng cụm chuẩn lân cận",
            )
        )
    fig_fault.add_trace(
        go.Scatter(
            x=bg_df["timestamp_utc"],
            y=bg_df["pm25_raw"],
            mode="lines",
            line=dict(color="#475569", width=1.6),
            name=f"PM2.5 đo tại trạm ({bg_label})",
        )
    )

    # Always keep exact unsmoothed hourly fault markers visible
    for status_val, label_vi, color_hex, sym, sz in [
        (SensorStatus.FAULT_SPIKE.value, "Nhảy vọt bất thường", COLOR_RAW, "diamond", 8),
        (SensorStatus.FAULT_FLATLINE.value, "Đứng hình (kẹt giá trị)", COLOR_PURPLE, "square", 7),
        (SensorStatus.SUSPECT_DRIFT.value, "Trôi nền (lệch kéo dài)", COLOR_AMBER, "circle", 4),
    ]:
        f_sub = st_df.loc[st_df["sensor_status"] == status_val]
        if not f_sub.empty:
            fig_fault.add_trace(
                go.Scatter(
                    x=f_sub["timestamp_utc"],
                    y=f_sub["pm25_raw"],
                    mode="markers",
                    marker=dict(color=color_hex, size=sz, symbol=sym),
                    name=f"{label_vi} ({len(f_sub)}h)",
                )
            )

    fig_fault = style_plotly_figure(
        fig_fault,
        height=390,
        xaxis_title="Thời gian (UTC)",
        yaxis_title="PM2.5 (µg/m³)",
        title=f"Diễn biến Sức khỏe & Điểm Bắt lỗi — {str(picked_station['station_name']).strip()}",
    )
    fig_fault.update_layout(hovermode="x unified")
    st.plotly_chart(fig_fault, width="stretch")

    st.markdown("##### Bảng Kiểm toán Sức khỏe Toàn mạng")
    audit_display = filtered_summary.sort_values("health_score", ascending=False).copy()
    audit_display["hard_fault_hours"] = (
        audit_display["fault_flatline_count"] + audit_display["fault_spike_count"]
    )
    audit_display["type_vi"] = audit_display["station_type"].map(
        lambda t: STATION_TYPE_VI.get(str(t), str(t))
    )
    audit_table = audit_display.loc[
        :,
        [
            "station_name",
            "type_vi",
            "completeness_pct",
            "healthy_pct",
            "suspect_drift_count",
            "hard_fault_hours",
            "health_score",
        ],
    ]
    audit_table.columns = [
        "Tên trạm",
        "Loại",
        "Đầy đủ (%)",
        "Khỏe mạnh (%)",
        "Trôi nền (giờ)",
        "Đứng hình / Nhảy vọt (giờ)",
        "Điểm sức khỏe",
    ]
    st.dataframe(
        audit_table,
        width="stretch",
        hide_index=True,
        column_config={
            "Đầy đủ (%)": st.column_config.NumberColumn("Đầy đủ (%)", format="%.1f%%"),
            "Khỏe mạnh (%)": st.column_config.NumberColumn("Khỏe mạnh (%)", format="%.1f%%"),
            "Trôi nền (giờ)": st.column_config.NumberColumn("Trôi nền (giờ)", format="%d"),
            "Đứng hình / Nhảy vọt (giờ)": st.column_config.NumberColumn("Đứng hình / Nhảy vọt (giờ)", format="%d"),
            "Điểm sức khỏe": st.column_config.ProgressColumn(
                "Điểm sức khỏe", min_value=0, max_value=100, format="%.1f"
            ),
        },
    )


def _render_screen_decision(artifacts: dict[str, Any]) -> None:
    """Screen 4: Station Placement Optimizer and 3-year ROI / Adaptive Duty-Cycling."""
    cfg = artifacts["config"]
    stations_audit = artifacts["stations_audit"]
    duty_sim = artifacts["duty_sim"]

    st.subheader("Quy hoạch Mạng lưới Trạm & Bài toán Kinh tế (ROI)")
    st.caption("Thuật toán tham lam giảm vùng mù bất định Conformal, bảo trì cảm biến mùa nồm và tính toán hiệu quả vốn 3 năm.")

    sub_place, sub_roi = st.tabs(
        ["1. Tối ưu Vị trí Trạm Mới / Phục hồi", "2. Bài toán Kinh tế (ROI) & Bảo trì Mùa Nồm"]
    )

    with sub_place:
        col_ctrl, col_map = st.columns([1.0, 1.75])
        with col_ctrl:
            mode_choice = st.radio(
                "Chiến lược quy hoạch:",
                options=["Mở rộng Quận mới", "Phục hồi Trạm cũ"],
                index=0,
            )
            w_u = st.slider(
                "Ưu tiên giảm bất định AI:",
                min_value=0.0,
                max_value=1.0,
                value=float(cfg["decision_engine"]["placement"]["uncertainty_weight"]),
                step=0.05,
            )
            w_p = round(1.0 - w_u, 2)
            st.caption(f"Trọng số Mật độ Dân cư tự động: **{w_p:.2f}** (tổng = 1.00)")
            st.markdown(
                """
                <div class="exec-callout" style="margin-top: 8px;">
                    <strong>Nguyên tắc Chọn vị trí:</strong><br/>
                    • Tính độ bất định không gian Conformal [q10–q90].<br/>
                    • Ràng buộc khoảng cách tối thiểu ≥ 3,0 km so với trạm hiện hữu và điểm vừa chọn.<br/>
                    • Tránh mặt nước sông Hồng và Hồ Tây.
                </div>
                """,
                unsafe_allow_html=True,
            )

        mode_key = "expansion" if "Mở rộng" in mode_choice else "revival"
        ranked_df = cached_rank_placement(mode_key=mode_key, w_u=float(w_u), w_p=float(w_p))

        active_ids = [int(s) for s in cfg["decision_engine"]["placement"]["active_reference_sensor_ids"]]
        active_map = stations_audit.loc[stations_audit["sensor_id"].astype(int).isin(active_ids)].drop_duplicates("sensor_id")

        fig_plan = go.Figure()
        fig_plan.add_trace(
            go.Scattermap(
                lat=active_map["lat"],
                lon=active_map["lon"],
                mode="markers",
                marker=dict(size=13, color=COLOR_REF),
                name="Trạm chuẩn đang chạy (4 trạm)",
                text=[f"<b>{r['name']}</b><br>Trạm chuẩn neo hiện hữu" for _, r in active_map.iterrows()],
                hoverinfo="text",
            )
        )
        fig_plan.add_trace(
            go.Scattermap(
                lat=ranked_df["lat"],
                lon=ranked_df["lon"],
                mode="markers+text",
                marker=dict(size=20, color=COLOR_RAW),
                text=[f"  #{int(r['rank'])} {r['name']}" for _, r in ranked_df.iterrows()],
                textposition="middle right",
                textfont=dict(color=COLOR_REF, size=12, family="sans-serif"),
                name="Top 5 Vị trí Đề xuất",
                hovertext=[
                    f"<b>Hạng #{int(r['rank'])}: {r['name']}</b><br>Độ bất định TB: {float(r['mean_uncertainty_width']):.1f} µg/m³<br>Cách trạm chuẩn: {float(r['nearest_active_km']):.1f} km<br>Điểm ưu tiên: {float(r['priority_score']):.2f}"
                    for _, r in ranked_df.iterrows()
                ],
                hoverinfo="text",
            )
        )
        fig_plan.update_layout(
            map=dict(
                style=MAP_STYLE,
                center=dict(
                    lat=float(cfg["region"]["center_lat"]),
                    lon=float(cfg["region"]["center_lon"]),
                ),
                zoom=10.2,
            ),
            height=410,
            margin=dict(l=0, r=0, t=34, b=0),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0.0, bgcolor="rgba(255,255,255,0)"),
        )
        with col_map:
            st.plotly_chart(fig_plan, width="stretch")

        st.markdown("##### Danh sách Top 5 Vị trí Ưu tiên Triển khai")
        top5_clean = ranked_df.loc[
            :, ["rank", "name", "mean_uncertainty_width", "nearest_active_km", "priority_score"]
        ].copy()
        top5_clean["rank"] = top5_clean["rank"].map(lambda r: f"#{int(r)}")
        top5_clean.columns = [
            "Hạng",
            "Khu vực / Trạm đề xuất",
            "Độ bất định TB (µg/m³)",
            "Cách trạm chuẩn (km)",
            "Điểm ưu tiên",
        ]
        st.dataframe(
            top5_clean,
            width="stretch",
            hide_index=True,
            column_config={
                "Độ bất định TB (µg/m³)": st.column_config.NumberColumn("Độ bất định TB (µg/m³)", format="%.1f"),
                "Cách trạm chuẩn (km)": st.column_config.NumberColumn("Cách trạm chuẩn (km)", format="%.1f km"),
                "Điểm ưu tiên": st.column_config.ProgressColumn(
                    "Điểm ưu tiên", min_value=0.0, max_value=1.0, format="%.2f"
                ),
            },
        )

    with sub_roi:
        col_roi, col_duty = st.columns([1.15, 1.0])

        with col_roi:
            st.markdown("##### Máy tính Ngân sách Mạng lưới 3 Năm")
            s1, s2 = st.columns(2)
            n_target = s1.slider("Tổng số trạm mục tiêu:", min_value=10, max_value=50, value=25, step=1)
            n_anchors = s2.slider(
                "Số trạm chuẩn neo:",
                min_value=2,
                max_value=min(10, n_target),
                value=min(5, n_target),
                step=1,
            )
            roi = compute_network_roi(n_target_nodes=n_target, n_reference_anchors=n_anchors, config=cfg)

            rk1, rk2 = st.columns(2)
            with rk1:
                render_kpi_card(
                    "Chi phí Thuần Trạm Chuẩn",
                    f"${roi['all_reference_total_3yr_usd']:,.0f}",
                    f"${roi['reference_cost_per_node_3yr_usd']:,.0f} / trạm (3 năm)",
                    "neutral",
                )
                render_kpi_card(
                    "Tiết kiệm Ngân sách",
                    f"${roi['savings_usd']:,.0f}",
                    f"Hiệu suất gấp {roi['cost_efficiency_multiplier']:.2f}x",
                    "positive",
                )
            with rk2:
                render_kpi_card(
                    "Chi phí Mạng Lai AI",
                    f"${roi['hybrid_total_3yr_usd']:,.0f}",
                    f"Giảm {roi['savings_pct']:.1f}% tổng chi phí",
                    "positive",
                )
                render_kpi_card(
                    "Quy mô cùng Ngân sách",
                    f"{roi['nodes_deployable_same_budget']} trạm",
                    f"So với {n_target} trạm thuần chuẩn",
                    "positive",
                )

            fig_roi = go.Figure(
                data=[
                    go.Bar(
                        name="CAPEX Ban đầu",
                        x=["Thuần Trạm Chuẩn", "Mạng Lai AI"],
                        y=[roi["all_reference_capex_usd"], roi["hybrid_capex_usd"]],
                        marker_color=COLOR_REF,
                    ),
                    go.Bar(
                        name="OPEX 3 Năm + AI",
                        x=["Thuần Trạm Chuẩn", "Mạng Lai AI"],
                        y=[roi["all_reference_opex_3yr_usd"], roi["hybrid_opex_3yr_usd"]],
                        marker_color=COLOR_CQR,
                    ),
                ]
            )
            fig_roi = style_plotly_figure(
                fig_roi,
                height=290,
                yaxis_title="Tổng Chi phí 3 Năm (USD)",
                title="So sánh Cơ cấu Vốn Đầu tư & Vận hành",
            )
            fig_roi.update_layout(barmode="stack")
            st.plotly_chart(fig_roi, width="stretch")

        with col_duty:
            st.markdown("##### Bảo trì Dự đoán Mùa Nồm (Adaptive Duty-Cycling)")
            d_sum = duty_sim["dragon_summary"]
            c_sum = duty_sim["cohort_summary"]

            dk1, dk2 = st.columns(2)
            with dk1:
                render_kpi_card(
                    "Giờ giảm Tần suất Đo",
                    f"{d_sum['reduced_duty_pct']:.1f}%",
                    f"Toàn cụm đạt {c_sum['reduced_duty_pct']:.1f}%",
                    "positive",
                )
                render_kpi_card(
                    "Tuổi thọ Laser Kéo dài",
                    f"+{d_sum['lifespan_extension_months']:.1f} tháng",
                    f"18,0 → {d_sum['extended_lifespan_months']:.1f} tháng",
                    "positive",
                )
            with dk2:
                render_kpi_card(
                    "Giảm giờ Laser Mùa Nồm",
                    f"{d_sum['humid_laser_hours_saved_pct']:.1f}%",
                    f"Toàn cụm giảm {c_sum['humid_laser_hours_saved_pct']:.1f}%",
                    "positive",
                )
                render_kpi_card(
                    "An toàn Đỉnh Ô nhiễm",
                    f"{d_sum['high_pm25_full_duty_pct']:.1f}%",
                    "100% đo tối đa khi PM2.5 ≥ 75",
                    "positive",
                )

            st.markdown(
                """
                <div class="exec-callout" style="margin-top: 6px;">
                    <strong>Cơ chế Bảo vệ Cảm biến Thông minh:</strong>
                    <ul style="margin: 6px 0 0 18px; padding: 0;">
                        <li>Tự động hạ chu kỳ chiếu laser xuống <b>35%</b> khi độ ẩm ≥ 85%, điểm sương sát nhiệt độ không khí (≤ 2°C) và nồng độ 3 giờ qua ổn định.</li>
                        <li>Lập tức mở lại <b>100% công suất đo</b> nếu chỉ số hiệu chuẩn vượt ngưỡng cảnh báo 75 µg/m³ — không bỏ sót bất kỳ đỉnh ô nhiễm nào.</li>
                        <li>Giảm bám ẩm & suy hao đi-ốt quang học, kéo dài vòng đời cảm biến thêm gần <b>4 tháng</b>.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_stress_random_benchmark(artifacts: dict[str, Any]) -> None:
    """Stress Lab Mode 1: Real-data random window benchmark & Track B LOSO summary."""
    cfg = artifacts["config"]
    preds_a = artifacts["preds_a"]
    report = artifacts["benchmark_report"]
    high_rh_threshold = float(cfg["quality_control"]["high_humidity_threshold"])

    wf_preds = preds_a.loc[preds_a["split_type"] == "walk_forward"].sort_values("timestamp_utc")
    min_d = wf_preds["timestamp_utc"].min().date()
    max_d = wf_preds["timestamp_utc"].max().date()
    max_start_d = (pd.Timestamp(max_d) - pd.Timedelta(days=14)).date()

    if "lab_date_picker" not in st.session_state:
        st.session_state["lab_date_picker"] = (
            pd.Timestamp("2026-02-15").date(),
            pd.Timestamp("2026-03-01").date(),
        )

    b_col1, b_col2 = st.columns([1.0, 1.8])
    if b_col1.button("Chọn ngẫu nhiên 14 ngày", key="btn_random_window", width="stretch"):
        span_days = max(1, (max_start_d - min_d).days)
        rand_offset = random.randint(0, span_days)
        r_start = (pd.Timestamp(min_d) + pd.Timedelta(days=rand_offset)).date()
        r_end = (pd.Timestamp(r_start) + pd.Timedelta(days=14)).date()
        st.session_state["lab_date_picker"] = (r_start, r_end)

    picked_lab = b_col2.date_input(
        "Khoảng ngày kiểm định thực tế:",
        min_value=min_d,
        max_value=max_d,
        key="lab_date_picker",
    )
    if isinstance(picked_lab, tuple) and len(picked_lab) == 2:
        lab_start, lab_end = picked_lab[0], picked_lab[1]
    else:
        lab_start, lab_end = st.session_state["lab_date_picker"]

    lab_win = evaluate_track_a_window(
        wf_preds,
        start_utc=f"{lab_start}T00:00:00Z",
        end_utc=f"{lab_end}T23:59:59Z",
        high_rh_threshold=high_rh_threshold,
    )

    model_vi = {
        "raw_sensor": "Cảm biến Thô (Raw)",
        "ridge": "Hồi quy Tuyến tính (Ridge)",
        "conformal_lgbm": "AI Hiệu chuẩn (Conformal LightGBM)",
    }
    bench_rows = []
    for slice_lbl, bundle in [("Toàn khung giờ", lab_win["full"]), ("Giờ Nồm ẩm (RH ≥ 85%)", lab_win["high_rh"])]:
        for model_key in ("raw_sensor", "ridge", "conformal_lgbm"):
            m = bundle[model_key]
            bench_rows.append(
                {
                    "Phạm vi đánh giá": slice_lbl,
                    "Mô hình": model_vi[model_key],
                    "Số giờ": m["n_samples"],
                    "MAE (µg/m³)": m["mae"],
                    "RMSE (µg/m³)": m["rmse"],
                    "R²": m["r2"],
                    "Thiên lệch": m["bias"],
                    "Độ phủ (%)": m["coverage_pct"],
                }
            )
    bench_df = pd.DataFrame(bench_rows)

    cqr_mae_win = lab_win["full"]["conformal_lgbm"]["mae"]
    raw_mae_win = lab_win["full"]["raw_sensor"]["mae"]
    win_pass = cqr_mae_win is not None and raw_mae_win is not None and cqr_mae_win < raw_mae_win
    pill_html = (
        '<span class="exec-pill-ok">ĐẠT: AI vượt Cảm biến thô</span>'
        if win_pass
        else '<span class="exec-pill-warn">CẦN KIỂM TRA</span>'
    )
    st.markdown(
        f"**Kết quả Khung {lab_start} → {lab_end}** ({lab_win['n_samples']} giờ dữ liệu thật) &nbsp; {pill_html}",
        unsafe_allow_html=True,
    )
    st.dataframe(
        bench_df,
        width="stretch",
        hide_index=True,
        column_config={
            "MAE (µg/m³)": st.column_config.NumberColumn("MAE (µg/m³)", format="%.2f"),
            "RMSE (µg/m³)": st.column_config.NumberColumn("RMSE (µg/m³)", format="%.2f"),
            "R²": st.column_config.NumberColumn("R²", format="%.2f"),
            "Thiên lệch": st.column_config.NumberColumn("Thiên lệch", format="%+.2f"),
            "Độ phủ (%)": st.column_config.NumberColumn("Độ phủ (%)", format="%.1f%%"),
        },
    )

    with st.expander("Xem chi tiết Kiểm định Không gian 16 Trạm (Track B LOSO-CV)"):
        loso_vi = {
            "cams_raw": "Vệ tinh CAMS Thô",
            "spatial_idw": "Nội suy Khoảng cách (IDW)",
            "ridge": "Hồi quy Phần dư (Ridge)",
            "conformal_lgbm": "AI Hiệu chuẩn Phần dư (CQR)",
        }
        loso_rows = [
            {
                "Mô hình": loso_vi.get(k, k),
                "Số mẫu": v["n_samples"],
                "MAE (µg/m³)": v["mae"],
                "RMSE (µg/m³)": v["rmse"],
                "R²": v["r2"],
                "Độ phủ (%)": v["coverage_pct"],
            }
            for k, v in report["track_b"]["loso_full"].items()
        ]
        st.dataframe(
            pd.DataFrame(loso_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "MAE (µg/m³)": st.column_config.NumberColumn("MAE (µg/m³)", format="%.2f"),
                "RMSE (µg/m³)": st.column_config.NumberColumn("RMSE (µg/m³)", format="%.2f"),
                "R²": st.column_config.NumberColumn("R²", format="%.2f"),
                "Độ phủ (%)": st.column_config.NumberColumn("Độ phủ (%)", format="%.1f%%"),
            },
        )
        per_st_df = pd.DataFrame(report["track_b"]["per_station_loso"]).loc[
            :, ["station_name", "n_samples", "cams_mae", "idw_mae", "cqr_mae", "cqr_r2", "cqr_coverage_pct"]
        ].copy()
        per_st_df["station_name"] = per_st_df["station_name"].astype(str).str.strip()
        per_st_df.columns = [
            "Tên trạm bị ẩn (LOSO)",
            "Số giờ",
            "MAE CAMS",
            "MAE IDW",
            "MAE AI (CQR)",
            "R² AI",
            "Độ phủ (%)",
        ]
        st.dataframe(
            per_st_df,
            width="stretch",
            hide_index=True,
            column_config={
                "MAE CAMS": st.column_config.NumberColumn("MAE CAMS", format="%.2f"),
                "MAE IDW": st.column_config.NumberColumn("MAE IDW", format="%.2f"),
                "MAE AI (CQR)": st.column_config.NumberColumn("MAE AI (CQR)", format="%.2f"),
                "R² AI": st.column_config.NumberColumn("R² AI", format="%.2f"),
                "Độ phủ (%)": st.column_config.NumberColumn("Độ phủ (%)", format="%.1f%%"),
            },
        )


def _render_stress_fault_injection(artifacts: dict[str, Any]) -> None:
    """Stress Lab Mode 2: Controlled in-memory fault injection."""
    cfg = artifacts["config"]
    gold_df = artifacts["gold_df"]

    fault_label_map = {
        "Đứng hình / Kẹt giá trị (Flatline)": "FLATLINE",
        "Nhảy vọt bất thường (Spike)": "SPIKE",
        "Trôi nền kéo dài (Drift)": "DRIFT",
    }
    f1, f2, f3 = st.columns(3)
    fault_label = f1.selectbox("Loại lỗi mô phỏng:", options=list(fault_label_map.keys()))
    fault_type = fault_label_map[fault_label]

    fault_duration = f2.slider(
        "Thời lượng tiêm (giờ):",
        min_value=1,
        max_value=168,
        value=12 if fault_type == "FLATLINE" else (2 if fault_type == "SPIKE" else 140),
        key=f"fault_dur_{fault_type}",
    )
    fault_mag = f3.number_input(
        "Biên độ / Giá trị tiêm (µg/m³):",
        min_value=0.0,
        max_value=900.0,
        value=45.0 if fault_type == "FLATLINE" else (400.0 if fault_type == "SPIKE" else 65.0),
        key=f"fault_mag_{fault_type}",
    )

    if st.button("Chạy Tiêm Lỗi & Kiểm tra Engine", key="btn_fault_inj"):
        cohort_act = gold_df.loc[gold_df["cohort"] == str(cfg["calibration"]["target_cohort"])].copy()
        max_t = cohort_act["timestamp_utc"].max()
        recent_cohort = cohort_act.loc[cohort_act["timestamp_utc"] > max_t - pd.Timedelta(days=14)].copy()
        dragon_len = len(recent_cohort.loc[recent_cohort["sensor_id"] == int(cfg["calibration"]["target_sensor_id"])])
        safe_start = min(24, max(0, dragon_len - fault_duration - 1))

        st.session_state["last_inj_res"] = inject_controlled_fault(
            recent_cohort,
            fault_type=fault_type,
            start_idx=safe_start,
            duration_hours=fault_duration,
            magnitude=fault_mag,
            config=cfg,
            target_sensor_id=int(cfg["calibration"]["target_sensor_id"]),
        )

    inj_res = st.session_state.get("last_inj_res")
    if inj_res is not None:
        is_ok = inj_res["detected_hours_count"] > 0
        c1, c2, c3 = st.columns(3)
        with c1:
            render_kpi_card("Kết quả Kiểm thử Engine", "ĐẠT" if is_ok else "CHƯA BẮT ĐƯỢC", f"Kịch bản: {fault_type}", "positive" if is_ok else "warning")
        with c2:
            render_kpi_card("Số giờ Bắt trúng", f"{inj_res['detected_hours_count']} / {inj_res['injected_hours']} giờ", "Không trộn vào dữ liệu thật", "positive" if is_ok else "neutral")
        with c3:
            offset_val = inj_res["first_detected_offset_hours"]
            render_kpi_card("Độ trễ Phát hiện", f"{offset_val} giờ" if offset_val is not None else "N/A", "Tính từ lúc sự cố xảy ra", "neutral")

        sim_dragon = inj_res["simulated_df"].loc[
            inj_res["simulated_df"]["sensor_id"] == int(cfg["calibration"]["target_sensor_id"])
        ].sort_values("timestamp_utc")
        det_pts = sim_dragon.loc[sim_dragon["sensor_status"] == inj_res["expected_status"]]

        fig_inj = go.Figure()
        fig_inj.add_trace(
            go.Scatter(
                x=sim_dragon["timestamp_utc"],
                y=sim_dragon["pm25_raw"],
                mode="lines",
                name="PM2.5 sau tiêm lỗi",
                line=dict(color=COLOR_REF, width=1.6),
            )
        )
        fig_inj.add_trace(
            go.Scatter(
                x=det_pts["timestamp_utc"],
                y=det_pts["pm25_raw"],
                mode="markers",
                name="Engine tự động gắn cờ lỗi",
                marker=dict(color=COLOR_RAW, size=9, symbol="diamond"),
            )
        )
        fig_inj = style_plotly_figure(fig_inj, height=320, xaxis_title="Thời gian (UTC)", yaxis_title="PM2.5 (µg/m³)")
        st.plotly_chart(fig_inj, width="stretch")


def _render_stress_blackout(artifacts: dict[str, Any], models: dict[str, Any]) -> None:
    """Stress Lab Mode 3: Simulate live station blackout and revival ranking response."""
    cfg = artifacts["config"]
    gold_df = artifacts["gold_df"]
    stations_audit = artifacts["stations_audit"]
    track_b_model = models["track_b"]

    name_lookup = dict(zip(stations_audit["sensor_id"].astype(int), stations_audit["name"].astype(str).str.strip()))
    active_refs = [int(s) for s in cfg["decision_engine"]["placement"]["active_reference_sensor_ids"]]
    blk_sid = st.selectbox(
        "Chọn trạm chuẩn mô phỏng mất kết nối đột ngột:",
        options=active_refs,
        index=min(1, len(active_refs) - 1),
        format_func=lambda sid: f"{name_lookup.get(sid, f'Trạm {sid}')} (ID: {sid})",
    )

    if st.button("Mô phỏng Tắt trạm (7 ngày gần nhất)", key="btn_blackout"):
        st.session_state["last_blk_res"] = simulate_station_blackout(
            gold_df, blk_sid, track_b_model, cfg, days=7
        )

    blk_res = st.session_state.get("last_blk_res")
    if blk_res is not None:
        c1, c2, c3 = st.columns(3)
        with c1:
            render_kpi_card(
                f"Độ bất định khi tắt {blk_res['station_name']}",
                f"{blk_res['blackout_mean_width_ugm3']:.2f} µg/m³",
                "Trung bình dải tin cậy [q10–q90] khu vực",
                "warning",
            )
        with c2:
            render_kpi_card(
                "Trạm chuẩn gần nhất còn lại",
                f"{blk_res['nearest_remaining_ref_km']:.2f} km",
                "Khoảng cách nội suy thay thế",
                "neutral",
            )
        with c3:
            render_kpi_card(
                "Hạng ưu tiên Khôi phục",
                f"#{blk_res['revival_rank_after_blackout']}",
                "Đề xuất bởi bộ tối ưu vị trí",
                "positive",
            )


def _render_stress_api_latency(artifacts: dict[str, Any], models: dict[str, Any]) -> None:
    """Stress Lab Mode 4: API outage fallback safety & 4,800-row batch latency benchmark."""
    cfg = artifacts["config"]
    gold_df = artifacts["gold_df"]
    track_a_model = models["track_a"]
    track_b_model = models["track_b"]

    col_deg, col_lat = st.columns(2)
    with col_deg:
        st.markdown("##### 1. Kiểm thử Đứt API Thời tiết / Vệ tinh")
        outage_map = {
            "Mất API Thời tiết (Open-Meteo)": "weather_outage",
            "Mất API Vệ tinh (CAMS)": "cams_outage",
            "Mất đồng thời cả 2 API": "both_outage",
        }
        outage_lbl = st.selectbox("Kịch bản mất dữ liệu:", options=list(outage_map.keys()))
        if st.button("Kiểm tra Chế độ Suy giảm An toàn", key="btn_degraded"):
            sample_row = gold_df.loc[gold_df["sensor_id"] == int(cfg["calibration"]["target_sensor_id"])].tail(12)
            st.session_state["last_deg_res"] = simulate_degraded_api_mode(
                sample_row, track_a_model, missing_mode=outage_map[outage_lbl], config=cfg
            )
        deg_res = st.session_state.get("last_deg_res")
        if deg_res is not None:
            render_kpi_card(
                "Trạng thái Suy giảm An toàn",
                "VẬN HÀNH AN TOÀN" if not deg_res["crashed"] else "LỖI",
                f"Biên tin cậy tự nới rộng: {deg_res['normal_mean_width']} → {deg_res['degraded_mean_width']} µg/m³ · Không dùng dữ liệu giả",
                "positive" if not deg_res["crashed"] else "negative",
            )

    with col_lat:
        st.markdown("##### 2. Đo Tốc độ Xử lý Lô 4.800 Dòng")
        st.caption("Mô phỏng suy luận đồng thời 200 trạm × 24 giờ (< 200 ms đạt chuẩn thực chiến).")
        if st.button("Đo Tốc độ 4.800 dòng", key="btn_latency"):
            st.session_state["last_lat_res"] = run_scale_latency_benchmark(
                track_a_model, track_b_model, gold_df, n_rows=4800
            )
        lat_res = st.session_state.get("last_lat_res")
        if lat_res is not None:
            pass_a = lat_res["track_a_latency_ms"] < 200.0
            pass_b = lat_res["track_b_latency_ms"] < 200.0
            l1, l2 = st.columns(2)
            with l1:
                render_kpi_card("Tốc độ Nhánh A", f"{lat_res['track_a_latency_ms']} ms", "ĐẠT (< 200 ms)" if pass_a else "CHẬM", "positive" if pass_a else "warning")
            with l2:
                render_kpi_card("Tốc độ Nhánh B", f"{lat_res['track_b_latency_ms']} ms", "ĐẠT (< 200 ms)" if pass_b else "CHẬM", "positive" if pass_b else "warning")


def _render_screen_stress_lab(artifacts: dict[str, Any], models: dict[str, Any]) -> None:
    """Screen 5: Focused Stress Lab with 1 test at a time via segmented control."""
    st.subheader("Phòng Thử nghiệm & Kiểm tải (Stress Lab)")
    st.caption("Kiểm định độ chính xác trên dữ liệu thực địa ngẫu nhiên và mô phỏng sự cố cách ly hoàn toàn khỏi dữ liệu sản xuất.")

    st.markdown(
        '<div class="exec-banner-real"><strong>Tách bạch Dữ liệu Nghiêm ngặt:</strong> Bài test Benchmark dùng 100% Dữ liệu Thật. Các bài mô phỏng sự cố chỉ chạy trên bản sao trong bộ nhớ, tuyệt đối không ghi đè dữ liệu Gold.</div>',
        unsafe_allow_html=True,
    )

    lab_options = [
        "Benchmark Ngẫu nhiên (Thật)",
        "Tiêm Lỗi Cảm biến",
        "Tắt Trạm Đột Ngột",
        "Đứt API & Đo Tốc độ",
    ]
    selected_mode = st.segmented_control(
        "Chọn bài kiểm thử:",
        options=lab_options,
        default=lab_options[0],
        required=True,
        key="stress_lab_mode",
        label_visibility="collapsed",
    )
    active_mode = selected_mode or lab_options[0]

    if active_mode == lab_options[0]:
        _render_stress_random_benchmark(artifacts)
    elif active_mode == lab_options[1]:
        _render_stress_fault_injection(artifacts)
    elif active_mode == lab_options[2]:
        _render_stress_blackout(artifacts, models)
    else:
        _render_stress_api_latency(artifacts, models)


def main() -> None:
    """Main Streamlit SaaS dashboard entrypoint."""
    artifacts = load_cached_artifacts("config.yaml")
    models = load_cached_models("config.yaml")

    selected_screen = _render_top_bar(artifacts)

    if selected_screen == NAV_SCREENS[0]:
        _render_screen_overview(artifacts)
    elif selected_screen == NAV_SCREENS[1]:
        _render_screen_calibration(artifacts, models)
    elif selected_screen == NAV_SCREENS[2]:
        _render_screen_fault_diagnosis(artifacts)
    elif selected_screen == NAV_SCREENS[3]:
        _render_screen_decision(artifacts)
    else:
        _render_screen_stress_lab(artifacts, models)


if __name__ == "__main__":
    main()
