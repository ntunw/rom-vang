"""Decoupled benchmark slicing, TreeSHAP explanation, and fault/outage stress engine."""

from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from src import load_config
from src.calibration import ConformalQuantileCalibrator, compute_regression_metrics
from src.decision_engine import (
    _build_revival_candidates,
    _prepare_placement_context,
    _score_candidate_location,
    _score_candidates_batch,
    rank_optimal_station_locations,
)
from src.fault_diagnosis import SensorFaultEngine
from src.schemas import SensorStatus


def _resolve_config(config: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Load YAML config from path or return dictionary directly."""
    if isinstance(config, dict):
        return config
    return load_config(config)


def _to_utc_ns(values: Any) -> pd.Series:
    """Normalize timestamps strictly to datetime64[ns, UTC]."""
    return pd.to_datetime(values, utc=True).astype("datetime64[ns, UTC]")


def evaluate_track_a_window(
    preds_df: pd.DataFrame,
    start_utc: str | pd.Timestamp,
    end_utc: str | pd.Timestamp,
    high_rh_threshold: float = 85.0,
) -> dict[str, Any]:
    """Evaluate Raw, Ridge, and Conformal LightGBM metrics over a custom UTC window."""
    df = preds_df.copy()
    df["timestamp_utc"] = _to_utc_ns(df["timestamp_utc"])

    t_start = pd.Timestamp(start_utc)
    t_start = t_start.tz_localize("UTC") if t_start.tzinfo is None else t_start.tz_convert("UTC")
    t_end = pd.Timestamp(end_utc)
    t_end = t_end.tz_localize("UTC") if t_end.tzinfo is None else t_end.tz_convert("UTC")

    sliced = df.loc[(df["timestamp_utc"] >= t_start) & (df["timestamp_utc"] <= t_end)].copy()
    if "split_type" in sliced.columns:
        # Prefer walk-forward out-of-sample rows if both holdout and walk_forward overlap
        sliced = sliced.sort_values(["timestamp_utc", "split_type"], ascending=[True, False])
    sliced = sliced.drop_duplicates(subset=["timestamp_utc"], keep="first").sort_values("timestamp_utc")

    high_rh_slice = sliced.loc[sliced["relative_humidity_2m"] >= float(high_rh_threshold)]

    def _metrics_bundle(sub: pd.DataFrame) -> dict[str, Any]:
        return {
            "raw_sensor": compute_regression_metrics(sub["y_true"], sub["raw"]),
            "ridge": compute_regression_metrics(sub["y_true"], sub["ridge"]),
            "conformal_lgbm": compute_regression_metrics(
                sub["y_true"],
                sub["q50"],
                q10=sub["q10"],
                q90=sub["q90"],
            ),
        }

    return {
        "start_utc": t_start.isoformat(),
        "end_utc": t_end.isoformat(),
        "n_samples": int(len(sliced)),
        "n_high_rh": int(len(high_rh_slice)),
        "full": _metrics_bundle(sliced),
        "high_rh": _metrics_bundle(high_rh_slice),
        "filtered_df": sliced,
    }


def explain_single_hour_shap(
    calibrator: ConformalQuantileCalibrator,
    row_df: pd.DataFrame,
) -> dict[str, Any]:
    """Explain one hourly prediction using native LightGBM TreeSHAP (``pred_contrib=True``)."""
    if row_df.empty:
        raise ValueError("row_df must contain at least 1 row for single-hour TreeSHAP explanation.")

    single_row = row_df.iloc[[0]].copy()
    preds = calibrator.predict_intervals(single_row)
    shap_df, _ = calibrator.explain_predictions(single_row)

    base_value = float(shap_df["base_value"].iloc[0])
    feature_contribs = shap_df.drop(columns=["base_value"]).iloc[0]
    raw_q50_pred = float(feature_contribs.sum() + base_value)

    humidity_features = {
        "relative_humidity_2m",
        "dew_point_2m",
        "dew_point_depression",
        "is_high_humidity",
        "hygroscopic_factor",
        "pm25_x_rh",
        "pm25_x_hygro",
        "rh_delta_1h",
        "rh_delta_3h",
    }
    humidity_adjustment = float(
        sum(float(feature_contribs[col]) for col in feature_contribs.index if col in humidity_features)
    )

    contrib_rows = [
        {
            "feature": col,
            "feature_value": float(single_row[col].iloc[0]) if col in single_row.columns and pd.notna(single_row[col].iloc[0]) else None,
            "contribution_ugm3": float(feature_contribs[col]),
        }
        for col in calibrator.feature_cols
    ]
    contributions_df = (
        pd.DataFrame(contrib_rows)
        .assign(abs_contrib=lambda d: d["contribution_ugm3"].abs())
        .sort_values("abs_contrib", ascending=False)
        .drop(columns=["abs_contrib"])
        .reset_index(drop=True)
    )

    return {
        "timestamp_utc": str(single_row["timestamp_utc"].iloc[0]) if "timestamp_utc" in single_row.columns else None,
        "q10": float(preds["q10"].iloc[0]),
        "q50": float(preds["q50"].iloc[0]),
        "q90": float(preds["q90"].iloc[0]),
        "base_value": base_value,
        "raw_q50_pred": raw_q50_pred,
        "contributions_sum_plus_bias": raw_q50_pred,
        "humidity_adjustment_ugm3": round(humidity_adjustment, 4),
        "contributions_df": contributions_df,
        "top_positive": contributions_df[contributions_df["contribution_ugm3"] > 0].head(5).to_dict(orient="records"),
        "top_negative": contributions_df[contributions_df["contribution_ugm3"] < 0].head(5).to_dict(orient="records"),
    }


def inject_controlled_fault(
    station_df: pd.DataFrame,
    fault_type: Literal["FLATLINE", "SPIKE", "DRIFT"],
    start_idx: int,
    duration_hours: int,
    magnitude: float | None = None,
    config: dict[str, Any] | str | Path = "config.yaml",
    target_sensor_id: int | None = None,
) -> dict[str, Any]:
    """Inject a controlled fault purely in-memory on a copy (``is_simulated_fault=True``) and audit detection."""
    if duration_hours < 1:
        raise ValueError("duration_hours must be >= 1.")

    cfg = _resolve_config(config)
    sim_df = station_df.copy()
    sim_df["timestamp_utc"] = _to_utc_ns(sim_df["timestamp_utc"])
    sim_df["is_simulated_fault"] = False

    if target_sensor_id is not None:
        sid = int(target_sensor_id)
    elif "station_type" in sim_df.columns and (sim_df["station_type"] == "LOW_COST").any():
        sid = int(sim_df.loc[sim_df["station_type"] == "LOW_COST", "sensor_id"].iloc[0])
    else:
        sid = int(sim_df["sensor_id"].iloc[0])

    target_slice = sim_df.loc[sim_df["sensor_id"].astype(int) == sid].sort_values("timestamp_utc")
    if start_idx < 0 or start_idx >= len(target_slice):
        raise ValueError(f"start_idx ({start_idx}) out of bounds for sensor {sid} (len={len(target_slice)}).")

    end_idx = min(len(target_slice), start_idx + int(duration_hours))
    target_indices = target_slice.index[start_idx:end_idx]
    sim_df.loc[target_indices, "is_simulated_fault"] = True

    fault_upper = fault_type.upper()
    if fault_upper == "FLATLINE":
        const_val = float(magnitude) if magnitude is not None else float(sim_df.loc[target_indices[0], "pm25_raw"])
        sim_df.loc[target_indices, "pm25_raw"] = const_val
    elif fault_upper == "SPIKE":
        delta = float(magnitude) if magnitude is not None else 350.0
        base_vals = sim_df.loc[target_indices, "pm25_raw"].fillna(0.0).astype("float64")
        sim_df.loc[target_indices, "pm25_raw"] = base_vals + delta
    elif fault_upper == "DRIFT":
        delta = float(magnitude) if magnitude is not None else 45.0
        base_vals = sim_df.loc[target_indices, "pm25_raw"].fillna(0.0).astype("float64")
        sim_df.loc[target_indices, "pm25_raw"] = base_vals + delta
    else:
        raise ValueError(f"Unsupported fault_type: {fault_type}. Expected FLATLINE, SPIKE, or DRIFT.")

    min_pm = float(cfg["quality_control"]["min_valid_pm25"])
    max_pm = float(cfg["quality_control"]["max_valid_pm25"])
    sim_df["is_pm25_out_of_range"] = sim_df["pm25_raw"].notna() & (
        (sim_df["pm25_raw"] < min_pm) | (sim_df["pm25_raw"] > max_pm)
    )

    diagnosed = SensorFaultEngine(cfg).diagnose_dataframe(sim_df)
    expected_map = {
        "FLATLINE": SensorStatus.FAULT_FLATLINE.value,
        "SPIKE": SensorStatus.FAULT_SPIKE.value,
        "DRIFT": SensorStatus.SUSPECT_DRIFT.value,
    }
    expected_status = expected_map[fault_upper]

    injected_statuses = diagnosed.loc[target_indices, "sensor_status"].to_numpy()
    detected_mask = injected_statuses == expected_status
    detected = bool(detected_mask.any())
    first_offset = int(np.argmax(detected_mask)) if detected else None

    return {
        "fault_type": fault_upper,
        "expected_status": expected_status,
        "target_sensor_id": sid,
        "injected_hours": int(len(target_indices)),
        "detected": detected,
        "detected_hours_count": int(detected_mask.sum()),
        "first_detected_offset_hours": first_offset,
        "status": "PASS" if detected else "FAIL",
        "simulated_df": diagnosed,
    }


def simulate_station_blackout(
    gold_df: pd.DataFrame,
    target_sensor_id: int,
    track_b_model: ConformalQuantileCalibrator,
    config: dict[str, Any] | str | Path = "config.yaml",
    days: int = 7,
) -> dict[str, Any]:
    """Simulate turning off one active REFERENCE station and measure uncertainty growth & revival priority."""
    cfg = _resolve_config(config)
    placement_cfg = cfg["decision_engine"]["placement"]
    feat_cfg = cfg["features"]

    active_ids = [int(s) for s in placement_cfg["active_reference_sensor_ids"]]
    target_sid = int(target_sensor_id)
    remaining_ids = [s for s in active_ids if s != target_sid]
    if not remaining_ids:
        raise ValueError("At least one other active reference station must remain after blackout.")

    work = gold_df.copy()
    work["timestamp_utc"] = _to_utc_ns(work["timestamp_utc"])
    target_cohort = str(cfg["calibration"]["target_cohort"])
    if "cohort" in work.columns and (work["cohort"] == target_cohort).any():
        work = work.loc[work["cohort"] == target_cohort].copy()

    max_ts = work["timestamp_utc"].max()
    recent = work.loc[work["timestamp_utc"] > max_ts - pd.Timedelta(days=int(days))].copy()
    target_meta = work.loc[work["sensor_id"].astype(int) == target_sid].head(1)
    if target_meta.empty:
        raise ValueError(f"target_sensor_id {target_sid} not found in Gold data.")

    lat_t = float(target_meta["lat"].iloc[0])
    lon_t = float(target_meta["lon"].iloc[0])
    name_t = str(target_meta["station_name"].iloc[0]) if "station_name" in target_meta.columns else str(target_sid)

    stations_df = pd.read_parquet(cfg["paths"]["stations_audit_parquet"])
    # Temporarily align lookback window to `days` for blackout scoring
    cfg_sim = {**cfg, "decision_engine": {**cfg["decision_engine"], "placement": {**placement_cfg, "lookback_days": int(days)}}}

    env_df, rem_coords, rem_pivot = _prepare_placement_context(
        gold_df=recent,
        active_sensor_ids=remaining_ids,
        stations_df=stations_df,
        config=cfg_sim,
    )
    blackout_width, blackout_q50, nearest_rem_km, _ = _score_candidate_location(
        cand_lat=lat_t,
        cand_lon=lon_t,
        env_df=env_df,
        current_coords=rem_coords,
        current_ref_pivot=rem_pivot,
        track_b_model=track_b_model,
        idw_offset_km=float(feat_cfg["idw_distance_offset_km"]),
        idw_power=float(feat_cfg["idw_power"]),
    )

    top_k = int(placement_cfg["top_k"])
    revival_ranked = rank_optimal_station_locations(
        stations_df=stations_df,
        candidate_grid_df=None,
        config_path=cfg_sim,
        gold_df=recent,
        track_b_model=track_b_model,
        top_k=top_k,
        active_sensor_ids=remaining_ids,
        mode="revival",
    )
    assert isinstance(revival_ranked, pd.DataFrame)
    match = revival_ranked.loc[revival_ranked["candidate_id"].astype(int) == target_sid]
    greedy_rank = int(match["rank"].iloc[0]) if not match.empty else None

    # Compute pure iteration-1 priority rank across all inactive stations in one batch call
    districts = list(placement_cfg["district_candidates"])
    revival_pool = _build_revival_candidates(stations_df, set(remaining_ids), districts)
    iter1_scored = _score_candidates_batch(
        remaining=revival_pool,
        env_df=env_df,
        current_coords=rem_coords,
        current_ref_pivot=rem_pivot,
        track_b_model=track_b_model,
        idw_offset_km=float(feat_cfg["idw_distance_offset_km"]),
        idw_power=float(feat_cfg["idw_power"]),
    )
    w_u = float(placement_cfg["uncertainty_weight"])
    w_p = float(placement_cfg["population_weight"])
    total_w = w_u + w_p
    w_u, w_p = (w_u / total_w, w_p / total_w) if total_w > 0 else (0.6, 0.4)
    widths = np.array([r["mean_uncertainty_width"] for r in iter1_scored], dtype="float64")
    u_min, u_max = float(np.min(widths)), float(np.max(widths))
    norm_u = (widths - u_min) / (u_max - u_min) if (u_max - u_min) > 1e-9 else np.ones_like(widths)
    for i, rec in enumerate(iter1_scored):
        rec["iter1_priority"] = w_u * float(norm_u[i]) + w_p * float(rec["population_density_score"])
    iter1_sorted = sorted(iter1_scored, key=lambda r: r["iter1_priority"], reverse=True)
    initial_rank = next(
        (idx + 1 for idx, rec in enumerate(iter1_sorted) if int(rec["candidate_id"]) == target_sid),
        None,
    )

    return {
        "target_sensor_id": target_sid,
        "station_name": name_t,
        "lat": lat_t,
        "lon": lon_t,
        "window_days": int(days),
        "remaining_active_count": len(remaining_ids),
        "nearest_remaining_ref_km": round(nearest_rem_km, 3),
        "blackout_mean_width_ugm3": round(blackout_width, 3),
        "blackout_mean_q50_ugm3": round(blackout_q50, 2),
        "revival_rank_after_blackout": greedy_rank if greedy_rank is not None else initial_rank,
        "initial_priority_rank": initial_rank,
        "greedy_plan_rank": greedy_rank,
        "revival_top5_preview": revival_ranked.head(5),
    }


def simulate_degraded_api_mode(
    row_df: pd.DataFrame,
    track_a_model: ConformalQuantileCalibrator,
    missing_mode: Literal["weather_outage", "cams_outage", "both_outage"] = "weather_outage",
    config: dict[str, Any] | str | Path = "config.yaml",
) -> dict[str, Any]:
    """Verify non-crashing DEGRADED_MODE inference with widened intervals when external APIs fail."""
    if row_df.empty:
        raise ValueError("row_df must be non-empty.")

    cfg = _resolve_config(config)
    safety_mult = float(cfg["decision_engine"]["degraded_safety_multiplier"])
    extra_margin = float(cfg["decision_engine"]["degraded_min_extra_margin_ugm3"])

    weather_group = {
        *list(cfg["apis"]["open_meteo_hourly_variables"]),
        "dew_point_depression",
        "is_high_humidity",
        "hygroscopic_factor",
        "pm25_x_rh",
        "pm25_x_hygro",
        "wind_u",
        "wind_v",
        "rh_delta_1h",
        "rh_delta_3h",
        "temp_delta_3h",
    }
    cams_group = {
        "cams_pm2_5",
        "cams_pm10",
        "cams_dust",
        "cams_aerosol_optical_depth",
        "cams_pm_ratio",
        "pm25_minus_cams",
    }

    if missing_mode == "weather_outage":
        drop_cols = weather_group
    elif missing_mode == "cams_outage":
        drop_cols = cams_group
    elif missing_mode == "both_outage":
        drop_cols = weather_group | cams_group
    else:
        raise ValueError(f"Invalid missing_mode: {missing_mode}")

    normal_preds = track_a_model.predict_intervals(row_df)

    degraded_df = row_df.copy()
    for col in drop_cols:
        if col in degraded_df.columns:
            degraded_df[col] = np.nan

    deg_raw = track_a_model.predict_intervals(degraded_df)
    deg_q50 = deg_raw["q50"].to_numpy(dtype="float64")
    norm_width = normal_preds["interval_width"].to_numpy(dtype="float64")
    deg_half_lo = np.maximum(0.0, deg_q50 - deg_raw["q10"].to_numpy(dtype="float64"))
    deg_half_hi = np.maximum(0.0, deg_raw["q90"].to_numpy(dtype="float64") - deg_q50)

    # Guarantee safety margin exceeds normal width without inventing fake sensor data
    target_min_width = norm_width * safety_mult + extra_margin
    cur_width = deg_half_lo + deg_half_hi
    scale = np.where(cur_width > 1e-6, np.maximum(safety_mult, target_min_width / np.maximum(cur_width, 1e-6)), 1.0)

    safe_lo = np.maximum(0.0, deg_q50 - np.maximum(deg_half_lo * scale, target_min_width / 2.0))
    safe_hi = deg_q50 + np.maximum(deg_half_hi * scale, target_min_width / 2.0)

    degraded_preds = pd.DataFrame(
        {
            "q10": safe_lo,
            "q50": deg_q50,
            "q90": safe_hi,
            "interval_width": safe_hi - safe_lo,
        },
        index=row_df.index,
    )

    return {
        "status": "DEGRADED_MODE",
        "missing_mode": missing_mode,
        "crashed": False,
        "synthetic_fallback_used": False,
        "normal_mean_q50": round(float(normal_preds["q50"].mean()), 3),
        "normal_mean_width": round(float(normal_preds["interval_width"].mean()), 3),
        "degraded_mean_q50": round(float(degraded_preds["q50"].mean()), 3),
        "degraded_mean_width": round(float(degraded_preds["interval_width"].mean()), 3),
        "predictions_df": degraded_preds,
    }


def run_scale_latency_benchmark(
    track_a_model: ConformalQuantileCalibrator,
    track_b_model: ConformalQuantileCalibrator,
    gold_df: pd.DataFrame,
    n_rows: int = 4800,
) -> dict[str, Any]:
    """Measure real batch inference latency (ms) on ``n_rows`` for Track A and Track B models."""
    track_a_slice = gold_df.loc[gold_df["sensor_id"] == 14581375].copy()
    if track_a_slice.empty:
        track_a_slice = gold_df.copy()

    track_b_slice = gold_df.loc[
        (gold_df["station_type"] == "REFERENCE") & gold_df["ref_idw_pm25"].notna()
    ].copy()
    if track_b_slice.empty:
        track_b_slice = gold_df.copy()

    latency_a = track_a_model.measure_inference_latency_ms(track_a_slice, batch_size=n_rows)
    latency_b = track_b_model.measure_inference_latency_ms(track_b_slice, batch_size=n_rows)

    return {
        "n_rows": int(n_rows),
        "track_a_latency_ms": latency_a,
        "track_b_latency_ms": latency_b,
    }
