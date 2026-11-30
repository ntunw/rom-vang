"""Decision engine for greedy uncertainty-reducing station placement, adaptive duty-cycling, and ROI."""

import json
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd

from src import load_config
from src.calibration import ConformalQuantileCalibrator
from src.ingest import haversine_km


def _resolve_config(config: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Load YAML config from path or return dictionary directly."""
    if isinstance(config, dict):
        return config
    return load_config(config)


def _to_utc_ns(values: Any) -> pd.Series:
    """Normalize timestamps strictly to datetime64[ns, UTC]."""
    return pd.to_datetime(values, utc=True).astype("datetime64[ns, UTC]")


def _nearest_district_pop_score(
    lat: float,
    lon: float,
    districts: list[dict[str, Any]],
) -> tuple[str, float]:
    """Map coordinates to the nearest Hanoi district's normalized population density score."""
    if not districts:
        return "Hanoi", 0.5
    best_name = str(districts[0]["name"])
    best_pop = float(districts[0]["population_density_score"])
    best_dist = float("inf")
    for d in districts:
        dist = haversine_km(lat, lon, float(d["lat"]), float(d["lon"]))
        if dist < best_dist:
            best_dist = dist
            best_name = str(d["name"])
            best_pop = float(d["population_density_score"])
    return best_name, best_pop


def _build_revival_candidates(
    stations_df: pd.DataFrame,
    active_sensor_ids: set[int],
    districts: list[dict[str, Any]],
) -> pd.DataFrame:
    """Build deduplicated candidate DataFrame of inactive historical REFERENCE stations."""
    ref_df = stations_df.copy()
    if "is_mobile" in ref_df.columns:
        ref_df = ref_df.loc[~ref_df["is_mobile"].astype(bool)].copy()
    if "station_type" in ref_df.columns:
        ref_df = ref_df.loc[ref_df["station_type"] == "REFERENCE"].copy()

    ref_df = ref_df.loc[~ref_df["sensor_id"].astype(int).isin(active_sensor_ids)].copy()
    if ref_df.empty:
        return pd.DataFrame(
            columns=["candidate_id", "name", "lat", "lon", "population_density_score", "last_utc"]
        )

    ref_df["last_utc_dt"] = pd.to_datetime(ref_df["last_utc"], utc=True, errors="coerce")
    ref_df["coord_key"] = (
        ref_df["lat"].round(3).astype(str) + "_" + ref_df["lon"].round(3).astype(str)
    )
    ref_df = (
        ref_df.sort_values("last_utc_dt", ascending=False, na_position="last")
        .drop_duplicates(subset=["coord_key"], keep="first")
        .reset_index(drop=True)
    )

    pop_scores = [
        _nearest_district_pop_score(float(r["lat"]), float(r["lon"]), districts)[1]
        for _, r in ref_df.iterrows()
    ]
    return pd.DataFrame(
        {
            "candidate_id": ref_df["sensor_id"].astype(int),
            "name": ref_df["name"].astype(str),
            "lat": ref_df["lat"].astype("float64"),
            "lon": ref_df["lon"].astype("float64"),
            "population_density_score": np.asarray(pop_scores, dtype="float64"),
            "last_utc": ref_df["last_utc"].astype(str),
        }
    )


def _build_expansion_candidates(districts: list[dict[str, Any]]) -> pd.DataFrame:
    """Build candidate DataFrame from Hanoi land-based district centers in config.yaml."""
    rows = [
        {
            "candidate_id": f"district_{idx + 1}",
            "name": str(d["name"]),
            "lat": float(d["lat"]),
            "lon": float(d["lon"]),
            "population_density_score": float(d["population_density_score"]),
            "last_utc": None,
        }
        for idx, d in enumerate(districts)
    ]
    return pd.DataFrame(rows)


def _prepare_placement_context(
    gold_df: pd.DataFrame,
    active_sensor_ids: list[int],
    stations_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[int | str, tuple[float, float]], pd.DataFrame]:
    """Extract last N days of real meteorology/CAMS and active reference station series."""
    placement_cfg = config["decision_engine"]["placement"]
    lookback_days = int(placement_cfg["lookback_days"])
    target_cohort = str(config["calibration"]["target_cohort"])

    work = gold_df.copy()
    work["timestamp_utc"] = _to_utc_ns(work["timestamp_utc"])
    if "cohort" in work.columns and (work["cohort"] == target_cohort).any():
        work = work.loc[work["cohort"] == target_cohort].copy()

    max_ts = work["timestamp_utc"].max()
    cutoff_ts = max_ts - pd.Timedelta(days=lookback_days)
    recent = work.loc[work["timestamp_utc"] > cutoff_ts].copy()
    if recent.empty:
        recent = work.copy()

    active_set = {int(s) for s in active_sensor_ids}
    active_mask = recent["sensor_id"].astype(int).isin(active_set)
    if "sensor_status" in recent.columns:
        active_ref = recent.loc[
            active_mask & (recent["sensor_status"] == "HEALTHY") & recent["pm25_raw"].notna()
        ].copy()
    else:
        active_ref = recent.loc[active_mask & recent["pm25_raw"].notna()].copy()

    if active_ref.empty:
        raise ValueError("No valid HEALTHY active reference observations found in lookback window.")

    ref_pivot = (
        active_ref.drop_duplicates(subset=["timestamp_utc", "sensor_id"], keep="first")
        .pivot(index="timestamp_utc", columns="sensor_id", values="pm25_raw")
        .sort_index()
    )

    env_cols = [
        "timestamp_utc",
        "cams_pm2_5",
        "cams_pm10",
        "cams_dust",
        "cams_aerosol_optical_depth",
        "cams_pm_ratio",
        "temperature_2m",
        "relative_humidity_2m",
        "dew_point_2m",
        "dew_point_depression",
        "is_high_humidity",
        "hygroscopic_factor",
        "surface_pressure",
        "precipitation",
        "wind_u",
        "wind_v",
        "rh_delta_1h",
        "rh_delta_3h",
        "temp_delta_3h",
        "hour_sin",
        "hour_cos",
        "doy_sin",
        "doy_cos",
        "is_weekend",
    ]
    avail_env_cols = [c for c in env_cols if c in recent.columns]
    env_df = (
        recent.loc[recent["timestamp_utc"].isin(ref_pivot.index), avail_env_cols]
        .drop_duplicates(subset=["timestamp_utc"], keep="first")
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )
    ref_pivot = ref_pivot.reindex(env_df["timestamp_utc"])

    active_coords: dict[int | str, tuple[float, float]] = {}
    coord_sources = pd.concat(
        [
            active_ref.loc[:, ["sensor_id", "lat", "lon"]].drop_duplicates("sensor_id"),
            stations_df.loc[:, ["sensor_id", "lat", "lon"]].drop_duplicates("sensor_id"),
        ],
        ignore_index=True,
    ).drop_duplicates("sensor_id", keep="first")

    for sid in active_sensor_ids:
        row = coord_sources.loc[coord_sources["sensor_id"].astype(int) == int(sid)]
        if not row.empty:
            active_coords[int(sid)] = (float(row["lat"].iloc[0]), float(row["lon"].iloc[0]))

    return env_df, active_coords, ref_pivot


def _prepare_candidate_features(
    cand_lat: float,
    cand_lon: float,
    env_df: pd.DataFrame,
    current_coords: dict[int | str, tuple[float, float]],
    current_ref_pivot: pd.DataFrame,
    idw_offset_km: float,
    idw_power: float,
) -> tuple[pd.DataFrame, float, np.ndarray]:
    """Compute neighbor spatial features for one candidate across env_df without running model yet."""
    neighbor_ids = [nid for nid in current_coords.keys() if nid in current_ref_pivot.columns]
    dists = np.array(
        [
            haversine_km(cand_lat, cand_lon, current_coords[nid][0], current_coords[nid][1])
            for nid in neighbor_ids
        ],
        dtype="float64",
    )
    weights = 1.0 / np.power(dists + idw_offset_km, idw_power)

    mat = current_ref_pivot[neighbor_ids].to_numpy(dtype="float64")
    valid_mask = ~np.isnan(mat)
    counts = valid_mask.sum(axis=1).astype("int64")
    has_one = counts >= 1

    idw_vals = np.full(len(env_df), np.nan, dtype="float64")
    nearest_pm = np.full(len(env_df), np.nan, dtype="float64")
    nearest_dist = np.full(len(env_df), np.nan, dtype="float64")
    neigh_std = np.full(len(env_df), np.nan, dtype="float64")

    if has_one.any():
        mat_1 = mat[has_one]
        vm_1 = valid_mask[has_one]
        w_mat = np.where(vm_1, weights[None, :], 0.0)
        idw_vals[has_one] = np.sum(np.where(vm_1, mat_1 * w_mat, 0.0), axis=1) / np.sum(
            w_mat, axis=1
        )
        d_mat = np.where(vm_1, dists[None, :], np.inf)
        nearest_idx = np.argmin(d_mat, axis=1)
        row_ar = np.arange(len(mat_1))
        nearest_dist[has_one] = d_mat[row_ar, nearest_idx]
        nearest_pm[has_one] = mat_1[row_ar, nearest_idx]

    has_two = counts >= 2
    if has_two.any():
        neigh_std[has_two] = np.nanstd(mat[has_two], axis=1, ddof=1)

    cand_df = env_df.loc[has_one].copy()
    cand_df["lat"] = cand_lat
    cand_df["lon"] = cand_lon
    cand_df["ref_idw_pm25"] = idw_vals[has_one]
    cand_df["ref_nearest_pm25"] = nearest_pm[has_one]
    cand_df["ref_nearest_dist_km"] = nearest_dist[has_one]
    cand_df["active_ref_neighbors_count"] = counts[has_one]
    cand_df["ref_neighbors_std"] = neigh_std[has_one]

    min_static_dist = float(np.min(dists)) if len(dists) > 0 else 0.0
    return cand_df, min_static_dist, has_one


def _score_candidate_location(
    cand_lat: float,
    cand_lon: float,
    env_df: pd.DataFrame,
    current_coords: dict[int | str, tuple[float, float]],
    current_ref_pivot: pd.DataFrame,
    track_b_model: ConformalQuantileCalibrator,
    idw_offset_km: float,
    idw_power: float,
) -> tuple[float, float, float, np.ndarray]:
    """Compute Track B uncertainty (mean q90-q10) for a candidate location over env_df."""
    cand_df, min_static_dist, has_one = _prepare_candidate_features(
        cand_lat=cand_lat,
        cand_lon=cand_lon,
        env_df=env_df,
        current_coords=current_coords,
        current_ref_pivot=current_ref_pivot,
        idw_offset_km=idw_offset_km,
        idw_power=idw_power,
    )
    preds = track_b_model.predict_intervals(cand_df)
    mean_width = float(preds["interval_width"].mean())
    mean_q50 = float(preds["q50"].mean())

    full_q50 = np.full(len(env_df), np.nan, dtype="float64")
    full_q50[has_one] = preds["q50"].to_numpy(dtype="float64")
    return mean_width, mean_q50, min_static_dist, full_q50


def _score_candidates_batch(
    remaining: pd.DataFrame,
    env_df: pd.DataFrame,
    current_coords: dict[int | str, tuple[float, float]],
    current_ref_pivot: pd.DataFrame,
    track_b_model: ConformalQuantileCalibrator,
    idw_offset_km: float,
    idw_power: float,
) -> list[dict[str, Any]]:
    """Batch-predict all remaining candidates in a single model call for sub-second latency."""
    cand_frames: list[pd.DataFrame] = []
    meta_records: list[dict[str, Any]] = []
    for idx_row, cand in remaining.iterrows():
        cand_df, nearest_km, has_one = _prepare_candidate_features(
            cand_lat=float(cand["lat"]),
            cand_lon=float(cand["lon"]),
            env_df=env_df,
            current_coords=current_coords,
            current_ref_pivot=current_ref_pivot,
            idw_offset_km=idw_offset_km,
            idw_power=idw_power,
        )
        cand_df["_cand_pos"] = idx_row
        cand_frames.append(cand_df)
        meta_records.append(
            {
                "_row_idx": idx_row,
                "candidate_id": cand["candidate_id"],
                "name": str(cand["name"]),
                "lat": float(cand["lat"]),
                "lon": float(cand["lon"]),
                "nearest_active_km": nearest_km,
                "population_density_score": float(cand["population_density_score"]),
                "last_utc": cand.get("last_utc"),
                "_has_one": has_one,
            }
        )

    batch_df = pd.concat(cand_frames, ignore_index=True)
    preds = track_b_model.predict_intervals(batch_df)
    preds["_cand_pos"] = batch_df["_cand_pos"].to_numpy()

    scored: list[dict[str, Any]] = []
    for rec in meta_records:
        sub = preds.loc[preds["_cand_pos"] == rec["_row_idx"]]
        full_q50 = np.full(len(env_df), np.nan, dtype="float64")
        full_q50[rec["_has_one"]] = sub["q50"].to_numpy(dtype="float64")
        scored.append(
            {
                "_row_idx": rec["_row_idx"],
                "candidate_id": rec["candidate_id"],
                "name": rec["name"],
                "lat": rec["lat"],
                "lon": rec["lon"],
                "mean_uncertainty_width": float(sub["interval_width"].mean()),
                "mean_q50_pm25": float(sub["q50"].mean()),
                "nearest_active_km": rec["nearest_active_km"],
                "population_density_score": rec["population_density_score"],
                "last_utc": rec["last_utc"],
                "_pred_q50_series": full_q50,
            }
        )
    return scored


def _greedy_select_candidates(
    candidates_df: pd.DataFrame,
    env_df: pd.DataFrame,
    active_coords: dict[int | str, tuple[float, float]],
    ref_pivot: pd.DataFrame,
    track_b_model: ConformalQuantileCalibrator,
    uncertainty_weight: float,
    population_weight: float,
    min_spacing_km: float,
    top_k: int,
    idw_offset_km: float,
    idw_power: float,
    enforce_active_spacing: bool = False,
) -> pd.DataFrame:
    """Iteratively select Top-K station locations via Greedy Uncertainty Reduction with spacing."""
    if candidates_df.empty or top_k <= 0:
        return pd.DataFrame()

    total_w = uncertainty_weight + population_weight
    w_u = uncertainty_weight / total_w if total_w > 0 else 0.6
    w_p = population_weight / total_w if total_w > 0 else 0.4

    current_coords = dict(active_coords)
    current_pivot = ref_pivot.copy()

    remaining = candidates_df.copy().reset_index(drop=True)
    if enforce_active_spacing and current_coords:
        active_eligible_mask = [
            min(
                haversine_km(float(cand["lat"]), float(cand["lon"]), c_lat, c_lon)
                for c_lat, c_lon in current_coords.values()
            )
            >= min_spacing_km
            for _, cand in remaining.iterrows()
        ]
        remaining = remaining.loc[active_eligible_mask].reset_index(drop=True)

    selected_rows: list[dict[str, Any]] = []
    fixed_u_min: float | None = None
    fixed_u_max: float | None = None

    for rank_idx in range(1, top_k + 1):
        # Enforce min_spacing_km from all previously selected proposals (and current_coords if active spacing on)
        if selected_rows:
            spacing_refs = (
                list(current_coords.values())
                if enforce_active_spacing
                else [(s["lat"], s["lon"]) for s in selected_rows]
            )
            eligible_mask = [
                min(
                    haversine_km(float(cand["lat"]), float(cand["lon"]), ref_lat, ref_lon)
                    for ref_lat, ref_lon in spacing_refs
                )
                >= min_spacing_km
                for _, cand in remaining.iterrows()
            ]
            remaining = remaining.loc[eligible_mask].reset_index(drop=True)

        if remaining.empty:
            break

        scored = _score_candidates_batch(
            remaining=remaining,
            env_df=env_df,
            current_coords=current_coords,
            current_ref_pivot=current_pivot,
            track_b_model=track_b_model,
            idw_offset_km=idw_offset_km,
            idw_power=idw_power,
        )

        widths = np.array([r["mean_uncertainty_width"] for r in scored], dtype="float64")
        if fixed_u_min is None or fixed_u_max is None:
            fixed_u_min = float(np.min(widths))
            fixed_u_max = float(np.max(widths))

        if fixed_u_max - fixed_u_min > 1e-9:
            norm_unc = np.clip((widths - fixed_u_min) / (fixed_u_max - fixed_u_min), 0.0, 1.0)
        else:
            norm_unc = np.ones_like(widths)

        pops = np.array([r["population_density_score"] for r in scored], dtype="float64")
        for i, rec in enumerate(scored):
            rec["norm_uncertainty"] = round(float(norm_unc[i]), 4)
            rec["priority_score"] = round(float(w_u * norm_unc[i] + w_p * pops[i]), 4)

        best = max(scored, key=lambda r: r["priority_score"])
        virtual_key = f"selected_{rank_idx}_{best['candidate_id']}"
        current_coords[virtual_key] = (best["lat"], best["lon"])
        current_pivot[virtual_key] = best["_pred_q50_series"]

        selected_rows.append(
            {
                "rank": rank_idx,
                "candidate_id": best["candidate_id"],
                "name": best["name"],
                "lat": round(best["lat"], 6),
                "lon": round(best["lon"], 6),
                "nearest_active_km": round(best["nearest_active_km"], 3),
                "mean_uncertainty_width": round(best["mean_uncertainty_width"], 3),
                "mean_q50_pm25": round(best["mean_q50_pm25"], 2),
                "population_density_score": round(best["population_density_score"], 2),
                "norm_uncertainty": best["norm_uncertainty"],
                "priority_score": best["priority_score"],
                "last_utc": best["last_utc"],
            }
        )

        remaining = remaining.drop(index=best["_row_idx"]).reset_index(drop=True)

    return pd.DataFrame(selected_rows)


def rank_optimal_station_locations(
    stations_df: pd.DataFrame | None = None,
    candidate_grid_df: pd.DataFrame | None = None,
    config_path: dict[str, Any] | str | Path = "config.yaml",
    *,
    gold_df: pd.DataFrame | None = None,
    track_b_model: ConformalQuantileCalibrator | None = None,
    uncertainty_weight: float | None = None,
    population_weight: float | None = None,
    top_k: int | None = None,
    active_sensor_ids: list[int] | None = None,
    mode: Literal["revival", "expansion", "both"] = "both",
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """Rank optimal station locations using Greedy Iterative Uncertainty Reduction.

    Supports both Revival Plan (historical offline REFERENCE stations) and Expansion
    Plan (Hanoi land-based district centers) or a custom ``candidate_grid_df``.
    """
    cfg = _resolve_config(config_path)
    paths_cfg = cfg["paths"]
    placement_cfg = cfg["decision_engine"]["placement"]
    feat_cfg = cfg["features"]

    if stations_df is None:
        stations_df = pd.read_parquet(paths_cfg["stations_audit_parquet"])
    if gold_df is None:
        gold_df = pd.read_parquet(paths_cfg["features_gold_parquet"])
    if track_b_model is None:
        track_b_model = joblib.load(paths_cfg["track_b_model_joblib"])

    w_u = (
        float(uncertainty_weight)
        if uncertainty_weight is not None
        else float(placement_cfg["uncertainty_weight"])
    )
    w_p = (
        float(population_weight)
        if population_weight is not None
        else float(placement_cfg["population_weight"])
    )
    k = int(top_k) if top_k is not None else int(placement_cfg["top_k"])
    min_spacing_km = float(placement_cfg["min_spacing_km"])
    active_ids = (
        [int(s) for s in active_sensor_ids]
        if active_sensor_ids is not None
        else [int(s) for s in placement_cfg["active_reference_sensor_ids"]]
    )
    idw_offset_km = float(feat_cfg["idw_distance_offset_km"])
    idw_power = float(feat_cfg["idw_power"])
    districts = list(placement_cfg["district_candidates"])

    env_df, active_coords, ref_pivot = _prepare_placement_context(
        gold_df=gold_df,
        active_sensor_ids=active_ids,
        stations_df=stations_df,
        config=cfg,
    )

    if candidate_grid_df is not None:
        custom_df = candidate_grid_df.copy()
        if "candidate_id" not in custom_df.columns:
            custom_df["candidate_id"] = [f"cand_{i}" for i in range(len(custom_df))]
        if "population_density_score" not in custom_df.columns:
            custom_df["population_density_score"] = [
                _nearest_district_pop_score(float(r["lat"]), float(r["lon"]), districts)[1]
                for _, r in custom_df.iterrows()
            ]
        return _greedy_select_candidates(
            candidates_df=custom_df,
            env_df=env_df,
            active_coords=active_coords,
            ref_pivot=ref_pivot,
            track_b_model=track_b_model,
            uncertainty_weight=w_u,
            population_weight=w_p,
            min_spacing_km=min_spacing_km,
            top_k=k,
            idw_offset_km=idw_offset_km,
            idw_power=idw_power,
        )

    results: dict[str, pd.DataFrame] = {}
    if mode in ("revival", "both"):
        revival_cands = _build_revival_candidates(stations_df, set(active_ids), districts)
        results["revival"] = _greedy_select_candidates(
            candidates_df=revival_cands,
            env_df=env_df,
            active_coords=active_coords,
            ref_pivot=ref_pivot,
            track_b_model=track_b_model,
            uncertainty_weight=w_u,
            population_weight=w_p,
            min_spacing_km=min_spacing_km,
            top_k=k,
            idw_offset_km=idw_offset_km,
            idw_power=idw_power,
        )

    if mode in ("expansion", "both"):
        expansion_cands = _build_expansion_candidates(districts)
        results["expansion"] = _greedy_select_candidates(
            candidates_df=expansion_cands,
            env_df=env_df,
            active_coords=active_coords,
            ref_pivot=ref_pivot,
            track_b_model=track_b_model,
            uncertainty_weight=w_u,
            population_weight=w_p,
            min_spacing_km=min_spacing_km,
            top_k=k,
            idw_offset_km=idw_offset_km,
            idw_power=idw_power,
            enforce_active_spacing=True,
        )

    if mode == "both":
        return results
    return results[mode]


def _summarize_duty_slice(
    df_slice: pd.DataFrame,
    high_rh_threshold: float,
    low_dew_c: float,
    safety_pm25: float,
    baseline_lifespan_months: float,
) -> dict[str, Any]:
    """Compute safety and OPEX/lifespan summary statistics on a duty-cycled DataFrame slice."""
    n_total = len(df_slice)
    if n_total == 0:
        return {
            "total_valid_hours": 0,
            "reduced_duty_hours": 0,
            "reduced_duty_pct": 0.0,
            "humid_condensation_hours": 0,
            "humid_laser_hours_saved_pct": 0.0,
            "overall_laser_hours_saved_pct": 0.0,
            "mean_duty_ratio": 1.0,
            "baseline_lifespan_months": baseline_lifespan_months,
            "extended_lifespan_months": baseline_lifespan_months,
            "lifespan_extension_months": 0.0,
            "high_pm25_hours_count": 0,
            "high_pm25_full_duty_pct": 100.0,
        }

    reduced_mask = df_slice["duty_ratio"] < 0.999
    humid_mask = (df_slice["relative_humidity_2m"] >= high_rh_threshold) | (
        df_slice["dew_point_depression"] <= low_dew_c
    )
    high_pm_mask = df_slice["pm25_raw"] >= safety_pm25

    mean_duty = float(df_slice["duty_ratio"].mean())
    humid_saved_pct = (
        float((1.0 - df_slice.loc[humid_mask, "duty_ratio"].mean()) * 100.0)
        if humid_mask.any()
        else 0.0
    )
    overall_saved_pct = float((1.0 - mean_duty) * 100.0)
    extended_months = baseline_lifespan_months / mean_duty if mean_duty > 0 else baseline_lifespan_months
    high_pm_full_pct = (
        float((df_slice.loc[high_pm_mask, "duty_ratio"] == 1.0).mean() * 100.0)
        if high_pm_mask.any()
        else 100.0
    )

    return {
        "total_valid_hours": int(n_total),
        "reduced_duty_hours": int(reduced_mask.sum()),
        "reduced_duty_pct": round(float(reduced_mask.mean() * 100.0), 2),
        "humid_condensation_hours": int(humid_mask.sum()),
        "humid_laser_hours_saved_pct": round(humid_saved_pct, 2),
        "overall_laser_hours_saved_pct": round(overall_saved_pct, 2),
        "mean_duty_ratio": round(mean_duty, 4),
        "baseline_lifespan_months": round(baseline_lifespan_months, 2),
        "extended_lifespan_months": round(extended_months, 2),
        "lifespan_extension_months": round(extended_months - baseline_lifespan_months, 2),
        "high_pm25_hours_count": int(high_pm_mask.sum()),
        "high_pm25_full_duty_pct": round(high_pm_full_pct, 2),
    }


def compute_adaptive_duty_cycle(
    gold_df: pd.DataFrame,
    config: dict[str, Any] | str | Path = "config.yaml",
    sensor_id: int | None = None,
) -> dict[str, Any]:
    """Simulate physical-safety Adaptive Duty-Cycling on hourly Hanoi observations.

    Reduces fan/laser duty cycle to ``reduced_duty_ratio`` (default 0.35 = 21 min/hr)
    ONLY when ALL three safety conditions hold simultaneously:
        1. Condensation risk: ``relative_humidity_2m >= 85%`` OR ``dew_point_depression <= 2.0 C``
        2. Low PM2.5 volatility: causal ``pm25_roll_std_3h <= 8.0``
        3. Health safety override: ``pm25_raw < 75.0`` (high-pollution peaks stay at 100% duty)
    """
    cfg = _resolve_config(config)
    dc_cfg = cfg["decision_engine"]["duty_cycling"]
    target_cohort = str(cfg["calibration"]["target_cohort"])
    dragon_sid = int(cfg["calibration"]["target_sensor_id"])

    high_rh = float(dc_cfg["high_rh_threshold"])
    low_dew = float(dc_cfg["low_dew_depression_c"])
    low_vol = float(dc_cfg["low_volatility_std_3h"])
    safety_pm25 = float(dc_cfg["high_pm25_safety_override"])
    reduced_ratio = float(dc_cfg["reduced_duty_ratio"])
    baseline_months = float(dc_cfg["baseline_laser_lifespan_months"])

    work = gold_df.copy()
    work["timestamp_utc"] = _to_utc_ns(work["timestamp_utc"])
    if "cohort" in work.columns and (work["cohort"] == target_cohort).any():
        work = work.loc[work["cohort"] == target_cohort].copy()
    if "is_valid_hardware" in work.columns:
        work = work.loc[work["is_valid_hardware"].astype(bool)].copy()
    work = work.loc[work["pm25_raw"].notna()].copy()

    if "cohort" not in work.columns:
        work["cohort"] = "default"
    if "dew_point_depression" not in work.columns:
        work["dew_point_depression"] = work["temperature_2m"] - work["dew_point_2m"]

    work = work.sort_values(["cohort", "sensor_id", "timestamp_utc"]).reset_index(drop=True)
    work["pm25_roll_std_3h"] = np.nan

    for (_, _), grp in work.groupby(["cohort", "sensor_id"], sort=False):
        idx = grp.index
        ts = grp["timestamp_utc"]
        grid = pd.date_range(ts.min(), ts.max(), freq="1h", tz="UTC").astype("datetime64[ns, UTC]")
        s_pm = pd.Series(grp["pm25_raw"].to_numpy(dtype="float64"), index=ts).reindex(grid)
        roll_std_3h = s_pm.rolling(window=3, min_periods=2).std()
        work.loc[idx, "pm25_roll_std_3h"] = roll_std_3h.reindex(ts).to_numpy()

    condensation_risk = (work["relative_humidity_2m"] >= high_rh) | (
        work["dew_point_depression"] <= low_dew
    )
    low_volatility = work["pm25_roll_std_3h"].notna() & (work["pm25_roll_std_3h"] <= low_vol)
    safe_pm_level = work["pm25_raw"] < safety_pm25

    conserve_mask = condensation_risk & low_volatility & safe_pm_level
    work["duty_ratio"] = np.where(conserve_mask, reduced_ratio, 1.0)
    work["duty_mode"] = np.where(conserve_mask, "CONSERVATION_35PCT", "FULL_100PCT")

    target_sid = int(sensor_id) if sensor_id is not None else dragon_sid
    dragon_df = work.loc[work["sensor_id"].astype(int) == target_sid]

    dragon_summary = _summarize_duty_slice(
        dragon_df,
        high_rh_threshold=high_rh,
        low_dew_c=low_dew,
        safety_pm25=safety_pm25,
        baseline_lifespan_months=baseline_months,
    )
    cohort_summary = _summarize_duty_slice(
        work,
        high_rh_threshold=high_rh,
        low_dew_c=low_dew,
        safety_pm25=safety_pm25,
        baseline_lifespan_months=baseline_months,
    )

    return {
        "target_sensor_id": target_sid,
        "dragon_summary": dragon_summary,
        "cohort_summary": cohort_summary,
        "schedule_df": work,
    }


def compute_network_roi(
    n_target_nodes: int,
    n_reference_anchors: int,
    config: dict[str, Any] | str | Path = "config.yaml",
) -> dict[str, Any]:
    """Compute 3-year CAPEX + OPEX ROI comparing All-Reference vs Hybrid AI network."""
    if n_target_nodes < 1:
        raise ValueError("n_target_nodes must be >= 1.")
    if not (0 <= n_reference_anchors <= n_target_nodes):
        raise ValueError("n_reference_anchors must satisfy 0 <= n_reference_anchors <= n_target_nodes.")

    cfg = _resolve_config(config)
    roi_cfg = cfg["decision_engine"]["roi"]

    horizon_years = int(roi_cfg["horizon_years"])
    ref_capex = float(roi_cfg["reference_station_capex_usd"])
    ref_opex = float(roi_cfg["reference_station_opex_annual_usd"])
    lc_capex = float(roi_cfg["low_cost_sensor_capex_usd"])
    lc_opex = float(roi_cfg["low_cost_sensor_opex_annual_usd"])
    ai_annual = float(roi_cfg["ai_platform_annual_cost_usd"])

    n_low_cost = n_target_nodes - n_reference_anchors

    all_ref_capex = n_target_nodes * ref_capex
    all_ref_opex_total = n_target_nodes * ref_opex * horizon_years
    all_ref_total = all_ref_capex + all_ref_opex_total

    hybrid_capex = n_reference_anchors * ref_capex + n_low_cost * lc_capex
    hybrid_opex_total = (
        n_reference_anchors * ref_opex + n_low_cost * lc_opex + ai_annual
    ) * horizon_years
    hybrid_total = hybrid_capex + hybrid_opex_total

    savings_usd = all_ref_total - hybrid_total
    savings_pct = (savings_usd / all_ref_total) * 100.0 if all_ref_total > 0 else 0.0
    coverage_multiplier = all_ref_total / hybrid_total if hybrid_total > 0 else 1.0

    # Keep anchor:low-cost ratio proportional when scaling on the same 3-year budget
    nodes_same_budget = int(round(n_target_nodes * coverage_multiplier))
    reference_cost_per_node_3yr = all_ref_total / n_target_nodes
    hybrid_cost_per_node_3yr = hybrid_total / n_target_nodes

    return {
        "horizon_years": horizon_years,
        "n_target_nodes": int(n_target_nodes),
        "n_reference_anchors": int(n_reference_anchors),
        "n_low_cost_nodes": int(n_low_cost),
        "all_reference_capex_usd": round(all_ref_capex, 2),
        "all_reference_opex_3yr_usd": round(all_ref_opex_total, 2),
        "all_reference_total_3yr_usd": round(all_ref_total, 2),
        "hybrid_capex_usd": round(hybrid_capex, 2),
        "hybrid_opex_3yr_usd": round(hybrid_opex_total, 2),
        "hybrid_total_3yr_usd": round(hybrid_total, 2),
        "reference_cost_per_node_3yr_usd": round(reference_cost_per_node_3yr, 2),
        "hybrid_cost_per_node_3yr_usd": round(hybrid_cost_per_node_3yr, 2),
        "savings_usd": round(savings_usd, 2),
        "savings_pct": round(savings_pct, 2),
        "cost_efficiency_multiplier": round(coverage_multiplier, 2),
        "nodes_deployable_same_budget": nodes_same_budget,
    }


def run_decision_engine_pipeline(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Run placement optimization, adaptive duty-cycling simulation, and ROI analysis and save JSON."""
    cfg = load_config(config_path)
    paths_cfg = cfg["paths"]

    gold_df = pd.read_parquet(paths_cfg["features_gold_parquet"])
    stations_df = pd.read_parquet(paths_cfg["stations_audit_parquet"])
    track_b_model = joblib.load(paths_cfg["track_b_model_joblib"])

    placement_plans = rank_optimal_station_locations(
        stations_df=stations_df,
        candidate_grid_df=None,
        config_path=cfg,
        gold_df=gold_df,
        track_b_model=track_b_model,
        mode="both",
    )
    assert isinstance(placement_plans, dict)

    placement_payload = {
        "active_reference_sensor_ids": cfg["decision_engine"]["placement"]["active_reference_sensor_ids"],
        "weights": {
            "uncertainty_weight": cfg["decision_engine"]["placement"]["uncertainty_weight"],
            "population_weight": cfg["decision_engine"]["placement"]["population_weight"],
            "min_spacing_km": cfg["decision_engine"]["placement"]["min_spacing_km"],
        },
        "revival_plan_top5": placement_plans["revival"].to_dict(orient="records"),
        "expansion_plan_top5": placement_plans["expansion"].to_dict(orient="records"),
    }
    placement_path = Path(paths_cfg["station_placement_plan_json"])
    placement_path.parent.mkdir(parents=True, exist_ok=True)
    placement_path.write_text(json.dumps(placement_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    duty_res = compute_adaptive_duty_cycle(gold_df, config=cfg)
    roi_sample = compute_network_roi(n_target_nodes=25, n_reference_anchors=5, config=cfg)

    duty_payload = {
        "target_sensor_id": duty_res["target_sensor_id"],
        "dragon_summary": duty_res["dragon_summary"],
        "cohort_summary": duty_res["cohort_summary"],
        "roi_25_nodes_5_anchors": roi_sample,
    }
    duty_path = Path(paths_cfg["duty_cycle_simulation_json"])
    duty_path.parent.mkdir(parents=True, exist_ok=True)
    duty_path.write_text(json.dumps(duty_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return {"placement": placement_payload, "duty_and_roi": duty_payload}


if __name__ == "__main__":
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 260)

    out = run_decision_engine_pipeline("config.yaml")

    print("=== [1] REVIVAL PLAN TOP 5 (INACTIVE REFERENCE STATIONS) ===")
    print(pd.DataFrame(out["placement"]["revival_plan_top5"]).to_string(index=False))

    print("\n=== [2] EXPANSION PLAN TOP 5 (HANOI LAND DISTRICTS) ===")
    print(pd.DataFrame(out["placement"]["expansion_plan_top5"]).to_string(index=False))

    print("\n=== [3] ADAPTIVE DUTY-CYCLING SIMULATION (2025-2026 REAL DATA) ===")
    print("Dragon (14581375):", out["duty_and_roi"]["dragon_summary"])
    print("Cohort (all active 2025-2026):", out["duty_and_roi"]["cohort_summary"])

    print("\n=== [4] 3-YEAR NETWORK ROI (25 STATIONS: 5 REFERENCE + 20 AI LOW-COST) ===")
    print(pd.DataFrame([out["duty_and_roi"]["roi_25_nodes_5_anchors"]]).to_string(index=False))
