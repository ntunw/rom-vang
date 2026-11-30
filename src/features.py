"""Physical, meteorological, causal time-series, and Leave-Self-Out spatial features."""

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src import load_config
from src.fault_diagnosis import SensorFaultEngine, run_fault_diagnosis_pipeline
from src.ingest import haversine_km
from src.schemas import SensorStatus


def _resolve_config(config: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Load YAML config when a path is provided, or return config dict directly."""
    if isinstance(config, dict):
        return config
    return load_config(config)


def _to_utc_ns(values: Any) -> pd.Series:
    """Normalize timestamps strictly to datetime64[ns, UTC]."""
    return pd.to_datetime(values, utc=True).astype("datetime64[ns, UTC]")


def build_physical_features(
    diagnosed_df: pd.DataFrame,
    config: dict[str, Any] | str | Path = "config.yaml",
    save_parquet: bool = False,
) -> pd.DataFrame:
    """Build causal physical, cyclical, time-series, CAMS, and Leave-Self-Out spatial features.

    All temporal lags and rolling statistics are computed strictly causally (<= t) after
    reindexing each ``(cohort, sensor_id)`` series onto a continuous 1-hour UTC grid.
    Spatial reference features strictly exclude the target ``sensor_id`` (Leave-Self-Out)
    and aggregate only ``REFERENCE`` stations with ``sensor_status == "HEALTHY"`` at the
    exact matching ``timestamp_utc``.

    Args:
        diagnosed_df: Diagnosed Silver DataFrame produced by ``SensorFaultEngine``.
        config: Configuration dictionary or path to ``config.yaml``.
        save_parquet: When True, persist output to ``config["paths"]["features_gold_parquet"]``.

    Returns:
        Feature-enriched Gold DataFrame aligned with ``diagnosed_df`` row order.
    """
    cfg = _resolve_config(config)
    qc_cfg = cfg["quality_control"]
    feat_cfg = cfg["features"]
    local_tz = str(cfg["region"]["timezone"])

    high_rh_threshold = float(qc_cfg["high_humidity_threshold"])
    hygro_min_denom = float(feat_cfg["hygroscopic_min_denominator"])
    idw_offset_km = float(feat_cfg["idw_distance_offset_km"])
    idw_power = float(feat_cfg["idw_power"])
    lag_hours = [int(h) for h in feat_cfg["lag_hours"]]
    rolling_windows = [int(w) for w in feat_cfg["rolling_windows_hours"]]

    if diagnosed_df.empty:
        out = diagnosed_df.copy()
        if save_parquet:
            gold_path = Path(cfg["paths"]["features_gold_parquet"])
            gold_path.parent.mkdir(parents=True, exist_ok=True)
            out.to_parquet(gold_path, index=False)
        return out

    work = diagnosed_df.copy()
    work["_orig_pos"] = np.arange(len(work))
    work["timestamp_utc"] = _to_utc_ns(work["timestamp_utc"])
    if "cohort" not in work.columns:
        work["cohort"] = "default"
    if "sensor_status" not in work.columns:
        work["sensor_status"] = SensorStatus.HEALTHY.value
    if "station_type" not in work.columns:
        work["station_type"] = "LOW_COST"

    work = work.sort_values(["cohort", "sensor_id", "timestamp_utc"]).reset_index(drop=True)

    # 1. Instantaneous Hanoi physical & hygroscopic meteorological features
    temp = work["temperature_2m"].astype("float64")
    rh = work["relative_humidity_2m"].astype("float64")
    dew = work["dew_point_2m"].astype("float64")
    pm25 = work["pm25_raw"].astype("float64")
    wind_spd = work["wind_speed_10m"].astype("float64")
    wind_dir_rad = np.deg2rad(work["wind_direction_10m"].astype("float64"))

    work["dew_point_depression"] = temp - dew
    work["is_high_humidity"] = (rh >= high_rh_threshold).astype("int8")
    work["hygroscopic_factor"] = 1.0 / np.clip(1.0 - rh / 100.0, hygro_min_denom, 1.0)
    work["pm25_x_rh"] = pm25 * rh
    work["pm25_x_hygro"] = pm25 * work["hygroscopic_factor"]
    work["wind_u"] = -wind_spd * np.sin(wind_dir_rad)
    work["wind_v"] = -wind_spd * np.cos(wind_dir_rad)

    # 2. Cyclical calendar features in Hanoi local time (timestamp_utc remains UTC)
    local_dt = work["timestamp_utc"].dt.tz_convert(local_tz)
    local_hour = local_dt.dt.hour.astype("float64")
    local_doy = local_dt.dt.day_of_year.astype("float64")
    work["hour_sin"] = np.sin(2.0 * np.pi * local_hour / 24.0)
    work["hour_cos"] = np.cos(2.0 * np.pi * local_hour / 24.0)
    work["doy_sin"] = np.sin(2.0 * np.pi * local_doy / 365.25)
    work["doy_cos"] = np.cos(2.0 * np.pi * local_doy / 365.25)
    work["is_weekend"] = (local_dt.dt.day_of_week >= 5).astype("int8")

    # 3. Causal time-series features on continuous 1-hour grid per (cohort, sensor_id)
    ts_cols_to_init = (
        ["rh_delta_1h", "rh_delta_3h", "temp_delta_3h"]
        + [f"pm25_lag_{h}h" for h in lag_hours]
        + [f"pm25_roll_mean_{w}h" for w in rolling_windows]
        + ["pm25_roll_std_6h"]
    )
    for col in ts_cols_to_init:
        work[col] = np.nan

    for (_, _), grp in work.groupby(["cohort", "sensor_id"], sort=False):
        idx = grp.index
        ts = grp["timestamp_utc"]
        grid = pd.date_range(ts.min(), ts.max(), freq="1h", tz="UTC").astype("datetime64[ns, UTC]")

        pm_grid = pd.Series(grp["pm25_raw"].to_numpy(dtype="float64"), index=ts).reindex(grid)
        rh_grid = pd.Series(grp["relative_humidity_2m"].to_numpy(dtype="float64"), index=ts).reindex(grid)
        temp_grid = pd.Series(grp["temperature_2m"].to_numpy(dtype="float64"), index=ts).reindex(grid)

        work.loc[idx, "rh_delta_1h"] = (rh_grid - rh_grid.shift(1)).reindex(ts).to_numpy()
        work.loc[idx, "rh_delta_3h"] = (rh_grid - rh_grid.shift(3)).reindex(ts).to_numpy()
        work.loc[idx, "temp_delta_3h"] = (temp_grid - temp_grid.shift(3)).reindex(ts).to_numpy()

        for h in lag_hours:
            work.loc[idx, f"pm25_lag_{h}h"] = pm_grid.shift(h).reindex(ts).to_numpy()

        pm_past = pm_grid.shift(1)
        for w in rolling_windows:
            work.loc[idx, f"pm25_roll_mean_{w}h"] = (
                pm_past.rolling(window=w, min_periods=1).mean().reindex(ts).to_numpy()
            )
        work.loc[idx, "pm25_roll_std_6h"] = (
            pm_past.rolling(window=6, min_periods=2).std().reindex(ts).to_numpy()
        )

    # 4. Regional background CAMS features
    cams_pm25 = work["cams_pm2_5"].astype("float64")
    cams_pm10 = work["cams_pm10"].astype("float64")
    work["cams_pm_ratio"] = cams_pm25 / np.maximum(cams_pm10, 1e-3)
    work["pm25_minus_cams"] = pm25 - cams_pm25

    # 5. Leave-Self-Out Spatial features using ONLY HEALTHY REFERENCE neighbors at timestamp_utc
    work["ref_idw_pm25"] = np.nan
    work["ref_nearest_pm25"] = np.nan
    work["ref_nearest_dist_km"] = np.nan
    work["active_ref_neighbors_count"] = np.zeros(len(work), dtype="int64")
    work["ref_neighbors_std"] = np.nan

    sensor_coords = (
        work.drop_duplicates("sensor_id")
        .set_index("sensor_id")[["lat", "lon", "station_type"]]
    )
    healthy_ref_df = work.loc[
        (work["station_type"] == "REFERENCE")
        & (work["sensor_status"] == SensorStatus.HEALTHY.value)
        & work["pm25_raw"].notna(),
        ["timestamp_utc", "sensor_id", "pm25_raw"],
    ].drop_duplicates(subset=["timestamp_utc", "sensor_id"], keep="first")

    ref_sids = sorted(
        int(sid)
        for sid, row in sensor_coords.iterrows()
        if row["station_type"] == "REFERENCE"
    )

    if not healthy_ref_df.empty and ref_sids:
        ref_pivot = (
            healthy_ref_df.pivot(index="timestamp_utc", columns="sensor_id", values="pm25_raw")
            .reindex(columns=ref_sids)
        )
        for sid in sorted(work["sensor_id"].astype(int).unique().tolist()):
            eligible_refs = sorted(r for r in ref_sids if r != sid)
            if not eligible_refs:
                continue

            sid_mask = (work["sensor_id"].astype(int) == sid).to_numpy()
            target_ts = work.loc[sid_mask, "timestamp_utc"]

            lat_s = float(sensor_coords.loc[sid, "lat"])
            lon_s = float(sensor_coords.loc[sid, "lon"])
            dists = np.array(
                [
                    haversine_km(
                        lat_s,
                        lon_s,
                        float(sensor_coords.loc[r, "lat"]),
                        float(sensor_coords.loc[r, "lon"]),
                    )
                    for r in eligible_refs
                ],
                dtype="float64",
            )
            weights = 1.0 / np.power(dists + idw_offset_km, idw_power)

            mat = ref_pivot.reindex(index=target_ts, columns=eligible_refs).to_numpy(dtype="float64")
            valid_mask = ~np.isnan(mat)
            counts = valid_mask.sum(axis=1).astype("int64")

            idw_vals = np.full(len(target_ts), np.nan, dtype="float64")
            nearest_pm = np.full(len(target_ts), np.nan, dtype="float64")
            nearest_dist = np.full(len(target_ts), np.nan, dtype="float64")
            neigh_std = np.full(len(target_ts), np.nan, dtype="float64")

            has_one = counts >= 1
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

            work.loc[sid_mask, "ref_idw_pm25"] = idw_vals
            work.loc[sid_mask, "ref_nearest_pm25"] = nearest_pm
            work.loc[sid_mask, "ref_nearest_dist_km"] = nearest_dist
            work.loc[sid_mask, "active_ref_neighbors_count"] = counts
            work.loc[sid_mask, "ref_neighbors_std"] = neigh_std

    # Restore original row ordering
    work = work.sort_values("_orig_pos").drop(columns=["_orig_pos"]).reset_index(drop=True)
    work.index = diagnosed_df.index

    if save_parquet:
        gold_path = Path(cfg["paths"]["features_gold_parquet"])
        gold_path.parent.mkdir(parents=True, exist_ok=True)
        work.to_parquet(gold_path, index=False)

    return work


def validate_no_future_leakage(
    raw_df: pd.DataFrame,
    feature_fn: Callable[[pd.DataFrame], pd.DataFrame],
    cutoff_timestamp: pd.Timestamp | str | None = None,
    time_col: str = "timestamp_utc",
) -> bool:
    """Verify causal invariance via a deterministic Future Perturbation Test.

    Perturbs observations strictly after ``cutoff_timestamp`` (> T), re-runs
    ``feature_fn``, and asserts that every column at timestamps ``<= T``
    remains bit-for-bit identical to the baseline output.

    Args:
        raw_df: Input DataFrame passed to ``feature_fn``.
        feature_fn: Callable transforming ``raw_df`` into a feature DataFrame.
        cutoff_timestamp: Cutoff timestamp T separating past/present from future.
            If omitted, uses the 60th-percentile timestamp in ``raw_df``.
        time_col: Name of the UTC timestamp column.

    Returns:
        True if zero bits changed at timestamps ``<= T``.

    Raises:
        ValueError: If ``raw_df`` lacks ``time_col`` or cannot be split around T.
        AssertionError: If any value at ``<= T`` changes when future rows are perturbed.
    """
    if raw_df.empty or time_col not in raw_df.columns:
        raise ValueError(f"Input DataFrame must be non-empty and contain '{time_col}'.")

    ts_series = _to_utc_ns(raw_df[time_col])
    unique_ts = sorted(ts_series.unique())
    if len(unique_ts) < 2:
        raise ValueError("At least 2 distinct timestamps are required for perturbation testing.")

    if cutoff_timestamp is None:
        cutoff_idx = max(0, min(len(unique_ts) - 2, int(len(unique_ts) * 0.6)))
        cutoff_ts = pd.Timestamp(unique_ts[cutoff_idx]).tz_convert("UTC")
    else:
        cutoff_ts = pd.Timestamp(cutoff_timestamp)
        if cutoff_ts.tzinfo is None:
            cutoff_ts = cutoff_ts.tz_localize("UTC")
        else:
            cutoff_ts = cutoff_ts.tz_convert("UTC")

    future_mask = ts_series > cutoff_ts
    past_mask = ts_series <= cutoff_ts
    if not past_mask.any() or not future_mask.any():
        raise ValueError("Both <= cutoff and > cutoff slices must be non-empty.")

    baseline_out = feature_fn(raw_df.copy())

    perturbed_in = raw_df.copy()
    numeric_cols_to_perturb = [
        col
        for col in perturbed_in.columns
        if col not in {time_col, "sensor_id", "location_id", "lat", "lon", "cohort"}
        and pd.api.types.is_numeric_dtype(perturbed_in[col])
        and not pd.api.types.is_bool_dtype(perturbed_in[col])
    ]
    for idx_col, col in enumerate(numeric_cols_to_perturb):
        perturbed_vals = perturbed_in.loc[future_mask, col].astype("float64") * (2.5 + idx_col * 0.1) + 175.0
        if pd.api.types.is_integer_dtype(perturbed_in[col]):
            perturbed_in.loc[future_mask, col] = perturbed_vals.round().astype(perturbed_in[col].dtype)
        else:
            perturbed_in.loc[future_mask, col] = perturbed_vals

    perturbed_out = feature_fn(perturbed_in)

    key_cols = [c for c in ["cohort", "sensor_id", time_col] if c in baseline_out.columns]
    base_past = baseline_out.loc[_to_utc_ns(baseline_out[time_col]) <= cutoff_ts].copy()
    pert_past = perturbed_out.loc[_to_utc_ns(perturbed_out[time_col]) <= cutoff_ts].copy()

    if key_cols:
        base_past = base_past.sort_values(key_cols).reset_index(drop=True)
        pert_past = pert_past.sort_values(key_cols).reset_index(drop=True)
    else:
        base_past = base_past.reset_index(drop=True)
        pert_past = pert_past.reset_index(drop=True)

    pd.testing.assert_frame_equal(base_past, pert_past, check_exact=True)
    return True


def run_gold_feature_pipeline(config_path: str | Path = "config.yaml") -> pd.DataFrame:
    """Execute fault diagnosis (if needed or fresh) and build Gold feature Parquet."""
    cfg = load_config(config_path)
    diag_path = Path(cfg["paths"]["diagnosed_silver_parquet"])
    if diag_path.is_file():
        diagnosed_df = pd.read_parquet(diag_path)
    else:
        diagnosed_df, _ = run_fault_diagnosis_pipeline(config_path)

    return build_physical_features(diagnosed_df, config=cfg, save_parquet=True)


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    diagnosed_df, summary_df = run_fault_diagnosis_pipeline("config.yaml")
    gold_df = build_physical_features(diagnosed_df, config=cfg, save_parquet=True)

    print("=== [1] FAULT AUDIT SUMMARY ===")
    print(summary_df.to_string(index=False))

    print("\n=== [2] GOLD FEATURES SUMMARY ===")
    print(f"Gold table shape: {gold_df.shape}")
    diagnosed_cols = set(diagnosed_df.columns)
    new_feature_cols = [c for c in gold_df.columns if c not in diagnosed_cols]
    print(f"New engineered feature columns ({len(new_feature_cols)}): {new_feature_cols}")

    spatial_cols = [
        "ref_idw_pm25",
        "ref_nearest_pm25",
        "ref_nearest_dist_km",
        "active_ref_neighbors_count",
        "ref_neighbors_std",
    ]
    print("\n--- Spatial feature NaN rate (%) on real Gold dataset ---")
    for col in spatial_cols:
        nan_pct = float(gold_df[col].isna().mean() * 100.0)
        print(f"  - {col}: {nan_pct:.2f}%")
    print(
        f"  - active_ref_neighbors_count == 0 rate: "
        f"{float((gold_df['active_ref_neighbors_count'] == 0).mean() * 100.0):.2f}%"
    )
