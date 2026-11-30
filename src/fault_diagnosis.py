"""5-state sensor fault diagnosis engine for Hanoi Air AI."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import load_config
from src.ingest import haversine_km
from src.schemas import SensorStatus


def _resolve_config(config: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Load YAML config when a file path is provided, or return config dict directly."""
    if isinstance(config, dict):
        return config
    return load_config(config)


def _to_utc_ns(values: Any) -> pd.Series:
    """Normalize timestamps strictly to datetime64[ns, UTC]."""
    return pd.to_datetime(values, utc=True).astype("datetime64[ns, UTC]")


class SensorFaultEngine:
    """Diagnoses sensor health states mapped to ``SensorStatus``."""

    def __init__(self, config_path: dict[str, Any] | str | Path = "config.yaml") -> None:
        """Initialize the fault diagnosis engine from configuration.

        Args:
            config_path: Path to YAML config or pre-loaded config dictionary.
        """
        self.config_path = config_path if isinstance(config_path, (str, Path)) else None
        self.config = _resolve_config(config_path)

    def _build_distance_matrix(self, meta_df: pd.DataFrame) -> dict[tuple[int, int], float]:
        """Compute pairwise Haversine distances in km across unique sensor_ids."""
        sensors = meta_df.drop_duplicates(subset=["sensor_id"], keep="first")
        records = [
            (int(row["sensor_id"]), float(row["lat"]), float(row["lon"]))
            for _, row in sensors.iterrows()
        ]
        dist_map: dict[tuple[int, int], float] = {}
        for sid_a, lat_a, lon_a in records:
            for sid_b, lat_b, lon_b in records:
                if sid_a == sid_b:
                    dist_map[(sid_a, sid_b)] = 0.0
                elif (sid_b, sid_a) in dist_map:
                    dist_map[(sid_a, sid_b)] = dist_map[(sid_b, sid_a)]
                else:
                    dist_map[(sid_a, sid_b)] = haversine_km(lat_a, lon_a, lat_b, lon_b)
        return dist_map

    def diagnose_series(self, df: pd.DataFrame) -> pd.Series:
        """Classify each timestamped observation of a single sensor into ``SensorStatus``.

        Args:
            df: Time-ordered sensor DataFrame containing PM2.5 and meteorological columns.

        Returns:
            Series of ``SensorStatus`` values aligned with ``df``.
        """
        diagnosed = self.diagnose_dataframe(df)
        return diagnosed["sensor_status"].map(SensorStatus)

    def diagnose_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run 5-state fault diagnosis across all sensors in a multi-station DataFrame.

        Priority order:
            1. ``OFFLINE``: missing ``pm25_raw`` or ``is_pm25_out_of_range``.
            2. ``FAULT_FLATLINE``: constant reading over ``flatline_min_hours`` consecutive
               hours on a continuous 1-hour grid; flags ALL hours belonging to each run.
            3. ``FAULT_SPIKE``: sudden upward jump or extreme concentration that diverges
               sharply from concurrent active neighbors (or ``cams_pm2_5`` fallback).
            4. ``SUSPECT_DRIFT``: sustained 14-day causal rolling median bias vs concurrent
               ``REFERENCE`` neighbors (or ``cams_pm2_5`` fallback) meeting BOTH relative
               (``drift_rel_bias_threshold``) and absolute (``drift_abs_bias_ugm3``) thresholds.
            5. ``HEALTHY``: passes all checks.

        Training role separation:
            - ``is_clean_for_training`` (``True`` only when ``HEALTHY``): ``REFERENCE``
              stations should only be used as clean ground-truth targets/neighbors when
              ``is_clean_for_training == True``.
            - ``is_valid_hardware`` (``True`` whenever status is not ``OFFLINE``,
              ``FAULT_FLATLINE``, or ``FAULT_SPIKE``): ``LOW_COST`` sensors during
              calibration training are permitted to use all ``is_valid_hardware == True``
              hours, intentionally retaining ``SUSPECT_DRIFT`` hours because systematic
              baseline/hygroscopic drift is precisely what the AI calibration model corrects.

        Args:
            df: Multi-sensor Silver DataFrame.

        Returns:
            Copy of ``df`` annotated with ``sensor_status``, ``is_clean_for_training``,
            ``is_valid_hardware``, and ``fault_reason``.
        """
        if df.empty:
            out = df.copy()
            out["sensor_status"] = pd.Series(dtype="object")
            out["is_clean_for_training"] = pd.Series(dtype="bool")
            out["is_valid_hardware"] = pd.Series(dtype="bool")
            out["fault_reason"] = pd.Series(dtype="object")
            return out

        qc_cfg = self.config["quality_control"]
        fd_cfg = self.config["fault_diagnosis"]

        min_valid_pm25 = float(qc_cfg["min_valid_pm25"])
        max_valid_pm25 = float(qc_cfg["max_valid_pm25"])
        flatline_min_hours = int(fd_cfg["flatline_min_hours"])
        flatline_eps = float(fd_cfg["flatline_eps"])
        spike_jump_ugm3 = float(fd_cfg["spike_jump_ugm3"])
        spike_abs_high_ugm3 = float(fd_cfg["spike_abs_high_ugm3"])
        spike_ratio_to_neighbor = float(fd_cfg["spike_ratio_to_neighbor"])
        drift_window_hours = int(fd_cfg["drift_window_hours"])
        drift_min_valid_hours = int(fd_cfg["drift_min_valid_hours"])
        drift_rel_bias_threshold = float(fd_cfg["drift_rel_bias_threshold"])
        drift_abs_bias_ugm3 = float(fd_cfg["drift_abs_bias_ugm3"])
        drift_min_ref_ugm3 = float(fd_cfg["drift_min_ref_ugm3"])
        neighbor_radius_km = float(fd_cfg["neighbor_radius_km"])

        work = df.copy()
        work["_orig_pos"] = np.arange(len(work))
        work["timestamp_utc"] = _to_utc_ns(work["timestamp_utc"])
        if "cohort" not in work.columns:
            work["cohort"] = "default"
        if "station_type" not in work.columns:
            work["station_type"] = "LOW_COST"
        if "is_pm25_out_of_range" not in work.columns:
            work["is_pm25_out_of_range"] = (
                work["pm25_raw"].notna()
                & ((work["pm25_raw"] < min_valid_pm25) | (work["pm25_raw"] > max_valid_pm25))
            )

        work = work.sort_values(["cohort", "sensor_id", "timestamp_utc"]).reset_index(drop=True)

        # Stage 1 & 2 (per-sensor on continuous 1h grid): OFFLINE and full-run FAULT_FLATLINE
        is_offline = work["pm25_raw"].isna() | work["is_pm25_out_of_range"].astype(bool)
        is_flatline = np.zeros(len(work), dtype=bool)
        is_jump_or_extreme = np.zeros(len(work), dtype=bool)

        for (_, _), grp in work.groupby(["cohort", "sensor_id"], sort=False):
            idx = grp.index
            ts = grp["timestamp_utc"]
            grid = pd.date_range(ts.min(), ts.max(), freq="1h", tz="UTC").astype("datetime64[ns, UTC]")

            valid_vals = grp["pm25_raw"].where(~is_offline.loc[idx])
            s_pm = pd.Series(valid_vals.to_numpy(), index=ts).reindex(grid)

            # Flag ALL hours inside any constant run >= flatline_min_hours on the 1h grid
            is_new_run = s_pm.isna() | s_pm.shift(1).isna() | (s_pm.diff().abs() > flatline_eps)
            run_id = is_new_run.cumsum()
            run_len = s_pm.groupby(run_id).transform("size")
            flat_grid = s_pm.notna() & (run_len >= flatline_min_hours)
            is_flatline[idx] = flat_grid.reindex(ts).fillna(False).to_numpy()

            prev_1h = s_pm.shift(1)
            jump_grid = s_pm.notna() & (
                ((s_pm - prev_1h) >= spike_jump_ugm3) | (s_pm >= spike_abs_high_ugm3)
            )
            is_jump_or_extreme[idx] = jump_grid.reindex(ts).fillna(False).to_numpy()

        active_ok_mask = (~is_offline.to_numpy()) & (~is_flatline)

        has_coords = {"lat", "lon"}.issubset(work.columns)
        unique_sids = sorted(work["sensor_id"].astype(int).unique().tolist())
        station_type_map = (
            work.drop_duplicates("sensor_id")
            .set_index("sensor_id")["station_type"]
            .to_dict()
        )
        dist_map = self._build_distance_matrix(work) if has_coords else {}

        active_df = work.loc[active_ok_mask, ["timestamp_utc", "sensor_id", "pm25_raw"]].drop_duplicates(
            subset=["timestamp_utc", "sensor_id"], keep="first"
        )
        if not active_df.empty:
            active_pivot = active_df.pivot(index="timestamp_utc", columns="sensor_id", values="pm25_raw")
        else:
            active_pivot = pd.DataFrame(index=work["timestamp_utc"].unique(), columns=unique_sids, dtype="float64")
        active_pivot = active_pivot.reindex(columns=unique_sids)

        cams_series = (
            work.drop_duplicates("timestamp_utc")
            .set_index("timestamp_utc")["cams_pm2_5"]
            if "cams_pm2_5" in work.columns
            else pd.Series(dtype="float64")
        )

        # Stage 3 (same-hour neighbor comparison): FAULT_SPIKE
        is_spike = np.zeros(len(work), dtype=bool)
        for sid in unique_sids:
            sid_mask = (work["sensor_id"].astype(int) == sid).to_numpy() & is_jump_or_extreme & active_ok_mask
            if not sid_mask.any():
                continue

            if has_coords:
                neighbors = [
                    other
                    for other in unique_sids
                    if other != sid and dist_map.get((sid, other), float("inf")) <= neighbor_radius_km
                ]
            else:
                neighbors = [other for other in unique_sids if other != sid]

            target_ts = work.loc[sid_mask, "timestamp_utc"]
            if neighbors:
                neigh_vals = active_pivot.reindex(index=target_ts, columns=neighbors).to_numpy(
                    dtype="float64"
                )
                has_any = ~np.isnan(neigh_vals).all(axis=1)
                neigh_med = np.full(len(target_ts), np.nan, dtype="float64")
                if has_any.any():
                    neigh_med[has_any] = np.nanmedian(neigh_vals[has_any], axis=1)
            else:
                neigh_med = np.full(len(target_ts), np.nan, dtype="float64")

            if not cams_series.empty:
                cams_fallback = cams_series.reindex(target_ts).to_numpy(dtype="float64")
                baseline_ref = np.where(np.isnan(neigh_med), cams_fallback, neigh_med)
            else:
                baseline_ref = neigh_med

            pm_vals = work.loc[sid_mask, "pm25_raw"].to_numpy(dtype="float64")
            spike_flags = (~np.isnan(baseline_ref)) & (
                pm_vals >= spike_ratio_to_neighbor * np.maximum(baseline_ref, 1.0)
            )
            is_spike[sid_mask] = spike_flags

        # Stage 4 (causal 14-day rolling median vs REFERENCE neighbors): SUSPECT_DRIFT
        # Requires BOTH relative bias >= drift_rel_bias_threshold AND absolute bias >= drift_abs_bias_ugm3
        valid_for_drift_mask = active_ok_mask & (~is_spike)
        ref_valid_df = work.loc[
            valid_for_drift_mask & (work["station_type"] == "REFERENCE"),
            ["timestamp_utc", "sensor_id", "pm25_raw"],
        ].drop_duplicates(subset=["timestamp_utc", "sensor_id"], keep="first")

        ref_sids = [sid for sid in unique_sids if station_type_map.get(sid) == "REFERENCE"]
        if not ref_valid_df.empty:
            ref_pivot = ref_valid_df.pivot(index="timestamp_utc", columns="sensor_id", values="pm25_raw")
        else:
            ref_pivot = pd.DataFrame(index=work["timestamp_utc"].unique(), columns=ref_sids, dtype="float64")
        ref_pivot = ref_pivot.reindex(columns=ref_sids)

        is_drift = np.zeros(len(work), dtype=bool)
        for (_, sid), grp in work.groupby(["cohort", "sensor_id"], sort=False):
            idx = grp.index
            sid_int = int(sid)
            ts = grp["timestamp_utc"]
            grid = pd.date_range(ts.min(), ts.max(), freq="1h", tz="UTC").astype("datetime64[ns, UTC]")

            if has_coords:
                ref_neighbors = [
                    other
                    for other in ref_sids
                    if other != sid_int and dist_map.get((sid_int, other), float("inf")) <= neighbor_radius_km
                ]
            else:
                ref_neighbors = [other for other in ref_sids if other != sid_int]

            if ref_neighbors:
                ref_vals_mat = ref_pivot.reindex(ts)[ref_neighbors].to_numpy(dtype="float64")
                has_ref = ~np.isnan(ref_vals_mat).all(axis=1)
                ref_med_vals = np.full(len(ts), np.nan, dtype="float64")
                if has_ref.any():
                    ref_med_vals[has_ref] = np.nanmedian(ref_vals_mat[has_ref], axis=1)
            else:
                ref_med_vals = np.full(len(ts), np.nan, dtype="float64")

            if not cams_series.empty:
                cams_vals = cams_series.reindex(ts).to_numpy(dtype="float64")
                ref_med_vals = np.where(np.isnan(ref_med_vals), cams_vals, ref_med_vals)

            valid_local = valid_for_drift_mask[idx]
            s_clean = pd.Series(
                np.where(valid_local, grp["pm25_raw"].to_numpy(dtype="float64"), np.nan),
                index=ts,
            ).reindex(grid)
            ref_aligned = pd.Series(
                np.where(valid_local, ref_med_vals, np.nan),
                index=ts,
            ).reindex(grid)

            # Align reference strictly to timestamps where target sensor also has valid obs
            ref_aligned = ref_aligned.where(s_clean.notna())

            roll_s = s_clean.rolling(
                window=drift_window_hours,
                min_periods=drift_min_valid_hours,
            ).median()
            roll_ref = ref_aligned.rolling(
                window=drift_window_hours,
                min_periods=drift_min_valid_hours,
            ).median()

            abs_bias = (roll_s - roll_ref).abs()
            rel_bias = abs_bias / np.maximum(roll_ref, drift_min_ref_ugm3)
            drift_grid = (
                s_clean.notna()
                & rel_bias.notna()
                & (rel_bias >= drift_rel_bias_threshold)
                & (abs_bias >= drift_abs_bias_ugm3)
            )
            is_drift[idx] = drift_grid.reindex(ts).fillna(False).to_numpy()

        # Assign final 5-state status & explanation strictly in priority order
        status_arr = np.full(len(work), SensorStatus.HEALTHY.value, dtype=object)
        reason_arr = np.full(len(work), "ok", dtype=object)

        status_arr[is_drift] = SensorStatus.SUSPECT_DRIFT.value
        reason_arr[is_drift] = (
            f"causal_{drift_window_hours}h_rel_bias>={drift_rel_bias_threshold}"
            f"_abs>={drift_abs_bias_ugm3}"
        )

        status_arr[is_spike] = SensorStatus.FAULT_SPIKE.value
        reason_arr[is_spike] = f"isolated_spike_vs_neighbors>={spike_ratio_to_neighbor}x"

        status_arr[is_flatline] = SensorStatus.FAULT_FLATLINE.value
        reason_arr[is_flatline] = f"flatline>={flatline_min_hours}h"

        offline_arr = is_offline.to_numpy()
        status_arr[offline_arr] = SensorStatus.OFFLINE.value
        reason_arr[offline_arr] = "missing_or_out_of_range"

        work["sensor_status"] = status_arr
        work["is_clean_for_training"] = work["sensor_status"] == SensorStatus.HEALTHY.value
        work["is_valid_hardware"] = ~work["sensor_status"].isin(
            [
                SensorStatus.OFFLINE.value,
                SensorStatus.FAULT_FLATLINE.value,
                SensorStatus.FAULT_SPIKE.value,
            ]
        )
        work["fault_reason"] = reason_arr

        # Restore caller row order
        work = work.sort_values("_orig_pos").drop(columns=["_orig_pos"]).reset_index(drop=True)
        work.index = df.index
        return work

    def compute_fault_audit_summary(self, diagnosed_df: pd.DataFrame) -> pd.DataFrame:
        """Summarize sensor health states, non-OFFLINE completeness, and availability-weighted health scores."""
        cohorts_cfg = self.config.get("cohorts", {})
        weights = self.config["fault_diagnosis"]["health_score_weights"]
        w_hard_fault = float(weights["hard_fault_penalty_weight"])
        w_drift = float(weights["drift_penalty_weight"])

        expected_hours_map: dict[str, int] = {}
        for cohort_name, spec in cohorts_cfg.items():
            start_ts = pd.Timestamp(f"{spec['start_date']}T00:00:00Z")
            end_ts = pd.Timestamp(f"{spec['end_date']}T23:59:59Z")
            expected_hours_map[cohort_name] = (
                int((end_ts.floor("h") - start_ts.floor("h")).total_seconds() // 3600) + 1
            )

        rows: list[dict[str, Any]] = []
        for (cohort_name, sid), grp in diagnosed_df.groupby(["cohort", "sensor_id"], sort=False):
            total_rows = len(grp)
            expected_hours = expected_hours_map.get(str(cohort_name), total_rows)

            counts = grp["sensor_status"].value_counts().to_dict()
            n_healthy = int(counts.get(SensorStatus.HEALTHY.value, 0))
            n_drift = int(counts.get(SensorStatus.SUSPECT_DRIFT.value, 0))
            n_flatline = int(counts.get(SensorStatus.FAULT_FLATLINE.value, 0))
            n_spike = int(counts.get(SensorStatus.FAULT_SPIKE.value, 0))
            n_offline = int(counts.get(SensorStatus.OFFLINE.value, 0))

            valid_rows = max(0, total_rows - n_offline)
            valid_uptime_ratio = min(1.0, valid_rows / expected_hours) if expected_hours > 0 else 0.0

            hard_fault_rate = (n_flatline + n_spike) / valid_rows if valid_rows > 0 else 0.0
            drift_rate = n_drift / valid_rows if valid_rows > 0 else 0.0

            fault_penalty = min(1.0, w_hard_fault * hard_fault_rate)
            drift_penalty = min(1.0, w_drift * drift_rate)
            health_score = round(
                float(np.clip(100.0 * valid_uptime_ratio * (1.0 - fault_penalty) * (1.0 - drift_penalty), 0.0, 100.0)),
                2,
            )

            healthy_pct = round((n_healthy / valid_rows) * 100.0, 2) if valid_rows > 0 else 0.0

            rows.append(
                {
                    "cohort": str(cohort_name),
                    "sensor_id": int(sid),
                    "station_name": str(grp["station_name"].iloc[0]) if "station_name" in grp.columns else str(sid),
                    "station_type": str(grp["station_type"].iloc[0]) if "station_type" in grp.columns else "UNKNOWN",
                    "total_rows": total_rows,
                    "valid_rows": valid_rows,
                    "expected_hours": expected_hours,
                    "completeness_pct": round(valid_uptime_ratio * 100.0, 2),
                    "healthy_count": n_healthy,
                    "suspect_drift_count": n_drift,
                    "fault_flatline_count": n_flatline,
                    "fault_spike_count": n_spike,
                    "offline_count": n_offline,
                    "healthy_pct": healthy_pct,
                    "health_score": health_score,
                }
            )

        return pd.DataFrame(rows)


def run_fault_diagnosis_pipeline(config_path: str | Path = "config.yaml") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Silver Parquet, execute SensorFaultEngine, and save diagnosed Silver + audit CSV."""
    config = load_config(config_path)
    paths_cfg = config["paths"]

    silver_df = pd.read_parquet(paths_cfg["silver_hourly_parquet"])
    engine = SensorFaultEngine(config)
    diagnosed_df = engine.diagnose_dataframe(silver_df)
    summary_df = engine.compute_fault_audit_summary(diagnosed_df)

    diag_path = Path(paths_cfg["diagnosed_silver_parquet"])
    summary_path = Path(paths_cfg["fault_audit_summary_csv"])
    diag_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    diagnosed_df.to_parquet(diag_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    return diagnosed_df, summary_df


if __name__ == "__main__":
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 260)
    _, summary = run_fault_diagnosis_pipeline("config.yaml")
    print("=== FAULT AUDIT SUMMARY ===")
    print(summary.to_string(index=False))
