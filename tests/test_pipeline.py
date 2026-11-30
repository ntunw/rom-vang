"""Initial test suite for Hanoi AI Air Quality System."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from src import load_config
from src.calibration import (
    ConformalQuantileCalibrator,
    check_retrain_required,
    temporal_three_way_split,
    temporal_two_way_split,
    validate_track_a_features,
    validate_track_b_features,
)
from src.decision_engine import (
    compute_adaptive_duty_cycle,
    compute_network_roi,
    rank_optimal_station_locations,
)
from src.fault_diagnosis import SensorFaultEngine
from src.features import build_physical_features, validate_no_future_leakage
from src.ingest import (
    assemble_silver_dataframe,
    audit_hanoi_openaq_stations,
    haversine_km,
    summarize_station_overlap,
)
from src.schemas import SensorStatus, SilverHourlyRecord, StationMeta, validate_silver_dataframe
from src.stress_engine import (
    explain_single_hour_shap,
    inject_controlled_fault,
    simulate_degraded_api_mode,
)


def test_config_yaml_loads_required_keys() -> None:
    """Verify config.yaml loads cleanly and contains all required domain keys."""
    config = load_config(Path("config.yaml"))

    assert config["project"]["target_parameter"] == "pm25"

    region = config["region"]
    assert region["center_lat"] == pytest.approx(21.0285)
    assert region["center_lon"] == pytest.approx(105.8542)
    assert region["radius_meters"] == 25000
    assert region["timezone"] == "Asia/Bangkok"

    apis = config["apis"]
    assert apis["openaq_base_url"] == "https://api.openaq.org/v3"
    assert apis["open_meteo_archive_url"] == "https://archive-api.open-meteo.com/v1/archive"
    assert len(apis["open_meteo_hourly_variables"]) == 7

    qc = config["quality_control"]
    assert qc["high_humidity_threshold"] == pytest.approx(85.0)
    assert qc["min_valid_pm25"] == pytest.approx(0.0)
    assert qc["max_valid_pm25"] == pytest.approx(1000.0)
    assert qc["max_interpolate_hours"] == 3


def test_sensor_status_enum_members() -> None:
    """Verify SensorStatus contains the exact 5 diagnostic states."""
    expected = {
        "HEALTHY",
        "SUSPECT_DRIFT",
        "FAULT_FLATLINE",
        "FAULT_SPIKE",
        "OFFLINE",
    }
    assert {status.value for status in SensorStatus} == expected


def test_station_meta_validation_success() -> None:
    """Verify StationMeta accepts valid reference and low-cost station metadata."""
    ref_station = StationMeta(
        location_id=2178,
        sensor_id=3917,
        name="Hanoi Reference Monitor",
        station_type="REFERENCE",
        is_mobile=False,
        lat=21.0285,
        lon=105.8542,
        first_utc="2023-01-01T00:00:00Z",
        last_utc="2024-01-01T00:00:00Z",
    )
    assert ref_station.station_type == "REFERENCE"
    assert ref_station.first_utc is not None

    low_cost_station = StationMeta(
        location_id=9991,
        sensor_id=10001,
        name="Hanoi Low-Cost Node",
        station_type="LOW_COST",
        is_mobile=False,
        lat=21.03,
        lon=105.85,
    )
    assert low_cost_station.station_type == "LOW_COST"
    assert low_cost_station.first_utc is None
    assert low_cost_station.last_utc is None


@pytest.mark.parametrize(
    "invalid_payload",
    [
        {
            "location_id": "invalid_int",
            "sensor_id": 100,
            "name": "Bad ID Station",
            "station_type": "REFERENCE",
            "is_mobile": False,
            "lat": 21.0285,
            "lon": 105.8542,
        },
        {
            "location_id": 100,
            "sensor_id": 200,
            "name": "Bad Type Station",
            "station_type": "UNKNOWN_TYPE",
            "is_mobile": False,
            "lat": 21.0285,
            "lon": 105.8542,
        },
        {
            "location_id": 100,
            "sensor_id": 200,
            "name": "Bad Coordinate Station",
            "station_type": "LOW_COST",
            "is_mobile": False,
            "lat": "not_a_float",
            "lon": 105.8542,
        },
        {
            "location_id": 100,
            "sensor_id": 200,
            "name": "Out of Bounds Latitude",
            "station_type": "LOW_COST",
            "is_mobile": False,
            "lat": 95.0,
            "lon": 105.8542,
        },
    ],
)
def test_station_meta_validation_errors(invalid_payload: dict) -> None:
    """Verify StationMeta raises ValidationError on invalid types or domain values."""
    with pytest.raises(ValidationError):
        StationMeta(**invalid_payload)


def test_audit_hanoi_openaq_stations_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify audit_hanoi_openaq_stations raises ValueError when OPENAQ_API_KEY is missing."""
    monkeypatch.delenv("OPENAQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAQ_API_KEY"):
        audit_hanoi_openaq_stations(config_path="config.yaml")

    monkeypatch.setenv("OPENAQ_API_KEY", "   ")
    with pytest.raises(ValueError, match="OPENAQ_API_KEY"):
        audit_hanoi_openaq_stations(config_path="config.yaml")


def test_skeleton_modules_importable() -> None:
    """Verify skeleton modules expose expected classes and functions without training logic."""
    assert callable(build_physical_features)
    assert callable(validate_no_future_leakage)
    assert callable(rank_optimal_station_locations)
    assert callable(compute_adaptive_duty_cycle)
    assert SensorFaultEngine("config.yaml") is not None
    assert ConformalQuantileCalibrator("config.yaml") is not None


def test_haversine_and_summarize_station_overlap(tmp_path: Path) -> None:
    """Verify Haversine distance calculation and overlap summary on static station metadata."""
    # Exact 0 distance for identical coordinates
    assert haversine_km(21.0285, 105.8542, 21.0285, 105.8542) == pytest.approx(0.0, abs=1e-9)

    # Known ~1 degree latitude separation (~111.195 km)
    lat_step_km = haversine_km(21.0, 105.8, 22.0, 105.8)
    assert 111.0 < lat_step_km < 111.4

    cfg = load_config("config.yaml")
    overlap_csv_path = tmp_path / "hanoi_overlap_audit.csv"
    cfg["paths"]["overlap_audit_csv"] = str(overlap_csv_path)
    temp_cfg_path = tmp_path / "config.yaml"
    temp_cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    static_stations = pd.DataFrame(
        [
            {
                "location_id": 1,
                "sensor_id": 101,
                "name": "Ref Near",
                "station_type": "REFERENCE",
                "is_mobile": False,
                "lat": 21.0285,
                "lon": 105.8542,
                "first_utc": "2026-01-01T00:00:00Z",
                "last_utc": "2026-01-20T00:00:00Z",
            },
            {
                "location_id": 2,
                "sensor_id": 102,
                "name": "Ref Far",
                "station_type": "REFERENCE",
                "is_mobile": False,
                "lat": 21.1500,
                "lon": 105.9500,
                "first_utc": "2026-01-01T00:00:00Z",
                "last_utc": "2026-02-01T00:00:00Z",
            },
            {
                "location_id": 3,
                "sensor_id": 103,
                "name": "LowCost Stationary",
                "station_type": "LOW_COST",
                "is_mobile": False,
                "lat": 21.0385,
                "lon": 105.8542,
                "first_utc": "2026-01-10T00:00:00Z",
                "last_utc": "2026-01-25T00:00:00Z",
            },
            {
                "location_id": 4,
                "sensor_id": 104,
                "name": "LowCost Mobile Excluded",
                "station_type": "LOW_COST",
                "is_mobile": True,
                "lat": 21.0285,
                "lon": 105.8542,
                "first_utc": "2026-01-01T00:00:00Z",
                "last_utc": "2026-01-30T00:00:00Z",
            },
        ]
    )

    overlap_df = summarize_station_overlap(static_stations, config_path=temp_cfg_path)

    assert overlap_csv_path.is_file()
    assert len(overlap_df) == 1
    row = overlap_df.iloc[0]
    assert row["location_id"] == 3
    assert row["nearest_ref_id"] == 1
    assert row["nearest_ref_name"] == "Ref Near"
    assert row["nearest_ref_km"] == pytest.approx(
        haversine_km(21.0385, 105.8542, 21.0285, 105.8542),
        abs=1e-3,
    )
    # Overlap between [2026-01-10, 2026-01-25] and [2026-01-01, 2026-01-20] is 10.0 days
    assert row["overlap_days"] == pytest.approx(10.0)


def test_silver_utc_timezone_contract() -> None:
    """Verify Silver contract enforces timezone-aware UTC timestamps."""
    naive_dt = datetime(2026, 2, 1, 12, 0)
    bangkok_tz = timezone(timedelta(hours=7))
    non_utc_dt = datetime(2026, 2, 1, 12, 0, tzinfo=bangkok_tz)
    utc_dt = datetime(2026, 2, 1, 12, 0, tzinfo=timezone.utc)

    base_kwargs = {
        "sensor_id": 14581375,
        "location_id": 6123215,
        "station_name": "Dragon",
        "station_type": "LOW_COST",
        "lat": 20.9933,
        "lon": 105.9441,
        "cohort": "cohort_active_2025_2026",
        "pm25_raw": 42.0,
        "is_pm25_out_of_range": False,
    }

    with pytest.raises(ValidationError):
        SilverHourlyRecord(timestamp_utc=naive_dt, **base_kwargs)

    with pytest.raises(ValidationError):
        SilverHourlyRecord(timestamp_utc=non_utc_dt, **base_kwargs)

    valid_rec = SilverHourlyRecord(timestamp_utc=utc_dt, **base_kwargs)
    assert valid_rec.timestamp_utc.tzinfo == timezone.utc


def test_assemble_silver_deduplicates_and_flags_out_of_range() -> None:
    """Verify assemble_silver_dataframe keeps UTC ns dtype, deduplicates keys, and flags out-of-range PM2.5."""
    cfg = load_config("config.yaml")
    weather_cols = list(cfg["apis"]["open_meteo_hourly_variables"])
    cams_cols = [f"cams_{c}" for c in cfg["apis"]["open_meteo_cams_variables"]]

    stations_meta = pd.DataFrame(
        [
            {
                "location_id": 6123215,
                "sensor_id": 14581375,
                "name": "Dragon",
                "station_type": "LOW_COST",
                "is_mobile": False,
                "lat": 20.9933,
                "lon": 105.9441,
            }
        ]
    )

    timestamps = pd.to_datetime(
        [
            "2026-02-01T00:00:00Z",
            "2026-02-01T00:00:00Z",  # duplicate key
            "2026-02-01T01:00:00Z",
            "2026-02-01T02:00:00Z",
            "2026-02-01T03:00:00Z",
        ],
        utc=True,
    )
    sensor_df = pd.DataFrame(
        {
            "timestamp_utc": timestamps,
            "sensor_id": [14581375] * 5,
            "cohort": ["cohort_active_2025_2026"] * 5,
            "pm25_raw": [-5.0, -5.0, 50.0, 1005.0, float("nan")],
            "has_flags": [False] * 5,
            "observed_count": pd.Series([1, 1, 1, 1, 0], dtype="Int64"),
            "percent_complete": [100.0, 100.0, 100.0, 100.0, 0.0],
        }
    )

    unique_ts = pd.to_datetime(
        [
            "2026-02-01T00:00:00Z",
            "2026-02-01T01:00:00Z",
            "2026-02-01T02:00:00Z",
            "2026-02-01T03:00:00Z",
        ],
        utc=True,
    )
    weather_df = pd.DataFrame({"timestamp_utc": unique_ts, **{col: [1.0] * 4 for col in weather_cols}})
    cams_df = pd.DataFrame({"timestamp_utc": unique_ts, **{col: [2.0] * 4 for col in cams_cols}})

    silver_df = assemble_silver_dataframe(
        sensor_frames=[sensor_df],
        stations_meta_df=stations_meta,
        weather_df=weather_df,
        cams_df=cams_df,
        config=cfg,
    )

    # (a) UTC datetime64[ns, UTC]
    assert isinstance(silver_df["timestamp_utc"].dtype, pd.DatetimeTZDtype)
    assert str(silver_df["timestamp_utc"].dtype.tz) == "UTC"
    assert silver_df["timestamp_utc"].dtype.unit == "ns"

    # (b) Deduplicated (sensor_id, timestamp_utc)
    assert len(silver_df) == 4
    assert not silver_df.duplicated(subset=["sensor_id", "timestamp_utc"]).any()

    # (c) Out-of-range flag: -5.0 -> True, 50.0 -> False, 1005.0 -> True, NaN -> False
    assert silver_df["is_pm25_out_of_range"].tolist() == [True, False, True, False]

    # Validator rejects naive timestamps
    bad_df = silver_df.copy()
    bad_df["timestamp_utc"] = bad_df["timestamp_utc"].dt.tz_localize(None)
    with pytest.raises(ValueError, match="UTC"):
        validate_silver_dataframe(bad_df, config=cfg)


def _build_multi_station_fixture(hours: int = 160) -> pd.DataFrame:
    """Create a deterministic multi-station hourly DataFrame for fault/feature invariant tests."""
    ts_grid = pd.date_range("2026-02-01T00:00:00Z", periods=hours, freq="1h", tz="UTC").astype(
        "datetime64[ns, UTC]"
    )
    stations = [
        (1, 1001, "Ref Alpha", "REFERENCE", 21.0285, 105.8542),
        (2, 1002, "Ref Beta", "REFERENCE", 21.0310, 105.8560),
        (3, 1003, "LowCost Faulty", "LOW_COST", 21.0295, 105.8550),
        (4, 1004, "LowCost Drifting", "LOW_COST", 21.0300, 105.8555),
    ]
    rows: list[dict] = []
    for sid, lid, name, stype, lat, lon in stations:
        for h_idx, ts in enumerate(ts_grid):
            # Shared citywide inversion surge at hours 140..143
            if 140 <= h_idx <= 143:
                base_val = {140: 185.0, 141: 230.0, 142: 245.0, 143: 195.0}[h_idx]
            else:
                base_val = 30.0 + float((h_idx + sid) % 6) * 2.0

            pm_val: float | None = base_val
            if sid == 3:
                if h_idx == 10:
                    pm_val = float("nan")  # OFFLINE via NaN
                elif h_idx == 11:
                    pm_val = -3.0  # OFFLINE via out-of-range
                elif 20 <= h_idx <= 25:
                    pm_val = 45.0  # FAULT_FLATLINE (6 consecutive hours)
                elif h_idx == 50:
                    pm_val = 420.0  # FAULT_SPIKE (isolated jump vs neighbors)
            elif sid == 4:
                pm_val = base_val * 2.2 + 15.0  # Sustained >35% bias -> SUSPECT_DRIFT

            rows.append(
                {
                    "timestamp_utc": ts,
                    "sensor_id": sid,
                    "location_id": lid,
                    "station_name": name,
                    "station_type": stype,
                    "lat": lat,
                    "lon": lon,
                    "cohort": "test_cohort",
                    "pm25_raw": pm_val,
                    "is_pm25_out_of_range": pm_val is not None and not pd.isna(pm_val) and (pm_val < 0.0 or pm_val > 1000.0),
                    "temperature_2m": 20.0 + float(h_idx % 5),
                    "relative_humidity_2m": 88.0 if h_idx % 2 == 0 else 72.0,
                    "dew_point_2m": 17.5 + float(h_idx % 4),
                    "surface_pressure": 1012.0,
                    "precipitation": 0.0,
                    "wind_speed_10m": 2.5,
                    "wind_direction_10m": 90.0,
                    "cams_pm2_5": 35.0 if h_idx < 140 or h_idx > 143 else 170.0,
                    "cams_pm10": 50.0 if h_idx < 140 or h_idx > 143 else 230.0,
                    "cams_dust": 4.0,
                    "cams_aerosol_optical_depth": 0.6,
                }
            )
    return pd.DataFrame(rows)


def test_sensor_fault_engine_five_states_and_citywide_episode() -> None:
    """Verify SensorFaultEngine detects all 5 states while preserving citywide pollution surges as HEALTHY."""
    df = _build_multi_station_fixture(hours=160)
    engine = SensorFaultEngine("config.yaml")
    diagnosed = engine.diagnose_dataframe(df)

    ts_grid = sorted(df["timestamp_utc"].unique())

    def _status_at(sid: int, hour_idx: int) -> str:
        row = diagnosed[(diagnosed["sensor_id"] == sid) & (diagnosed["timestamp_utc"] == ts_grid[hour_idx])]
        return str(row["sensor_status"].iloc[0])

    # OFFLINE checks (NaN and negative out-of-range)
    assert _status_at(3, 10) == SensorStatus.OFFLINE.value
    assert _status_at(3, 11) == SensorStatus.OFFLINE.value

    # FAULT_FLATLINE check: ALL 6 hours in the constant run (20..25) must be flagged
    assert _status_at(3, 19) == SensorStatus.HEALTHY.value
    for h_idx in range(20, 26):
        assert _status_at(3, h_idx) == SensorStatus.FAULT_FLATLINE.value
    assert _status_at(3, 26) == SensorStatus.HEALTHY.value

    # FAULT_SPIKE check (isolated single-sensor spike at hour 50)
    assert _status_at(3, 50) == SensorStatus.FAULT_SPIKE.value

    # SUSPECT_DRIFT check (sustained 14d rolling bias after min_valid_hours=120)
    assert _status_at(4, 130) == SensorStatus.SUSPECT_DRIFT.value

    # Citywide pollution surge at hours 140..143 across Ref Alpha, Ref Beta, and Sensor 3 must stay HEALTHY
    for sid in (1, 2, 3):
        for h_idx in range(140, 144):
            assert _status_at(sid, h_idx) == SensorStatus.HEALTHY.value

    # Role separation flags:
    # - is_clean_for_training is True ONLY for HEALTHY (REFERENCE ground truth)
    # - is_valid_hardware is True for HEALTHY and SUSPECT_DRIFT (LOW_COST calibration input)
    assert (diagnosed["is_clean_for_training"] == (diagnosed["sensor_status"] == SensorStatus.HEALTHY.value)).all()
    expected_valid_hw = ~diagnosed["sensor_status"].isin(
        [
            SensorStatus.OFFLINE.value,
            SensorStatus.FAULT_FLATLINE.value,
            SensorStatus.FAULT_SPIKE.value,
        ]
    )
    assert (diagnosed["is_valid_hardware"] == expected_valid_hw).all()
    drift_row = diagnosed[(diagnosed["sensor_id"] == 4) & (diagnosed["timestamp_utc"] == ts_grid[130])].iloc[0]
    assert bool(drift_row["is_clean_for_training"]) is False
    assert bool(drift_row["is_valid_hardware"]) is True


def test_perturbation_anti_leakage_end_to_end() -> None:
    """Verify Perturbation Test passes end-to-end across SensorFaultEngine + build_physical_features."""
    raw_df = _build_multi_station_fixture(hours=160)
    cfg = load_config("config.yaml")
    engine = SensorFaultEngine(cfg)

    def _pipeline_fn(input_df: pd.DataFrame) -> pd.DataFrame:
        diagnosed = engine.diagnose_dataframe(input_df)
        return build_physical_features(diagnosed, config=cfg, save_parquet=False)

    cutoff = sorted(raw_df["timestamp_utc"].unique())[100]
    assert validate_no_future_leakage(raw_df, _pipeline_fn, cutoff_timestamp=cutoff) is True


def test_hourly_grid_lag_integrity_with_10h_gap() -> None:
    """Verify a 10-hour missing gap makes pm25_lag_1h NaN immediately after the gap."""
    df = _build_multi_station_fixture(hours=30)
    ts_grid = sorted(df["timestamp_utc"].unique())
    # Remove hours 10..19 (10 consecutive hours) for sensor_id=3
    gap_timestamps = set(ts_grid[10:20])
    gapped_df = df[~((df["sensor_id"] == 3) & (df["timestamp_utc"].isin(gap_timestamps)))].copy()

    cfg = load_config("config.yaml")
    diagnosed = SensorFaultEngine(cfg).diagnose_dataframe(gapped_df)
    gold = build_physical_features(diagnosed, config=cfg, save_parquet=False)

    post_gap_row = gold[(gold["sensor_id"] == 3) & (gold["timestamp_utc"] == ts_grid[20])].iloc[0]
    assert pd.isna(post_gap_row["pm25_lag_1h"])
    assert pd.isna(post_gap_row["pm25_lag_3h"])
    assert pd.isna(post_gap_row["pm25_lag_6h"])


def test_leave_self_out_spatial_integrity() -> None:
    """Verify mutating sensor A's pm25_raw never alters sensor A's own ref_idw_pm25."""
    df_base = _build_multi_station_fixture(hours=30)
    # Mark all sensors HEALTHY explicitly to isolate spatial aggregation behavior
    df_base["sensor_status"] = SensorStatus.HEALTHY.value

    df_mutated = df_base.copy()
    mask_ref_a = df_mutated["sensor_id"] == 1
    df_mutated.loc[mask_ref_a, "pm25_raw"] = df_mutated.loc[mask_ref_a, "pm25_raw"] + 250.0

    cfg = load_config("config.yaml")
    gold_base = build_physical_features(df_base, config=cfg, save_parquet=False)
    gold_mutated = build_physical_features(df_mutated, config=cfg, save_parquet=False)

    ref_a_base = gold_base[gold_base["sensor_id"] == 1].sort_values("timestamp_utc").reset_index(drop=True)
    ref_a_mut = gold_mutated[gold_mutated["sensor_id"] == 1].sort_values("timestamp_utc").reset_index(drop=True)

    pd.testing.assert_series_equal(ref_a_base["ref_idw_pm25"], ref_a_mut["ref_idw_pm25"], check_exact=True)
    pd.testing.assert_series_equal(ref_a_base["ref_nearest_pm25"], ref_a_mut["ref_nearest_pm25"], check_exact=True)
    pd.testing.assert_series_equal(
        ref_a_base["active_ref_neighbors_count"],
        ref_a_mut["active_ref_neighbors_count"],
        check_exact=True,
    )


def test_clean_air_small_bias_not_flagged_as_drift() -> None:
    """Verify clean-air days (e.g. 12 vs 17 ug/m3) do not trigger false SUSPECT_DRIFT alarms."""
    hours = 150
    ts_grid = pd.date_range("2026-02-01T00:00:00Z", periods=hours, freq="1h", tz="UTC").astype(
        "datetime64[ns, UTC]"
    )
    rows: list[dict] = []
    for h_idx, ts in enumerate(ts_grid):
        wobble = float(h_idx % 3) * 0.2  # slight variation so not flatline
        # Reference at ~12.0 ug/m3
        rows.append(
            {
                "timestamp_utc": ts,
                "sensor_id": 1,
                "location_id": 1001,
                "station_name": "Clean Ref",
                "station_type": "REFERENCE",
                "lat": 21.0285,
                "lon": 105.8542,
                "cohort": "clean_test",
                "pm25_raw": 12.0 + wobble,
                "is_pm25_out_of_range": False,
                "cams_pm2_5": 12.0,
            }
        )
        # Road/urban station at ~17.0 ug/m3 (abs diff 5.0 < 15.0, rel diff ~0.417 < 0.45)
        rows.append(
            {
                "timestamp_utc": ts,
                "sensor_id": 2,
                "location_id": 1002,
                "station_name": "Clean Urban Ref",
                "station_type": "REFERENCE",
                "lat": 21.0300,
                "lon": 105.8550,
                "cohort": "clean_test",
                "pm25_raw": 17.0 + wobble,
                "is_pm25_out_of_range": False,
                "cams_pm2_5": 12.0,
            }
        )

    diagnosed = SensorFaultEngine("config.yaml").diagnose_dataframe(pd.DataFrame(rows))
    urban_statuses = diagnosed[diagnosed["sensor_id"] == 2]["sensor_status"]
    assert (urban_statuses == SensorStatus.HEALTHY.value).all()


def test_low_uptime_station_health_score_bounded() -> None:
    """Verify a station with 15% valid uptime (excluding OFFLINE) has health_score <= 20."""
    cfg = load_config("config.yaml")
    # Configure a 10-day (240h) cohort; 36 valid rows = 15% uptime, plus 12 OFFLINE NaN rows
    cfg["cohorts"] = {
        "uptime_test": {
            "start_date": "2026-02-01",
            "end_date": "2026-02-10",
            "sensor_ids": [1, 2],
        }
    }
    ts_grid = pd.date_range("2026-02-01T00:00:00Z", periods=240, freq="1h", tz="UTC").astype(
        "datetime64[ns, UTC]"
    )
    rows: list[dict] = []
    for h_idx, ts in enumerate(ts_grid):
        rows.append(
            {
                "timestamp_utc": ts,
                "sensor_id": 1,
                "location_id": 1001,
                "station_name": "Healthy Ref",
                "station_type": "REFERENCE",
                "lat": 21.0285,
                "lon": 105.8542,
                "cohort": "uptime_test",
                "pm25_raw": 30.0 + float(h_idx % 5),
                "is_pm25_out_of_range": False,
                "cams_pm2_5": 30.0,
            }
        )
        if h_idx < 36:
            pm_val = 31.0 + float(h_idx % 5)
        elif h_idx < 48:
            pm_val = float("nan")  # 12 OFFLINE rows must NOT inflate completeness_pct
        else:
            continue
        rows.append(
            {
                "timestamp_utc": ts,
                "sensor_id": 2,
                "location_id": 1002,
                "station_name": "Low Uptime Ref",
                "station_type": "REFERENCE",
                "lat": 21.0295,
                "lon": 105.8550,
                "cohort": "uptime_test",
                "pm25_raw": pm_val,
                "is_pm25_out_of_range": False,
                "cams_pm2_5": 30.0,
            }
        )

    engine = SensorFaultEngine(cfg)
    diagnosed = engine.diagnose_dataframe(pd.DataFrame(rows))
    summary = engine.compute_fault_audit_summary(diagnosed)

    low_row = summary[summary["sensor_id"] == 2].iloc[0]
    assert low_row["valid_rows"] == 36
    assert low_row["offline_count"] == 12
    assert low_row["completeness_pct"] == pytest.approx(15.0)
    assert low_row["health_score"] <= 20.0


def test_perturbation_anti_leakage_build_physical_features() -> None:
    """Verify build_physical_features itself passes Perturbation Anti-Leakage at any cutoff."""
    raw_df = _build_multi_station_fixture(hours=60)
    cfg = load_config("config.yaml")
    diagnosed = SensorFaultEngine(cfg).diagnose_dataframe(raw_df)

    cutoff = sorted(diagnosed["timestamp_utc"].unique())[22]
    assert (
        validate_no_future_leakage(
            diagnosed,
            lambda d: build_physical_features(d, config=cfg, save_parquet=False),
            cutoff_timestamp=cutoff,
        )
        is True
    )


@pytest.mark.parametrize(
    "forbidden_col",
    ["ref_idw_pm25", "ref_nearest_pm25", "ref_nearest_dist_km", "ref_neighbors_std", "active_ref_neighbors_count"],
)
def test_track_a_whitelist_forbids_reference_columns(forbidden_col: str) -> None:
    """Verify Track A whitelist strictly rejects all ref_* and neighbor count columns."""
    cfg = load_config("config.yaml")
    base_feats = list(cfg["calibration"]["track_a_features"])
    validate_track_a_features(base_feats)

    with pytest.raises(ValueError, match="whitelist"):
        validate_track_a_features(base_feats + [forbidden_col])

    cal = ConformalQuantileCalibrator(cfg, track="A")
    df = _build_multi_station_fixture(hours=20)
    df[forbidden_col] = 10.0
    with pytest.raises(ValueError, match="whitelist"):
        cal.fit(df, target_col="pm25_raw", feature_cols=["temperature_2m", forbidden_col])


@pytest.mark.parametrize(
    "forbidden_col",
    ["lat", "lon", "pm25_raw", "pm25_lag_1h", "pm25_roll_mean_6h", "pm25_x_rh", "pm25_x_hygro", "pm25_minus_cams"],
)
def test_track_b_whitelist_forbids_target_pm25_columns(forbidden_col: str) -> None:
    """Verify Track B whitelist strictly rejects raw lat/lon and target-station PM2.5 columns."""
    cfg = load_config("config.yaml")
    base_feats = list(cfg["calibration"]["track_b_features"])
    assert "lat" not in base_feats
    assert "lon" not in base_feats
    validate_track_b_features(base_feats)

    with pytest.raises(ValueError, match="whitelist"):
        validate_track_b_features(base_feats + [forbidden_col])

    cal = ConformalQuantileCalibrator(cfg, track="B")
    df = _build_multi_station_fixture(hours=20)
    df[forbidden_col] = 10.0
    with pytest.raises(ValueError, match="whitelist"):
        cal.fit(df, target_col="pm25_raw", feature_cols=["dist_to_center_km", "ref_idw_pm25", forbidden_col])


def test_temporal_split_strict_ordering() -> None:
    """Verify temporal splits strictly satisfy train_max < cal_min and cal_max < test_min."""
    df = _build_multi_station_fixture(hours=50)
    tr, cal, te = temporal_three_way_split(df, train_ratio=0.60, cal_ratio=0.20, time_col="timestamp_utc")
    assert tr["timestamp_utc"].max() < cal["timestamp_utc"].min()
    assert cal["timestamp_utc"].max() < te["timestamp_utc"].min()

    fit_df, cal_df = temporal_two_way_split(df, train_ratio=0.80, time_col="timestamp_utc")
    assert fit_df["timestamp_utc"].max() < cal_df["timestamp_utc"].min()


def test_loso_cv_disjoint_stations_and_monotonicity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify LOSO-CV never leaks held-out sensor_id into train/cal and enforces 0 <= q10 <= q50 <= q90."""
    cfg = load_config("config.yaml")
    cfg["calibration"]["track_b_lgbm_params"]["n_estimators"] = 10
    cfg["calibration"]["track_b_lgbm_params"]["min_child_samples"] = 2

    raw_df = _build_multi_station_fixture(hours=30)
    raw_df["sensor_status"] = SensorStatus.HEALTHY.value
    gold_df = build_physical_features(raw_df, config=cfg, save_parquet=False)
    ref_df = gold_df[gold_df["station_type"] == "REFERENCE"].copy()

    observed_splits: list[tuple[set[int], set[int]]] = []
    orig_fit = ConformalQuantileCalibrator.fit

    def _spy_fit(self, df, target_col, feature_cols, cal_df=None):
        train_sids = set(df["sensor_id"].astype(int).unique())
        if cal_df is not None:
            train_sids |= set(cal_df["sensor_id"].astype(int).unique())
        observed_splits.append((train_sids, set(ref_df["sensor_id"].astype(int).unique())))
        return orig_fit(self, df, target_col, feature_cols, cal_df=cal_df)

    monkeypatch.setattr(ConformalQuantileCalibrator, "fit", _spy_fit)

    feat_cols = [
        "dist_to_center_km",
        "ref_idw_pm25",
        "cams_pm2_5",
        "cams_minus_idw",
        "ref_nearest_minus_idw",
        "temperature_2m",
        "relative_humidity_2m",
    ]
    calibrator = ConformalQuantileCalibrator(cfg, track="B")
    metrics, preds_df = calibrator.evaluate_loso_cv(
        ref_df,
        target_col="pm25_raw",
        feature_cols=feat_cols,
        station_col="sensor_id",
    )

    assert len(observed_splits) == ref_df["sensor_id"].nunique()
    for train_sids, all_sids in observed_splits:
        assert len(all_sids - train_sids) == 1

    assert len(preds_df) == len(ref_df)
    assert metrics["coverage_pct"] is not None
    assert (preds_df["q10"] >= 0.0).all()
    assert (preds_df["q10"] <= preds_df["q50"]).all()
    assert (preds_df["q50"] <= preds_df["q90"]).all()

    # Verify Track B estimator can predict on a new coordinate grid computing derived features on-the-fly
    prod_b = ConformalQuantileCalibrator(cfg, track="B").fit(
        ref_df,
        target_col="pm25_raw",
        feature_cols=feat_cols,
    )
    grid_input = ref_df.loc[:, ["lat", "lon", "ref_idw_pm25", "ref_nearest_pm25", "cams_pm2_5", "temperature_2m", "relative_humidity_2m"]].head(5).copy()
    grid_preds = prod_b.predict_intervals(grid_input)
    assert len(grid_preds) == 5
    assert (grid_preds["q10"] >= 0.0).all()
    assert (grid_preds["q10"] <= grid_preds["q50"]).all()
    assert (grid_preds["q50"] <= grid_preds["q90"]).all()


def test_predict_intervals_physical_monotonicity_edge_cases() -> None:
    """Verify predict_intervals clamps negatives and prevents quantile crossing even under extreme q_hat."""
    cfg = load_config("config.yaml")
    cfg["calibration"]["lgbm_params"]["n_estimators"] = 10
    cfg["calibration"]["lgbm_params"]["min_child_samples"] = 2

    df = _build_multi_station_fixture(hours=40)
    single = df[df["sensor_id"] == 1].copy()

    calibrator = ConformalQuantileCalibrator(cfg, track="A")
    calibrator.fit(
        single,
        target_col="pm25_raw",
        feature_cols=["temperature_2m", "relative_humidity_2m", "cams_pm2_5"],
    )
    calibrator.q_hat = -500.0
    preds = calibrator.predict_intervals(single)
    assert (preds["q10"] >= 0.0).all()
    assert (preds["q10"] <= preds["q50"]).all()
    assert (preds["q50"] <= preds["q90"]).all()
    assert (preds["interval_width"] >= 0.0).all()


def test_check_retrain_required_flags_out_of_band_coverage() -> None:
    """Verify check_retrain_required flags RETRAIN_REQUIRED when coverage < 0.65 or > 0.95."""
    ts = pd.date_range("2026-02-01T00:00:00Z", periods=20 * 24, freq="1h", tz="UTC")
    n = len(ts)
    q10 = [20.0] * n
    q90 = [40.0] * n

    # Case 1: 80% coverage (within [0.65, 0.95]) -> OK
    y_ok = [30.0 if (i % 5) != 0 else 60.0 for i in range(n)]
    res_ok = check_retrain_required(y_ok, q10, q90, ts, window_days=14)
    assert res_ok["status"] == "OK"
    assert res_ok["retrain_required"] is False

    # Case 2: 40% coverage (< 0.65) -> RETRAIN_REQUIRED
    y_low = [30.0 if (i % 5) < 2 else 60.0 for i in range(n)]
    res_low = check_retrain_required(y_low, q10, q90, ts, window_days=14)
    assert res_low["status"] == "RETRAIN_REQUIRED"
    assert res_low["retrain_required"] is True

    # Case 3: 100% coverage (> 0.95) -> RETRAIN_REQUIRED
    y_high = [30.0] * n
    res_high = check_retrain_required(y_high, q10, q90, ts, window_days=14)
    assert res_high["status"] == "RETRAIN_REQUIRED"
    assert res_high["retrain_required"] is True


def test_greedy_placement_respects_min_spacing() -> None:
    """Verify Greedy Iterative Placement enforces >= min_spacing_km between all pairs in Top 5."""
    cfg = load_config("config.yaml")
    cfg["calibration"]["track_b_lgbm_params"]["n_estimators"] = 10
    cfg["calibration"]["track_b_lgbm_params"]["min_child_samples"] = 2

    raw_df = _build_multi_station_fixture(hours=40)
    raw_df["sensor_status"] = SensorStatus.HEALTHY.value
    gold_df = build_physical_features(raw_df, config=cfg, save_parquet=False)

    ref_df = gold_df[gold_df["station_type"] == "REFERENCE"].copy()
    feat_cols = [
        "dist_to_center_km",
        "ref_idw_pm25",
        "cams_pm2_5",
        "cams_minus_idw",
        "temperature_2m",
        "relative_humidity_2m",
    ]
    model_b = ConformalQuantileCalibrator(cfg, track="B").fit(
        ref_df,
        target_col="pm25_raw",
        feature_cols=feat_cols,
    )

    # Candidate grid includes a close pair (< 0.5 km) plus spaced districts
    candidates = pd.DataFrame(
        [
            {"candidate_id": "c1", "name": "Cluster A", "lat": 21.0500, "lon": 105.8500, "population_density_score": 0.99},
            {"candidate_id": "c2", "name": "Cluster A Duplicate", "lat": 21.0510, "lon": 105.8510, "population_density_score": 0.98},
            {"candidate_id": "c3", "name": "West", "lat": 21.0300, "lon": 105.7600, "population_density_score": 0.85},
            {"candidate_id": "c4", "name": "South", "lat": 20.9500, "lon": 105.8500, "population_density_score": 0.80},
            {"candidate_id": "c5", "name": "East", "lat": 21.0200, "lon": 105.9400, "population_density_score": 0.75},
            {"candidate_id": "c6", "name": "North", "lat": 21.1300, "lon": 105.8400, "population_density_score": 0.70},
        ]
    )
    stations_df = ref_df[["location_id", "sensor_id", "station_name", "station_type", "lat", "lon"]].drop_duplicates("sensor_id").rename(columns={"station_name": "name"})

    ranked = rank_optimal_station_locations(
        stations_df=stations_df,
        candidate_grid_df=candidates,
        config_path=cfg,
        gold_df=gold_df,
        track_b_model=model_b,
        top_k=5,
        active_sensor_ids=[1, 2],
    )

    assert len(ranked) == 5
    min_spacing = float(cfg["decision_engine"]["placement"]["min_spacing_km"])
    # Both Cluster A and Cluster A Duplicate cannot appear together
    assert not ({"Cluster A", "Cluster A Duplicate"}.issubset(set(ranked["name"])))
    for i in range(len(ranked)):
        for j in range(i + 1, len(ranked)):
            d = haversine_km(
                float(ranked.iloc[i]["lat"]),
                float(ranked.iloc[i]["lon"]),
                float(ranked.iloc[j]["lat"]),
                float(ranked.iloc[j]["lon"]),
            )
            assert d >= min_spacing


def test_adaptive_duty_cycle_safety_override() -> None:
    """Verify 100% of hours with pm25_raw >= 75.0 retain duty_ratio == 1.0."""
    ts_grid = pd.date_range("2026-02-01T00:00:00Z", periods=24, freq="1h", tz="UTC").astype(
        "datetime64[ns, UTC]"
    )
    rows = []
    for h_idx, ts in enumerate(ts_grid):
        # First 12h: steady low PM2.5 (~30.0) under RH 92% -> should activate 0.35 conservation after std window fills
        # Last 12h: high PM2.5 (80.0 >= 75.0) under RH 92% and zero volatility -> MUST stay at 1.0 duty_ratio
        pm = 30.0 if h_idx < 12 else 80.0
        rows.append(
            {
                "timestamp_utc": ts,
                "sensor_id": 14581375,
                "cohort": "cohort_active_2025_2026",
                "is_valid_hardware": True,
                "pm25_raw": pm,
                "temperature_2m": 20.0,
                "dew_point_2m": 19.0,
                "dew_point_depression": 1.0,
                "relative_humidity_2m": 92.0,
            }
        )
    df = pd.DataFrame(rows)
    res = compute_adaptive_duty_cycle(df, config="config.yaml", sensor_id=14581375)
    sched = res["schedule_df"]

    high_pm = sched[sched["pm25_raw"] >= 75.0]
    assert len(high_pm) == 12
    assert (high_pm["duty_ratio"] == 1.0).all()
    assert res["dragon_summary"]["high_pm25_full_duty_pct"] == 100.0
    assert res["dragon_summary"]["reduced_duty_hours"] > 0


def test_network_roi_savings_positive_and_consistent() -> None:
    """Verify 3-year ROI calculation yields positive savings, per-node metrics, and realistic scale."""
    roi = compute_network_roi(n_target_nodes=25, n_reference_anchors=5, config="config.yaml")
    assert roi["n_low_cost_nodes"] == 20
    assert roi["all_reference_total_3yr_usd"] > roi["hybrid_total_3yr_usd"]
    assert roi["reference_cost_per_node_3yr_usd"] > roi["hybrid_cost_per_node_3yr_usd"]
    assert roi["savings_usd"] > 0.0
    assert 0.0 < roi["savings_pct"] < 100.0
    assert roi["cost_efficiency_multiplier"] > 1.0
    assert 25 < roi["nodes_deployable_same_budget"] < 500


def test_greedy_placement_fixed_scale_monotonic_scores_and_expansion_active_spacing() -> None:
    """Verify locked iteration-0 uncertainty scale keeps priority_score monotonic and expansion avoids active sites."""
    cfg = load_config("config.yaml")
    plans = rank_optimal_station_locations(config_path=cfg, mode="both")
    assert isinstance(plans, dict)

    min_spacing = float(cfg["decision_engine"]["placement"]["min_spacing_km"])
    for mode_name, df_plan in plans.items():
        scores = df_plan["priority_score"].tolist()
        assert scores == sorted(scores, reverse=True), f"{mode_name} priority_score not monotonic: {scores}"
        for i in range(len(df_plan)):
            for j in range(i + 1, len(df_plan)):
                d = haversine_km(
                    float(df_plan.iloc[i]["lat"]),
                    float(df_plan.iloc[i]["lon"]),
                    float(df_plan.iloc[j]["lat"]),
                    float(df_plan.iloc[j]["lon"]),
                )
                assert d >= min_spacing

    # Expansion plan must enforce >= min_spacing_km from active reference stations too
    assert (plans["expansion"]["nearest_active_km"] >= min_spacing).all()


def test_inject_controlled_fault_detects_all_three_modes_without_mutating_source() -> None:
    """Verify inject_controlled_fault catches FLATLINE, SPIKE, DRIFT on copy only."""
    raw_df = _build_multi_station_fixture(hours=160)
    # Build clean baseline for sensor 3 (without preexisting faults)
    clean_df = raw_df[raw_df["sensor_id"].isin([1, 2, 3])].copy()
    mask_s3 = clean_df["sensor_id"] == 3
    clean_df.loc[mask_s3, "pm25_raw"] = 32.0 + (clean_df.loc[mask_s3].groupby("sensor_id").cumcount() % 5) * 1.5
    clean_df["is_pm25_out_of_range"] = False
    snapshot = clean_df.copy()

    res_flat = inject_controlled_fault(
        clean_df, fault_type="FLATLINE", start_idx=20, duration_hours=8, magnitude=42.0, target_sensor_id=3
    )
    assert res_flat["detected"] is True
    assert res_flat["status"] == "PASS"
    assert res_flat["detected_hours_count"] == 8
    assert res_flat["simulated_df"]["is_simulated_fault"].sum() == 8

    res_spike = inject_controlled_fault(
        clean_df, fault_type="SPIKE", start_idx=50, duration_hours=1, magnitude=400.0, target_sensor_id=3
    )
    assert res_spike["detected"] is True
    assert res_spike["status"] == "PASS"

    res_drift = inject_controlled_fault(
        clean_df, fault_type="DRIFT", start_idx=0, duration_hours=135, magnitude=60.0, target_sensor_id=3
    )
    assert res_drift["detected"] is True
    assert res_drift["status"] == "PASS"

    # Original DataFrame must remain untouched
    pd.testing.assert_frame_equal(clean_df, snapshot)


def test_simulate_degraded_api_mode_widens_intervals_without_crashing() -> None:
    """Verify DEGRADED_MODE handles missing weather/CAMS cleanly without crash or synthetic fallback."""
    cfg = load_config("config.yaml")
    cfg["calibration"]["lgbm_params"]["n_estimators"] = 10
    cfg["calibration"]["lgbm_params"]["min_child_samples"] = 2

    df = _build_multi_station_fixture(hours=40)
    single = df[df["sensor_id"] == 1].copy()
    feat_cols = ["pm25_raw", "temperature_2m", "relative_humidity_2m", "cams_pm2_5"]

    cal = ConformalQuantileCalibrator(cfg, track="A").fit(
        single, target_col="pm25_raw", feature_cols=feat_cols
    )
    row = single.tail(3).copy()
    res = simulate_degraded_api_mode(row, cal, missing_mode="weather_outage", config=cfg)

    assert res["status"] == "DEGRADED_MODE"
    assert res["crashed"] is False
    assert res["synthetic_fallback_used"] is False
    assert res["degraded_mean_width"] > res["normal_mean_width"]


def test_explain_single_hour_shap_matches_q50_prediction() -> None:
    """Verify single-hour TreeSHAP contributions + base_value equal raw q50 prediction."""
    cfg = load_config("config.yaml")
    cfg["calibration"]["lgbm_params"]["n_estimators"] = 15
    cfg["calibration"]["lgbm_params"]["min_child_samples"] = 2

    df = _build_multi_station_fixture(hours=40)
    single = df[df["sensor_id"] == 1].copy()
    single["dew_point_depression"] = single["temperature_2m"] - single["dew_point_2m"]
    feat_cols = ["temperature_2m", "relative_humidity_2m", "dew_point_depression", "cams_pm2_5"]

    cal = ConformalQuantileCalibrator(cfg, track="A").fit(
        single, target_col="pm25_raw", feature_cols=feat_cols
    )
    res = explain_single_hour_shap(cal, single.tail(1))

    contrib_sum = float(res["contributions_df"]["contribution_ugm3"].sum()) + float(res["base_value"])
    assert contrib_sum == pytest.approx(res["raw_q50_pred"], abs=1e-6)
    assert res["q50"] == pytest.approx(max(0.0, res["raw_q50_pred"]), abs=1e-6)


def test_streamlit_app_renders_all_five_screens_and_interactions() -> None:
    """Verify app.py renders Top Bar navigation across all 5 screens, ROI sub-tabs, and Stress Lab cleanly."""
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(app_path, default_timeout=45)
    at.run()
    assert not at.exception, f"AppTest raised exception on initial load: {at.exception}"
    assert len(at.subheader) >= 1
    assert len(at.sidebar) == 0
    nav_ctrl = at.segmented_control(key="nav_screen")
    assert len(nav_ctrl.options) == 5

    for screen_name in (
        "Hiệu chuẩn AI",
        "Chẩn đoán Lỗi",
        "Quy hoạch & ROI",
    ):
        at.segmented_control(key="nav_screen").set_value(screen_name).run()
        assert not at.exception, f"AppTest raised exception on screen '{screen_name}': {at.exception}"

    # Verify Screen 4 contains both sub-tabs (Placement Optimizer & ROI/Duty-Cycling)
    assert len(at.tabs) == 2

    # Navigate to Screen 5 (Stress Lab) via Top Bar and verify all 4 segmented modes + buttons
    at.segmented_control(key="nav_screen").set_value("Stress Lab").run()
    assert not at.exception, f"AppTest raised exception entering Stress Lab: {at.exception}"

    at.button(key="btn_random_window").click().run()
    assert not at.exception, f"AppTest raised exception on btn_random_window: {at.exception}"

    mode_buttons = [
        ("Tiêm Lỗi Cảm biến", ("btn_fault_inj",)),
        ("Tắt Trạm Đột Ngột", ("btn_blackout",)),
        ("Đứt API & Đo Tốc độ", ("btn_degraded", "btn_latency")),
    ]
    for mode_label, btn_keys in mode_buttons:
        at.segmented_control(key="stress_lab_mode").set_value(mode_label).run()
        assert not at.exception, f"AppTest raised exception switching Stress Lab to '{mode_label}': {at.exception}"
        for btn_key in btn_keys:
            at.button(key=btn_key).click().run()
            assert not at.exception, f"AppTest raised exception clicking {btn_key}: {at.exception}"


def test_ui_helpers_localization_and_resampling() -> None:
    """Verify Vietnamese feature dictionary, station name shortening, and display smoothing >21 days."""
    from src.ui_helpers import resample_for_display, shorten_station_name, translate_feature_name

    assert shorten_station_name("Số 1 đường Giải Phóng - phường Bạch Mai - ĐHBK") == "ĐHBK - Giải Phóng"
    assert shorten_station_name("Công viên Nhân Chính - Khuất Duy Tiến") == "CV Nhân Chính"
    assert shorten_station_name("Số 46, phố Lưu Quang Vũ") == "46 Lưu Quang Vũ"
    assert shorten_station_name("Minh Khai - Bắc Từ Liêm") == "Minh Khai (BTL)"

    cfg = load_config("config.yaml")
    all_features = set(cfg["calibration"]["track_a_features"]) | set(cfg["calibration"]["track_b_features"])
    for feat in all_features:
        label = translate_feature_name(feat)
        assert label != feat, f"Feature '{feat}' missing Vietnamese UI translation"

    ts = pd.date_range("2026-01-01", periods=60 * 24, freq="1h", tz="UTC")
    df_long = pd.DataFrame({"timestamp_utc": ts, "q50": 25.0, "relative_humidity_2m": 88.0})
    smoothed, label, step_h = resample_for_display(df_long, "Tự động làm mượt (6h/ngày)", ["q50", "relative_humidity_2m"])
    assert step_h == 6
    assert "6 giờ" in label
    assert len(smoothed) < len(df_long)

    hourly, h_label, h_step = resample_for_display(df_long, "Chi tiết từng giờ", ["q50", "relative_humidity_2m"])
    assert h_step == 1
    assert len(hourly) == len(df_long)

