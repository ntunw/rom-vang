"""Pydantic data contracts and status enumerations for Hanoi Air AI."""

from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field, field_validator


class SensorStatus(str, Enum):
    """Operational and diagnostic status of an air quality sensor."""

    HEALTHY = "HEALTHY"
    SUSPECT_DRIFT = "SUSPECT_DRIFT"
    FAULT_FLATLINE = "FAULT_FLATLINE"
    FAULT_SPIKE = "FAULT_SPIKE"
    OFFLINE = "OFFLINE"


class StationMeta(BaseModel):
    """Data contract for an OpenAQ v3 PM2.5 monitoring station sensor."""

    location_id: int = Field(..., ge=1, description="OpenAQ location identifier.")
    sensor_id: int = Field(..., ge=1, description="OpenAQ sensor identifier.")
    name: str = Field(..., min_length=1, description="Station or location name.")
    station_type: Literal["REFERENCE", "LOW_COST"] = Field(
        ...,
        description="Station classification derived from OpenAQ isMonitor flag.",
    )
    is_mobile: bool = Field(..., description="Whether the station is mobile.")
    lat: float = Field(..., ge=-90.0, le=90.0, description="Latitude in WGS84 degrees.")
    lon: float = Field(..., ge=-180.0, le=180.0, description="Longitude in WGS84 degrees.")
    first_utc: datetime | None = Field(
        default=None,
        description="Earliest measurement timestamp in UTC.",
    )
    last_utc: datetime | None = Field(
        default=None,
        description="Latest measurement timestamp in UTC.",
    )


class SilverHourlyRecord(BaseModel):
    """Data contract for a single hourly record in the Silver layer."""

    timestamp_utc: datetime = Field(..., description="Timezone-aware UTC observation timestamp.")
    sensor_id: int = Field(..., ge=1, description="OpenAQ sensor identifier.")
    location_id: int = Field(..., ge=1, description="OpenAQ location identifier.")
    station_name: str = Field(..., min_length=1, description="Station name.")
    station_type: Literal["REFERENCE", "LOW_COST"] = Field(..., description="Station category.")
    lat: float = Field(..., ge=-90.0, le=90.0, description="Latitude in WGS84 degrees.")
    lon: float = Field(..., ge=-180.0, le=180.0, description="Longitude in WGS84 degrees.")
    cohort: str = Field(..., min_length=1, description="Assigned audit cohort name.")
    pm25_raw: float | None = Field(default=None, description="Unaltered hourly PM2.5 value.")
    is_pm25_out_of_range: bool = Field(
        ...,
        description="Flag indicating pm25_raw falls outside configured [min_valid_pm25, max_valid_pm25].",
    )
    temperature_2m: float | None = None
    relative_humidity_2m: float | None = None
    dew_point_2m: float | None = None
    surface_pressure: float | None = None
    precipitation: float | None = None
    wind_speed_10m: float | None = None
    wind_direction_10m: float | None = None
    cams_pm2_5: float | None = None
    cams_pm10: float | None = None
    cams_dust: float | None = None
    cams_aerosol_optical_depth: float | None = None

    @field_validator("timestamp_utc")
    @classmethod
    def ensure_utc_timezone_aware(cls, value: datetime) -> datetime:
        """Ensure timestamp_utc is timezone-aware and normalized to UTC."""
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            raise ValueError("timestamp_utc must be timezone-aware UTC (offset 0).")
        return value.astimezone(timezone.utc)


def validate_silver_dataframe(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> None:
    """Validate structural, UTC timezone, key-uniqueness, and flag invariants on a Silver DataFrame.

    Args:
        df: Silver hourly DataFrame to validate.
        config: Optional parsed config dictionary for dynamic variable and threshold checks.

    Raises:
        ValueError: If any schema, timezone, uniqueness, or range-flag contract fails.
    """
    weather_cols = (
        list(config["apis"]["open_meteo_hourly_variables"])
        if config is not None
        else [
            "temperature_2m",
            "relative_humidity_2m",
            "dew_point_2m",
            "surface_pressure",
            "precipitation",
            "wind_speed_10m",
            "wind_direction_10m",
        ]
    )
    cams_cols = (
        [f"cams_{col}" for col in config["apis"]["open_meteo_cams_variables"]]
        if config is not None
        else [
            "cams_pm2_5",
            "cams_pm10",
            "cams_dust",
            "cams_aerosol_optical_depth",
        ]
    )

    required_cols = [
        "timestamp_utc",
        "sensor_id",
        "location_id",
        "station_name",
        "station_type",
        "lat",
        "lon",
        "cohort",
        "pm25_raw",
        "is_pm25_out_of_range",
        *weather_cols,
        *cams_cols,
    ]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Silver DataFrame is missing required columns: {missing_cols}")

    ts_dtype = df["timestamp_utc"].dtype
    if (
        not isinstance(ts_dtype, pd.DatetimeTZDtype)
        or str(ts_dtype.tz) != "UTC"
        or ts_dtype.unit != "ns"
    ):
        raise ValueError(
            f"timestamp_utc must have UTC timezone-aware dtype datetime64[ns, UTC], got {ts_dtype}."
        )

    if df.duplicated(subset=["sensor_id", "timestamp_utc"]).any():
        raise ValueError("Silver DataFrame contains duplicate (sensor_id, timestamp_utc) keys.")

    if not pd.api.types.is_bool_dtype(df["is_pm25_out_of_range"]):
        raise ValueError("is_pm25_out_of_range must have boolean dtype.")

    if config is not None and not df.empty:
        min_valid = float(config["quality_control"]["min_valid_pm25"])
        max_valid = float(config["quality_control"]["max_valid_pm25"])
        expected_flag = df["pm25_raw"].notna() & (
            (df["pm25_raw"] < min_valid) | (df["pm25_raw"] > max_valid)
        )
        if not (df["is_pm25_out_of_range"].astype(bool) == expected_flag).all():
            raise ValueError(
                "is_pm25_out_of_range flag does not match configured PM2.5 validity thresholds."
            )
