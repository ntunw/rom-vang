"""Real-data ingestion, hourly cohort fetching, and Silver dataset assembly."""

import argparse
import math
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv

from src import load_config
from src.schemas import StationMeta, validate_silver_dataframe

load_dotenv(override=False)

_EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle Haversine distance in kilometers between two WGS84 points."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * (math.sin(d_lambda / 2.0) ** 2)
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return _EARTH_RADIUS_KM * c


def _extract_utc_timestamp(dt_obj: dict[str, Any] | None) -> str | None:
    """Extract UTC timestamp string from an OpenAQ v3 DatetimeObject."""
    if not isinstance(dt_obj, dict):
        return None
    utc_value = dt_obj.get("utc")
    return str(utc_value) if utc_value is not None else None


def _to_utc_ns(series_or_values: Any) -> pd.Series:
    """Normalize datetime values strictly to timezone-aware datetime64[ns, UTC]."""
    return pd.to_datetime(series_or_values, utc=True).astype("datetime64[ns, UTC]")


def _normalize_iso_bound(value: str, end_of_day: bool = False) -> str:
    """Convert YYYY-MM-DD date strings to ISO-8601 UTC bounds; preserve full ISO timestamps."""
    stripped = value.strip()
    if len(stripped) == 10:
        suffix = "T23:59:59Z" if end_of_day else "T00:00:00Z"
        return f"{stripped}{suffix}"
    return stripped


def _request_with_backoff(
    session: requests.Session,
    url: str,
    params: dict[str, Any],
    headers: dict[str, str] | None,
    timeout: int,
    max_retries: int,
    backoff_base: float,
) -> requests.Response:
    """Perform HTTP GET with polite rate-limit handling and exponential backoff on 429/5xx."""
    for attempt in range(max_retries + 1):
        response = session.get(url, params=params, headers=headers, timeout=timeout)

        if response.status_code == 429 or 500 <= response.status_code < 600:
            if attempt >= max_retries:
                response.raise_for_status()

            retry_after = response.headers.get("Retry-After") or response.headers.get("X-Ratelimit-Reset")
            if retry_after is not None:
                try:
                    wait_seconds = max(1.0, float(retry_after) + 1.0)
                except ValueError:
                    wait_seconds = backoff_base * (2 ** attempt)
            else:
                wait_seconds = backoff_base * (2 ** attempt)

            time.sleep(wait_seconds)
            continue

        response.raise_for_status()

        remaining_hdr = response.headers.get("X-Ratelimit-Remaining")
        if remaining_hdr is not None:
            try:
                remaining = int(remaining_hdr)
                if remaining <= 1:
                    reset_hdr = response.headers.get("X-Ratelimit-Reset", "5")
                    wait_seconds = max(1.0, float(reset_hdr) + 0.5)
                    time.sleep(wait_seconds)
            except ValueError:
                pass

        return response

    raise RuntimeError(f"Exhausted retries requesting {url}")


def audit_hanoi_openaq_stations(config_path: str | Path = "config.yaml") -> pd.DataFrame:
    """Audit OpenAQ v3 PM2.5 stations within the configured Hanoi radius.

    Args:
        config_path: Path to the project YAML configuration file.

    Returns:
        DataFrame of validated PM2.5 station sensor metadata.

    Raises:
        ValueError: If ``OPENAQ_API_KEY`` is missing or empty.
        requests.HTTPError: If the OpenAQ API request fails.
    """
    api_key = os.getenv("OPENAQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "OPENAQ_API_KEY is missing. Set OPENAQ_API_KEY in environment or .env "
            "before calling audit_hanoi_openaq_stations()."
        )

    config = load_config(config_path)
    region_cfg = config["region"]
    apis_cfg = config["apis"]
    paths_cfg = config["paths"]
    target_param = str(config["project"]["target_parameter"]).lower()

    base_url = str(apis_cfg["openaq_base_url"]).rstrip("/")
    locations_url = f"{base_url}/locations"
    timeout = int(apis_cfg["request_timeout_seconds"])
    page_limit = int(apis_cfg["openaq_page_limit"])
    max_retries = int(apis_cfg["openaq_max_retries"])
    backoff_base = float(apis_cfg["openaq_backoff_base_seconds"])

    headers = {"X-API-Key": api_key}
    coordinates = f"{region_cfg['center_lat']},{region_cfg['center_lon']}"
    radius = int(region_cfg["radius_meters"])

    validated_rows: list[dict[str, Any]] = []
    page = 1

    with requests.Session() as session:
        while True:
            params = {
                "coordinates": coordinates,
                "radius": radius,
                "limit": page_limit,
                "page": page,
            }
            response = _request_with_backoff(
                session=session,
                url=locations_url,
                params=params,
                headers=headers,
                timeout=timeout,
                max_retries=max_retries,
                backoff_base=backoff_base,
            )
            payload = response.json()
            results = payload.get("results") or []

            if not results:
                break

            for loc in results:
                coords = loc.get("coordinates") or {}
                lat = coords.get("latitude")
                lon = coords.get("longitude")
                if lat is None or lon is None:
                    continue

                is_monitor = bool(loc.get("isMonitor", False))
                station_type = "REFERENCE" if is_monitor else "LOW_COST"
                is_mobile = bool(loc.get("isMobile", False))
                loc_first_utc = _extract_utc_timestamp(loc.get("datetimeFirst"))
                loc_last_utc = _extract_utc_timestamp(loc.get("datetimeLast"))

                for sensor in loc.get("sensors") or []:
                    param_info = sensor.get("parameter") or {}
                    param_name = str(param_info.get("name") or "").lower()
                    if param_name != target_param:
                        continue

                    sensor_first_utc = (
                        _extract_utc_timestamp(sensor.get("datetimeFirst")) or loc_first_utc
                    )
                    sensor_last_utc = (
                        _extract_utc_timestamp(sensor.get("datetimeLast")) or loc_last_utc
                    )

                    station = StationMeta(
                        location_id=loc["id"],
                        sensor_id=sensor["id"],
                        name=loc.get("name") or f"location_{loc['id']}",
                        station_type=station_type,
                        is_mobile=is_mobile,
                        lat=lat,
                        lon=lon,
                        first_utc=sensor_first_utc,
                        last_utc=sensor_last_utc,
                    )
                    validated_rows.append(station.model_dump())

            if len(results) < page_limit:
                break
            page += 1

    columns = list(StationMeta.model_fields.keys())
    df = pd.DataFrame(validated_rows, columns=columns)

    parquet_path = Path(paths_cfg["stations_audit_parquet"])
    csv_path = Path(paths_cfg["stations_audit_csv"])
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)

    return df


def _compute_overlap_days(
    first_a: pd.Timestamp | None,
    last_a: pd.Timestamp | None,
    first_b: pd.Timestamp | None,
    last_b: pd.Timestamp | None,
) -> float:
    """Compute estimated temporal overlap in days between two UTC intervals."""
    if pd.isna(first_a) or pd.isna(last_a) or pd.isna(first_b) or pd.isna(last_b):
        return 0.0
    overlap_start = max(first_a, first_b)
    overlap_end = min(last_a, last_b)
    if overlap_end <= overlap_start:
        return 0.0
    return (overlap_end - overlap_start).total_seconds() / 86400.0


def summarize_station_overlap(
    stations_df: pd.DataFrame,
    config_path: str | Path = "config.yaml",
) -> pd.DataFrame:
    """Summarize spatial distance and temporal overlap between LOW_COST and REFERENCE stations."""
    config = load_config(config_path)
    output_path = Path(config["paths"]["overlap_audit_csv"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = stations_df.copy()
    if "is_mobile" in df.columns:
        df = df[~df["is_mobile"].astype(bool)].copy()

    df["first_utc"] = pd.to_datetime(df["first_utc"], utc=True, errors="coerce")
    df["last_utc"] = pd.to_datetime(df["last_utc"], utc=True, errors="coerce")

    ref_df = df[df["station_type"] == "REFERENCE"].copy()
    low_cost_df = df[df["station_type"] == "LOW_COST"].copy()

    rows: list[dict[str, Any]] = []
    for _, lc_row in low_cost_df.iterrows():
        record = lc_row.to_dict()
        if ref_df.empty:
            record["nearest_ref_id"] = None
            record["nearest_ref_name"] = None
            record["nearest_ref_km"] = None
            record["overlap_days"] = 0.0
            rows.append(record)
            continue

        best_candidate: tuple[float, float, pd.Series] | None = None
        for _, ref_row in ref_df.iterrows():
            dist_km = haversine_km(
                float(lc_row["lat"]),
                float(lc_row["lon"]),
                float(ref_row["lat"]),
                float(ref_row["lon"]),
            )
            overlap = _compute_overlap_days(
                lc_row["first_utc"],
                lc_row["last_utc"],
                ref_row["first_utc"],
                ref_row["last_utc"],
            )
            if best_candidate is None or (
                dist_km < best_candidate[0]
                or (
                    math.isclose(dist_km, best_candidate[0], rel_tol=0.0, abs_tol=1e-9)
                    and overlap > best_candidate[1]
                )
            ):
                best_candidate = (dist_km, overlap, ref_row)

        assert best_candidate is not None
        best_dist, best_overlap, best_ref = best_candidate
        record["nearest_ref_id"] = int(best_ref["location_id"])
        record["nearest_ref_name"] = str(best_ref["name"])
        record["nearest_ref_km"] = round(best_dist, 3)
        record["overlap_days"] = round(best_overlap, 2)
        rows.append(record)

    base_cols = (
        list(stations_df.columns) if not stations_df.empty else list(StationMeta.model_fields.keys())
    )
    extra_cols = ["nearest_ref_id", "nearest_ref_name", "nearest_ref_km", "overlap_days"]
    out_cols = base_cols + [c for c in extra_cols if c not in base_cols]

    overlap_df = pd.DataFrame(rows, columns=out_cols)
    overlap_df.to_csv(output_path, index=False)
    return overlap_df


def verify_open_meteo_sample(
    start_date: str,
    end_date: str,
    config_path: str | Path = "config.yaml",
) -> pd.DataFrame:
    """Fetch an hourly meteorological sample from Open-Meteo Archive and save to Parquet."""
    config = load_config(config_path)
    region_cfg = config["region"]
    apis_cfg = config["apis"]
    paths_cfg = config["paths"]

    hourly_variables = list(apis_cfg["open_meteo_hourly_variables"])
    params = {
        "latitude": region_cfg["center_lat"],
        "longitude": region_cfg["center_lon"],
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(hourly_variables),
        "timezone": region_cfg["timezone"],
    }

    response = requests.get(
        str(apis_cfg["open_meteo_archive_url"]),
        params=params,
        timeout=int(apis_cfg["request_timeout_seconds"]),
    )
    response.raise_for_status()
    payload = response.json()

    hourly_data = payload.get("hourly")
    if not isinstance(hourly_data, dict) or "time" not in hourly_data:
        raise ValueError("Open-Meteo response is missing required 'hourly.time' payload.")

    df = pd.DataFrame(hourly_data)
    df["time"] = pd.to_datetime(df["time"])

    output_path = Path(paths_cfg["open_meteo_sample_parquet"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)

    return df


def fetch_openaq_sensor_hours(
    sensor_id: int,
    datetime_from: str,
    datetime_to: str,
    cohort: str = "default",
    config_path: str | Path = "config.yaml",
    use_cache: bool = True,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch raw hourly PM2.5 observations for one sensor from OpenAQ v3 ``/sensors/{id}/hours``.

    Caches raw sensor results to ``data/raw/sensors/sensor_{sensor_id}_{cohort}.parquet``
    with UTC timestamps normalized to ``datetime64[ns, UTC]`` and without interpolation.

    Args:
        sensor_id: OpenAQ sensor identifier.
        datetime_from: Start date (``YYYY-MM-DD``) or ISO-8601 UTC timestamp.
        datetime_to: End date (``YYYY-MM-DD``) or ISO-8601 UTC timestamp.
        cohort: Cohort label used for cache file naming.
        config_path: Path to the project YAML configuration file.
        use_cache: Whether to read from an existing cache Parquet file if available.
        session: Optional reusable ``requests.Session``.

    Returns:
        DataFrame with columns ``timestamp_utc``, ``sensor_id``, ``pm25_raw``,
        ``has_flags``, ``observed_count``, and ``percent_complete``.

    Raises:
        ValueError: If ``OPENAQ_API_KEY`` is missing or empty.
    """
    config = load_config(config_path)
    apis_cfg = config["apis"]
    paths_cfg = config["paths"]

    cache_dir = Path(paths_cfg["raw_sensors_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"sensor_{int(sensor_id)}_{cohort}.parquet"

    if use_cache and cache_path.is_file():
        cached_df = pd.read_parquet(cache_path)
        cached_df["timestamp_utc"] = _to_utc_ns(cached_df["timestamp_utc"])
        return cached_df

    api_key = os.getenv("OPENAQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "OPENAQ_API_KEY is missing. Set OPENAQ_API_KEY in environment or .env "
            "before calling fetch_openaq_sensor_hours()."
        )

    base_url = str(apis_cfg["openaq_base_url"]).rstrip("/")
    hours_url = f"{base_url}/sensors/{int(sensor_id)}/hours"
    timeout = int(apis_cfg["request_timeout_seconds"])
    page_limit = int(apis_cfg["openaq_hours_page_limit"])
    page_delay = float(apis_cfg["openaq_page_delay_seconds"])
    max_retries = int(apis_cfg["openaq_max_retries"])
    backoff_base = float(apis_cfg["openaq_backoff_base_seconds"])

    iso_from = _normalize_iso_bound(datetime_from, end_of_day=False)
    iso_to = _normalize_iso_bound(datetime_to, end_of_day=True)
    headers = {"X-API-Key": api_key}

    own_session = session is None
    active_session = session if session is not None else requests.Session()
    rows: list[dict[str, Any]] = []

    try:
        page = 1
        while True:
            if page > 1 and page_delay > 0:
                time.sleep(page_delay)

            params = {
                "datetime_from": iso_from,
                "datetime_to": iso_to,
                "limit": page_limit,
                "page": page,
            }
            response = _request_with_backoff(
                session=active_session,
                url=hours_url,
                params=params,
                headers=headers,
                timeout=timeout,
                max_retries=max_retries,
                backoff_base=backoff_base,
            )
            payload = response.json()
            results = payload.get("results") or []
            if not results:
                break

            for item in results:
                period = item.get("period") or {}
                ts_str = _extract_utc_timestamp(period.get("datetimeFrom"))
                if ts_str is None:
                    continue

                raw_val = item.get("value")
                flag_info = item.get("flagInfo") or {}
                coverage = item.get("coverage") or {}

                rows.append(
                    {
                        "timestamp_utc": ts_str,
                        "sensor_id": int(sensor_id),
                        "pm25_raw": float(raw_val) if raw_val is not None else float("nan"),
                        "has_flags": bool(flag_info.get("hasFlags", False)),
                        "observed_count": coverage.get("observedCount"),
                        "percent_complete": coverage.get("percentComplete"),
                    }
                )

            if len(results) < page_limit:
                break
            page += 1
    finally:
        if own_session:
            active_session.close()

    if rows:
        df = pd.DataFrame(rows)
        df["timestamp_utc"] = _to_utc_ns(df["timestamp_utc"])
        df["sensor_id"] = df["sensor_id"].astype("int64")
        df["pm25_raw"] = df["pm25_raw"].astype("float64")
        df["has_flags"] = df["has_flags"].astype("bool")
        df["observed_count"] = pd.to_numeric(df["observed_count"], errors="coerce").astype("Int64")
        df["percent_complete"] = pd.to_numeric(df["percent_complete"], errors="coerce").astype("float64")
        df = (
            df.drop_duplicates(subset=["timestamp_utc"], keep="first")
            .sort_values("timestamp_utc")
            .reset_index(drop=True)
        )
    else:
        df = pd.DataFrame(
            {
                "timestamp_utc": pd.Series(dtype="datetime64[ns, UTC]"),
                "sensor_id": pd.Series(dtype="int64"),
                "pm25_raw": pd.Series(dtype="float64"),
                "has_flags": pd.Series(dtype="bool"),
                "observed_count": pd.Series(dtype="Int64"),
                "percent_complete": pd.Series(dtype="float64"),
            }
        )

    df.to_parquet(cache_path, index=False)
    return df


def _fetch_open_meteo_chunked(
    base_url: str,
    variables: list[str],
    start_date: str,
    end_date: str,
    output_path: Path,
    config: dict[str, Any],
    column_prefix: str = "",
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch Open-Meteo hourly time series in date chunks with UTC normalization."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if use_cache and output_path.is_file():
        cached_df = pd.read_parquet(output_path)
        cached_df["timestamp_utc"] = _to_utc_ns(cached_df["timestamp_utc"])
        return cached_df

    region_cfg = config["region"]
    apis_cfg = config["apis"]
    timeout = int(apis_cfg["request_timeout_seconds"])
    chunk_days = int(apis_cfg["open_meteo_chunk_days"])
    max_retries = int(apis_cfg["openaq_max_retries"])
    backoff_base = float(apis_cfg["openaq_backoff_base_seconds"])

    start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
    end_dt = datetime.strptime(end_date, "%Y-%m-%d").date()
    if end_dt < start_dt:
        raise ValueError(f"end_date ({end_date}) must not precede start_date ({start_date}).")

    chunk_frames: list[pd.DataFrame] = []
    with requests.Session() as session:
        cursor = start_dt
        while cursor <= end_dt:
            chunk_end = min(end_dt, cursor + timedelta(days=chunk_days - 1))
            params = {
                "latitude": region_cfg["center_lat"],
                "longitude": region_cfg["center_lon"],
                "start_date": cursor.isoformat(),
                "end_date": chunk_end.isoformat(),
                "hourly": ",".join(variables),
                "timezone": "UTC",
            }
            response = _request_with_backoff(
                session=session,
                url=base_url,
                params=params,
                headers=None,
                timeout=timeout,
                max_retries=max_retries,
                backoff_base=backoff_base,
            )
            payload = response.json()
            hourly_data = payload.get("hourly")
            if not isinstance(hourly_data, dict) or "time" not in hourly_data:
                raise ValueError(
                    f"Open-Meteo response from {base_url} missing 'hourly.time' for "
                    f"{cursor.isoformat()}..{chunk_end.isoformat()}."
                )

            chunk_df = pd.DataFrame(hourly_data)
            chunk_df["timestamp_utc"] = _to_utc_ns(chunk_df["time"])
            chunk_df = chunk_df.drop(columns=["time"])

            if column_prefix:
                rename_map = {col: f"{column_prefix}{col}" for col in variables if col in chunk_df.columns}
                chunk_df = chunk_df.rename(columns=rename_map)

            chunk_frames.append(chunk_df)
            cursor = chunk_end + timedelta(days=1)

    full_df = pd.concat(chunk_frames, ignore_index=True)
    ordered_cols = ["timestamp_utc"] + [
        f"{column_prefix}{col}" if column_prefix else col for col in variables
    ]
    full_df = (
        full_df.loc[:, ordered_cols]
        .drop_duplicates(subset=["timestamp_utc"], keep="first")
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )
    full_df["timestamp_utc"] = _to_utc_ns(full_df["timestamp_utc"])

    full_df.to_parquet(output_path, index=False)
    return full_df


def fetch_open_meteo_weather_utc(
    start_date: str,
    end_date: str,
    config_path: str | Path = "config.yaml",
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch Open-Meteo historical hourly weather normalized to UTC and save to Parquet."""
    config = load_config(config_path)
    return _fetch_open_meteo_chunked(
        base_url=str(config["apis"]["open_meteo_archive_url"]),
        variables=list(config["apis"]["open_meteo_hourly_variables"]),
        start_date=start_date,
        end_date=end_date,
        output_path=Path(config["paths"]["weather_utc_parquet"]),
        config=config,
        column_prefix="",
        use_cache=use_cache,
    )


def fetch_open_meteo_cams_utc(
    start_date: str,
    end_date: str,
    config_path: str | Path = "config.yaml",
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch Open-Meteo CAMS historical air quality normalized to UTC and save to Parquet."""
    config = load_config(config_path)
    return _fetch_open_meteo_chunked(
        base_url=str(config["apis"]["open_meteo_air_quality_url"]),
        variables=list(config["apis"]["open_meteo_cams_variables"]),
        start_date=start_date,
        end_date=end_date,
        output_path=Path(config["paths"]["cams_utc_parquet"]),
        config=config,
        column_prefix="cams_",
        use_cache=use_cache,
    )


def assemble_silver_dataframe(
    sensor_frames: list[pd.DataFrame],
    stations_meta_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    cams_df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Merge raw sensor hours, station metadata, UTC weather, and UTC CAMS into Silver schema."""
    weather_cols = list(config["apis"]["open_meteo_hourly_variables"])
    cams_cols = [f"cams_{col}" for col in config["apis"]["open_meteo_cams_variables"]]

    non_empty_frames = [df for df in sensor_frames if not df.empty]
    if non_empty_frames:
        pm_df = pd.concat(non_empty_frames, ignore_index=True)
    else:
        pm_df = pd.DataFrame(
            {
                "timestamp_utc": pd.Series(dtype="datetime64[ns, UTC]"),
                "sensor_id": pd.Series(dtype="int64"),
                "cohort": pd.Series(dtype="object"),
                "pm25_raw": pd.Series(dtype="float64"),
                "has_flags": pd.Series(dtype="bool"),
                "observed_count": pd.Series(dtype="Int64"),
                "percent_complete": pd.Series(dtype="float64"),
            }
        )

    pm_df["timestamp_utc"] = _to_utc_ns(pm_df["timestamp_utc"])
    pm_df["sensor_id"] = pm_df["sensor_id"].astype("int64")

    meta_subset = (
        stations_meta_df.loc[
            :,
            ["sensor_id", "location_id", "name", "station_type", "lat", "lon"],
        ]
        .rename(columns={"name": "station_name"})
        .drop_duplicates(subset=["sensor_id"], keep="first")
    )
    meta_subset["sensor_id"] = meta_subset["sensor_id"].astype("int64")

    missing_sensors = sorted(set(pm_df["sensor_id"]) - set(meta_subset["sensor_id"]))
    if missing_sensors:
        raise ValueError(f"Missing station metadata for sensor_ids: {missing_sensors}")

    wx = weather_df.copy()
    wx["timestamp_utc"] = _to_utc_ns(wx["timestamp_utc"])
    wx = wx.drop_duplicates(subset=["timestamp_utc"], keep="first")

    cams = cams_df.copy()
    cams["timestamp_utc"] = _to_utc_ns(cams["timestamp_utc"])
    cams = cams.drop_duplicates(subset=["timestamp_utc"], keep="first")

    silver_df = pm_df.merge(meta_subset, on="sensor_id", how="left")
    silver_df = silver_df.merge(wx, on="timestamp_utc", how="left")
    silver_df = silver_df.merge(cams, on="timestamp_utc", how="left")

    silver_df = (
        silver_df.drop_duplicates(subset=["sensor_id", "timestamp_utc"], keep="first")
        .sort_values(["sensor_id", "timestamp_utc"])
        .reset_index(drop=True)
    )
    silver_df["timestamp_utc"] = _to_utc_ns(silver_df["timestamp_utc"])

    min_valid_pm25 = float(config["quality_control"]["min_valid_pm25"])
    max_valid_pm25 = float(config["quality_control"]["max_valid_pm25"])
    silver_df["is_pm25_out_of_range"] = (
        silver_df["pm25_raw"].notna()
        & ((silver_df["pm25_raw"] < min_valid_pm25) | (silver_df["pm25_raw"] > max_valid_pm25))
    ).astype("bool")

    ordered_cols = [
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
        "has_flags",
        "observed_count",
        "percent_complete",
        *weather_cols,
        *cams_cols,
    ]
    existing_ordered_cols = [col for col in ordered_cols if col in silver_df.columns]
    silver_df = silver_df.loc[:, existing_ordered_cols]

    validate_silver_dataframe(silver_df, config=config)
    return silver_df


def build_silver_dataset(
    config_path: str | Path = "config.yaml",
    use_cache: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch cohort sensor hours, weather UTC, and CAMS UTC, and build Silver Parquet + audit CSV."""
    config = load_config(config_path)
    paths_cfg = config["paths"]
    apis_cfg = config["apis"]
    cohorts_cfg = config["cohorts"]
    cams_cols = [f"cams_{col}" for col in apis_cfg["open_meteo_cams_variables"]]

    stations_parquet = Path(paths_cfg["stations_audit_parquet"])
    if stations_parquet.is_file():
        stations_meta_df = pd.read_parquet(stations_parquet)
    else:
        stations_meta_df = audit_hanoi_openaq_stations(config_path)

    full_start = str(apis_cfg["open_meteo_full_start_date"])
    full_end = str(apis_cfg["open_meteo_full_end_date"])

    weather_df = fetch_open_meteo_weather_utc(
        start_date=full_start,
        end_date=full_end,
        config_path=config_path,
        use_cache=use_cache,
    )
    cams_df = fetch_open_meteo_cams_utc(
        start_date=full_start,
        end_date=full_end,
        config_path=config_path,
        use_cache=use_cache,
    )

    sensor_frames: list[pd.DataFrame] = []
    cohort_windows: dict[tuple[str, int], tuple[pd.Timestamp, pd.Timestamp, int]] = {}

    with requests.Session() as session:
        for cohort_name, cohort_spec in cohorts_cfg.items():
            start_date = str(cohort_spec["start_date"])
            end_date = str(cohort_spec["end_date"])
            start_ts = pd.Timestamp(f"{start_date}T00:00:00Z")
            end_ts = pd.Timestamp(f"{end_date}T23:59:59Z")
            expected_hours = int((end_ts.floor("h") - start_ts.floor("h")).total_seconds() // 3600) + 1

            for raw_sensor_id in cohort_spec["sensor_ids"]:
                sensor_id = int(raw_sensor_id)
                cohort_windows[(cohort_name, sensor_id)] = (start_ts, end_ts, expected_hours)

                sensor_df = fetch_openaq_sensor_hours(
                    sensor_id=sensor_id,
                    datetime_from=start_date,
                    datetime_to=end_date,
                    cohort=cohort_name,
                    config_path=config_path,
                    use_cache=use_cache,
                    session=session,
                )
                if not sensor_df.empty:
                    mask = (sensor_df["timestamp_utc"] >= start_ts) & (
                        sensor_df["timestamp_utc"] <= end_ts
                    )
                    sensor_df = sensor_df.loc[mask].copy()
                sensor_df["cohort"] = cohort_name
                sensor_frames.append(sensor_df)

    silver_df = assemble_silver_dataframe(
        sensor_frames=sensor_frames,
        stations_meta_df=stations_meta_df,
        weather_df=weather_df,
        cams_df=cams_df,
        config=config,
    )

    silver_path = Path(paths_cfg["silver_hourly_parquet"])
    silver_path.parent.mkdir(parents=True, exist_ok=True)
    silver_df.to_parquet(silver_path, index=False)

    meta_lookup = (
        stations_meta_df.drop_duplicates(subset=["sensor_id"], keep="first")
        .set_index("sensor_id")
    )

    audit_rows: list[dict[str, Any]] = []
    for cohort_name, cohort_spec in cohorts_cfg.items():
        for raw_sensor_id in cohort_spec["sensor_ids"]:
            sensor_id = int(raw_sensor_id)
            start_ts, end_ts, expected_hours = cohort_windows[(cohort_name, sensor_id)]
            meta_row = meta_lookup.loc[sensor_id]
            sub = silver_df[
                (silver_df["cohort"] == cohort_name) & (silver_df["sensor_id"] == sensor_id)
            ]
            actual_rows = len(sub)
            completeness_pct = round((actual_rows / expected_hours) * 100.0, 2) if expected_hours > 0 else 0.0

            if actual_rows > 0:
                first_obs_utc = sub["timestamp_utc"].min().isoformat()
                last_obs_utc = sub["timestamp_utc"].max().isoformat()
                out_of_range_count = int(sub["is_pm25_out_of_range"].sum())
                valid_pm = sub["pm25_raw"].dropna()
                pm25_p50 = round(float(valid_pm.quantile(0.50)), 3) if not valid_pm.empty else None
                pm25_p95 = round(float(valid_pm.quantile(0.95)), 3) if not valid_pm.empty else None
                pm25_max = round(float(valid_pm.max()), 3) if not valid_pm.empty else None
                cams_missing_pct = round(float(sub[cams_cols].isna().mean().mean() * 100.0), 2)
            else:
                first_obs_utc = None
                last_obs_utc = None
                out_of_range_count = 0
                pm25_p50 = None
                pm25_p95 = None
                pm25_max = None
                cohort_cams = cams_df[
                    (cams_df["timestamp_utc"] >= start_ts) & (cams_df["timestamp_utc"] <= end_ts)
                ]
                cams_missing_pct = (
                    round(float(cohort_cams[cams_cols].isna().mean().mean() * 100.0), 2)
                    if not cohort_cams.empty
                    else 100.0
                )

            audit_rows.append(
                {
                    "cohort": cohort_name,
                    "sensor_id": sensor_id,
                    "station_name": str(meta_row["name"]),
                    "station_type": str(meta_row["station_type"]),
                    "first_obs_utc": first_obs_utc,
                    "last_obs_utc": last_obs_utc,
                    "actual_rows": actual_rows,
                    "expected_hours": expected_hours,
                    "completeness_pct": completeness_pct,
                    "out_of_range_count": out_of_range_count,
                    "pm25_p50": pm25_p50,
                    "pm25_p95": pm25_p95,
                    "pm25_max": pm25_max,
                    "cams_missing_pct": cams_missing_pct,
                }
            )

    audit_df = pd.DataFrame(audit_rows)
    audit_path = Path(paths_cfg["completeness_audit_csv"])
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_df.to_csv(audit_path, index=False)

    return silver_df, audit_df


def _run_station_audit_cli() -> None:
    """Run initial Hanoi OpenAQ station audit and Open-Meteo sample check."""
    cfg = load_config("config.yaml")
    rh_threshold = float(cfg["quality_control"]["high_humidity_threshold"])
    hourly_vars = list(cfg["apis"]["open_meteo_hourly_variables"])

    print("=== [1] OPENAQ v3 HANOI PM2.5 STATION AUDIT ===")
    stations_df = audit_hanoi_openaq_stations("config.yaml")
    overlap_df = summarize_station_overlap(stations_df, config_path="config.yaml")

    print("\n--- Station count by station_type ---")
    print(stations_df["station_type"].value_counts(dropna=False).to_string())

    ref_stations = stations_df[stations_df["station_type"] == "REFERENCE"].copy()
    print(f"\n--- All REFERENCE stations ({len(ref_stations)}) ---")
    print(ref_stations.to_string(index=False) if not ref_stations.empty else "No REFERENCE stations found.")

    print("\n--- Top 20 LOW_COST stationary stations by latest last_utc ---")
    if overlap_df.empty:
        print("No stationary LOW_COST stations found.")
    else:
        top_low_cost = (
            overlap_df.sort_values("last_utc", ascending=False, na_position="last")
            .head(20)
            .loc[
                :,
                [
                    "location_id",
                    "sensor_id",
                    "name",
                    "lat",
                    "lon",
                    "first_utc",
                    "last_utc",
                    "nearest_ref_id",
                    "nearest_ref_name",
                    "nearest_ref_km",
                    "overlap_days",
                ],
            ]
        )
        print(top_low_cost.to_string(index=False))

    print("\n=== [2] OPEN-METEO ARCHIVE SAMPLE (2026-02-01 to 2026-03-31) ===")
    weather_df = verify_open_meteo_sample(
        start_date="2026-02-01",
        end_date="2026-03-31",
        config_path="config.yaml",
    )
    total_hours = len(weather_df)
    missing_pct_overall = float(weather_df[hourly_vars].isna().mean().mean() * 100.0) if total_hours > 0 else 0.0
    high_rh_count = int((weather_df["relative_humidity_2m"] >= rh_threshold).sum()) if total_hours > 0 else 0
    high_rh_pct = (high_rh_count / total_hours * 100.0) if total_hours > 0 else 0.0

    print(f"Total hourly records: {total_hours}")
    print(f"Overall missing rate across weather variables: {missing_pct_overall:.2f}%")
    for col in hourly_vars:
        col_missing_pct = float(weather_df[col].isna().mean() * 100.0) if total_hours > 0 else 0.0
        print(f"  - {col}: {col_missing_pct:.2f}%")
    print(f"Hours with relative_humidity_2m >= {rh_threshold}%: {high_rh_count}/{total_hours} ({high_rh_pct:.2f}%)")


def _run_silver_pipeline_cli(use_cache: bool = True) -> None:
    """Build Silver hourly dataset and print completeness, missingness, and Dragon overlap stats."""
    cfg = load_config("config.yaml")
    weather_cols = list(cfg["apis"]["open_meteo_hourly_variables"])
    cams_cols = [f"cams_{col}" for col in cfg["apis"]["open_meteo_cams_variables"]]

    silver_df, audit_df = build_silver_dataset(config_path="config.yaml", use_cache=use_cache)

    print("=== [1] COMPLETENESS AUDIT (data/silver/completeness_audit.csv) ===")
    print(audit_df.to_string(index=False))

    print("\n=== [2] SILVER DATASET SUMMARY ===")
    print(f"Total rows in hanoi_hourly_silver.parquet: {len(silver_df)}")
    print(f"timestamp_utc dtype: {silver_df['timestamp_utc'].dtype}")

    print("\n--- Missing rate (%) for Weather columns ---")
    for col in weather_cols:
        pct = float(silver_df[col].isna().mean() * 100.0) if len(silver_df) > 0 else 0.0
        print(f"  - {col}: {pct:.2f}%")

    print("\n--- Missing rate (%) for CAMS columns ---")
    for col in cams_cols:
        pct = float(silver_df[col].isna().mean() * 100.0) if len(silver_df) > 0 else 0.0
        print(f"  - {col}: {pct:.2f}%")

    print("\n=== [3] DRAGON (14581375) EXACT HOURLY OVERLAP WITH 5 ACTIVE REFERENCE STATIONS (2025-2026) ===")
    cohort_active = silver_df[silver_df["cohort"] == "cohort_active_2025_2026"]
    dragon_rows = cohort_active[cohort_active["sensor_id"] == 14581375]
    dragon_ts_all = set(dragon_rows["timestamp_utc"])
    dragon_ts_valid = set(
        dragon_rows.loc[dragon_rows["pm25_raw"].notna() & ~dragon_rows["is_pm25_out_of_range"], "timestamp_utc"]
    )
    print(f"Dragon total hourly timestamps in cohort_active_2025_2026: {len(dragon_ts_all)} (valid in-range: {len(dragon_ts_valid)})")

    active_ref_ids = [
        int(sid) for sid in cfg["cohorts"]["cohort_active_2025_2026"]["sensor_ids"] if int(sid) != 14581375
    ]
    union_any_ref_all: set[pd.Timestamp] = set()
    union_any_ref_valid: set[pd.Timestamp] = set()

    for ref_id in active_ref_ids:
        ref_rows = cohort_active[cohort_active["sensor_id"] == ref_id]
        ref_name = ref_rows["station_name"].iloc[0] if not ref_rows.empty else "UNKNOWN"
        ref_ts_all = set(ref_rows["timestamp_utc"])
        ref_ts_valid = set(
            ref_rows.loc[ref_rows["pm25_raw"].notna() & ~ref_rows["is_pm25_out_of_range"], "timestamp_utc"]
        )
        overlap_all = len(dragon_ts_all & ref_ts_all)
        overlap_valid = len(dragon_ts_valid & ref_ts_valid)
        union_any_ref_all |= ref_ts_all
        union_any_ref_valid |= ref_ts_valid
        print(
            f"  - Reference {ref_id} ({ref_name}): "
            f"exact_matching_hours={overlap_all}, valid_in_range_matching_hours={overlap_valid}"
        )

    print(
        f"  => Union across all 5 active reference stations: "
        f"exact_matching_hours={len(dragon_ts_all & union_any_ref_all)}, "
        f"valid_in_range_matching_hours={len(dragon_ts_valid & union_any_ref_valid)}"
    )


if __name__ == "__main__":
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 100)

    parser = argparse.ArgumentParser(description="Hanoi Air AI real-data ingestion CLI")
    parser.add_argument(
        "--step",
        choices=["audit", "silver"],
        default="silver",
        help="Pipeline stage to execute (default: silver).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Re-download raw files instead of reusing cached Parquet files.",
    )
    args = parser.parse_args()

    if args.step == "audit":
        _run_station_audit_cli()
    else:
        _run_silver_pipeline_cli(use_cache=not args.no_cache)
