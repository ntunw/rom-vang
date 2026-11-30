"""Conformalized Quantile Regression (CQR) calibration and spatial estimation engine."""

import json
import time
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import load_config


def _resolve_config(config: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Load YAML config from path or return existing dictionary."""
    if isinstance(config, dict):
        return config
    return load_config(config)


def _to_utc_ns(values: Any) -> pd.Series:
    """Normalize timestamps strictly to datetime64[ns, UTC]."""
    return pd.to_datetime(values, utc=True).astype("datetime64[ns, UTC]")


def validate_track_a_features(feature_cols: list[str]) -> list[str]:
    """Enforce Track A feature whitelist: forbid any reference-neighbor columns."""
    forbidden = [
        col
        for col in feature_cols
        if col.startswith("ref_") or col == "active_ref_neighbors_count"
    ]
    if forbidden:
        raise ValueError(
            f"Track A feature whitelist violation: forbidden reference columns found: {forbidden}"
        )
    return list(feature_cols)


def validate_track_b_features(feature_cols: list[str]) -> list[str]:
    """Enforce Track B feature whitelist: forbid target PM2.5 columns and raw lat/lon coordinates."""
    forbidden = [
        col
        for col in feature_cols
        if col in {"lat", "lon", "pm25_raw", "pm25_minus_cams"}
        or col.startswith("pm25_lag_")
        or col.startswith("pm25_roll_")
        or col.startswith("pm25_x_")
    ]
    if forbidden:
        raise ValueError(
            f"Track B feature whitelist violation: forbidden target/coordinate columns found: {forbidden}"
        )
    return list(feature_cols)


def prepare_track_b_features(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Compute generalized Track B spatial/urban features on a DataFrame copy without raw lat/lon in X."""
    out = df.copy()
    region_cfg = config["region"]
    center_lat = float(region_cfg["center_lat"])
    center_lon = float(region_cfg["center_lon"])

    if "lat" in out.columns and "lon" in out.columns:
        lat_rad = np.deg2rad(out["lat"].to_numpy(dtype="float64"))
        lon_rad = np.deg2rad(out["lon"].to_numpy(dtype="float64"))
        c_lat_rad = np.deg2rad(center_lat)
        c_lon_rad = np.deg2rad(center_lon)
        d_lat = lat_rad - c_lat_rad
        d_lon = lon_rad - c_lon_rad
        a = np.sin(d_lat / 2.0) ** 2 + np.cos(c_lat_rad) * np.cos(lat_rad) * (np.sin(d_lon / 2.0) ** 2)
        c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(np.maximum(0.0, 1.0 - a)))
        out["dist_to_center_km"] = 6371.0088 * c

    if "cams_pm2_5" in out.columns and "ref_idw_pm25" in out.columns:
        out["cams_minus_idw"] = out["cams_pm2_5"].astype("float64") - out["ref_idw_pm25"].astype("float64")

    if "ref_nearest_pm25" in out.columns and "ref_idw_pm25" in out.columns:
        out["ref_nearest_minus_idw"] = (
            out["ref_nearest_pm25"].astype("float64") - out["ref_idw_pm25"].astype("float64")
        )

    return out


def temporal_two_way_split(
    df: pd.DataFrame,
    train_ratio: float = 0.80,
    time_col: str = "timestamp_utc",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronologically split df on unique timestamps so train_max < cal_min strictly."""
    ts = _to_utc_ns(df[time_col])
    unique_ts = np.sort(ts.unique())
    if len(unique_ts) < 2:
        raise ValueError("At least 2 distinct timestamps are required for temporal splitting.")

    cut_idx = max(1, min(len(unique_ts) - 1, int(len(unique_ts) * train_ratio)))
    cut_ts = unique_ts[cut_idx - 1]

    train_df = df.loc[ts <= cut_ts].copy()
    cal_df = df.loc[ts > cut_ts].copy()
    if train_df.empty or cal_df.empty:
        raise ValueError("Temporal two-way split produced an empty partition.")
    if not (train_df[time_col].max() < cal_df[time_col].min()):
        raise AssertionError("Temporal ordering violated: train_max >= cal_min.")
    return train_df, cal_df


def temporal_three_way_split(
    df: pd.DataFrame,
    train_ratio: float = 0.60,
    cal_ratio: float = 0.20,
    time_col: str = "timestamp_utc",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronologically split df on unique timestamps so train_max < cal_min and cal_max < test_min."""
    ts = _to_utc_ns(df[time_col])
    unique_ts = np.sort(ts.unique())
    if len(unique_ts) < 3:
        raise ValueError("At least 3 distinct timestamps are required for 3-way temporal splitting.")

    i1 = max(1, min(len(unique_ts) - 2, int(len(unique_ts) * train_ratio)))
    i2 = max(i1 + 1, min(len(unique_ts) - 1, int(len(unique_ts) * (train_ratio + cal_ratio))))

    t1 = unique_ts[i1 - 1]
    t2 = unique_ts[i2 - 1]

    train_df = df.loc[ts <= t1].copy()
    cal_df = df.loc[(ts > t1) & (ts <= t2)].copy()
    test_df = df.loc[ts > t2].copy()

    if train_df.empty or cal_df.empty or test_df.empty:
        raise ValueError("Temporal three-way split produced an empty partition.")
    if not (train_df[time_col].max() < cal_df[time_col].min()):
        raise AssertionError("Temporal ordering violated: train_max >= cal_min.")
    if not (cal_df[time_col].max() < test_df[time_col].min()):
        raise AssertionError("Temporal ordering violated: cal_max >= test_min.")
    return train_df, cal_df, test_df


def _build_ridge_pipeline(ridge_alpha: float) -> Pipeline:
    """Create median-imputing standardized Ridge regression baseline pipeline."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=ridge_alpha)),
        ]
    )


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    q10: np.ndarray | pd.Series | None = None,
    q90: np.ndarray | pd.Series | None = None,
) -> dict[str, float | int | None]:
    """Compute MAE, RMSE, R2, Bias, and optional conformal interval coverage/width."""
    yt = np.asarray(y_true, dtype="float64")
    yp = np.asarray(y_pred, dtype="float64")
    valid = ~np.isnan(yt) & ~np.isnan(yp)
    yt = yt[valid]
    yp = yp[valid]

    if len(yt) == 0:
        return {
            "n_samples": 0,
            "mae": None,
            "rmse": None,
            "r2": None,
            "bias": None,
            "coverage_pct": None,
            "mean_width": None,
        }

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if len(yt) >= 2 and np.var(yt) > 0 else None
    bias = float(np.mean(yp - yt))

    coverage_pct: float | None = None
    mean_width: float | None = None
    if q10 is not None and q90 is not None:
        lo = np.asarray(q10, dtype="float64")[valid]
        hi = np.asarray(q90, dtype="float64")[valid]
        coverage_pct = round(float(np.mean((yt >= lo) & (yt <= hi)) * 100.0), 2)
        mean_width = round(float(np.mean(hi - lo)), 3)

    return {
        "n_samples": int(len(yt)),
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "r2": round(r2, 4) if r2 is not None else None,
        "bias": round(bias, 3),
        "coverage_pct": coverage_pct,
        "mean_width": mean_width,
    }


def check_retrain_required(
    y_true: np.ndarray | pd.Series,
    q10: np.ndarray | pd.Series,
    q90: np.ndarray | pd.Series,
    timestamps: pd.Series | np.ndarray,
    window_days: int = 14,
    min_coverage: float = 0.65,
    max_coverage: float = 0.95,
) -> dict[str, Any]:
    """Monitor rolling coverage over ``window_days`` and raise RETRAIN_REQUIRED if out of bounds."""
    df = pd.DataFrame(
        {
            "timestamp_utc": _to_utc_ns(timestamps),
            "y_true": np.asarray(y_true, dtype="float64"),
            "q10": np.asarray(q10, dtype="float64"),
            "q90": np.asarray(q90, dtype="float64"),
        }
    ).dropna(subset=["timestamp_utc", "y_true", "q10", "q90"])

    if df.empty:
        return {
            "status": "RETRAIN_REQUIRED",
            "retrain_required": True,
            "latest_window_coverage": 0.0,
            "min_rolling_coverage": 0.0,
            "max_rolling_coverage": 0.0,
            "window_days": int(window_days),
            "min_threshold": float(min_coverage),
            "max_threshold": float(max_coverage),
            "n_latest_window": 0,
        }

    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    df["covered"] = ((df["y_true"] >= df["q10"]) & (df["y_true"] <= df["q90"])).astype("float64")

    latest_ts = df["timestamp_utc"].max()
    cutoff_ts = latest_ts - pd.Timedelta(days=int(window_days))
    latest_slice = df.loc[df["timestamp_utc"] > cutoff_ts]
    if latest_slice.empty:
        latest_slice = df

    latest_cov = float(latest_slice["covered"].mean())

    ts_indexed = df.set_index("timestamp_utc")["covered"]
    rolling_cov = ts_indexed.rolling(f"{int(window_days)}D", min_periods=1).mean()

    retrain_flag = bool(latest_cov < min_coverage or latest_cov > max_coverage)
    return {
        "status": "RETRAIN_REQUIRED" if retrain_flag else "OK",
        "retrain_required": retrain_flag,
        "latest_window_coverage": round(latest_cov, 4),
        "min_rolling_coverage": round(float(rolling_cov.min()), 4),
        "max_rolling_coverage": round(float(rolling_cov.max()), 4),
        "window_days": int(window_days),
        "min_threshold": float(min_coverage),
        "max_threshold": float(max_coverage),
        "n_latest_window": int(len(latest_slice)),
    }


class ConformalQuantileCalibrator:
    """Split Conformalized Quantile Regression (Romano et al., 2019) using LightGBM Quantiles."""

    def __init__(
        self,
        config_path: dict[str, Any] | str | Path = "config.yaml",
        track: Literal["A", "B"] | None = None,
    ) -> None:
        """Initialize the calibrator with parameters loaded from ``config.yaml``.

        Args:
            config_path: Path to YAML config or pre-loaded config dictionary.
            track: Optional track identifier (``"A"`` or ``"B"``) for whitelist enforcement.
        """
        self.config_path = config_path if isinstance(config_path, (str, Path)) else None
        self.config = _resolve_config(config_path)
        self.track = track

        cal_cfg = self.config["calibration"]
        self.quantiles: list[float] = [float(q) for q in cal_cfg["quantiles"]]
        self.alpha: float = float(cal_cfg["conformal_alpha"])
        self.cal_ratio: float = float(cal_cfg["cal_ratio"])
        if self.track == "B" and "track_b_lgbm_params" in cal_cfg:
            self.lgbm_params: dict[str, Any] = dict(cal_cfg["track_b_lgbm_params"])
        else:
            self.lgbm_params = dict(cal_cfg["lgbm_params"])
        self.anchor_col: str | None = "ref_idw_pm25" if self.track == "B" else None

        self.models: dict[float, LGBMRegressor] = {}
        self.feature_cols: list[str] = []
        self.target_col: str = ""
        self.q_hat: float = 0.0
        self.is_fitted: bool = False

    def _validate_features(self, feature_cols: list[str]) -> None:
        if self.track == "A":
            validate_track_a_features(feature_cols)
        elif self.track == "B":
            validate_track_b_features(feature_cols)

    def _prepare_input_df(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.track == "B":
            return prepare_track_b_features(df, self.config)
        return df

    def fit(
        self,
        df: pd.DataFrame,
        target_col: str,
        feature_cols: list[str],
        cal_df: pd.DataFrame | None = None,
    ) -> "ConformalQuantileCalibrator":
        """Fit q10/q50/q90 quantile LightGBM models and Split Conformal calibration offset ``q_hat``.

        For Track B, learns residual quantiles ``r = target_col - ref_idw_pm25`` and calibrates
        split conformal intervals on restored PM2.5 predictions ``ref_idw_pm25 + r_hat``.
        """
        self._validate_features(feature_cols)
        self.feature_cols = list(feature_cols)
        self.target_col = target_col

        if cal_df is None:
            if "timestamp_utc" in df.columns and df["timestamp_utc"].nunique() >= 2:
                fit_df, cal_split_df = temporal_two_way_split(
                    df,
                    train_ratio=1.0 - self.cal_ratio,
                    time_col="timestamp_utc",
                )
            else:
                split_idx = max(1, int(len(df) * (1.0 - self.cal_ratio)))
                fit_df = df.iloc[:split_idx].copy()
                cal_split_df = df.iloc[split_idx:].copy()
        else:
            fit_df = df.copy()
            cal_split_df = cal_df.copy()
            if "timestamp_utc" in fit_df.columns and "timestamp_utc" in cal_split_df.columns:
                if not (fit_df["timestamp_utc"].max() < cal_split_df["timestamp_utc"].min()):
                    raise AssertionError("Temporal leakage: fit_max >= cal_min.")

        fit_prep = self._prepare_input_df(fit_df)
        cal_prep = self._prepare_input_df(cal_split_df)

        X_fit = fit_prep[self.feature_cols]
        y_fit_raw = fit_prep[target_col].to_numpy(dtype="float64")
        X_cal = cal_prep[self.feature_cols]
        y_cal_raw = cal_prep[target_col].to_numpy(dtype="float64")

        if self.anchor_col is not None:
            anchor_fit = fit_prep[self.anchor_col].to_numpy(dtype="float64")
            anchor_cal = cal_prep[self.anchor_col].to_numpy(dtype="float64")
            y_fit_target = y_fit_raw - anchor_fit
        else:
            anchor_cal = 0.0
            y_fit_target = y_fit_raw

        self.models = {}
        for q in self.quantiles:
            params = dict(self.lgbm_params)
            params["objective"] = "quantile"
            params["alpha"] = q
            model = LGBMRegressor(**params)
            model.fit(X_fit, y_fit_target)
            self.models[q] = model

        q_low = self.quantiles[0]
        q_high = self.quantiles[-1]
        pred_cal_low = anchor_cal + self.models[q_low].predict(X_cal)
        pred_cal_high = anchor_cal + self.models[q_high].predict(X_cal)

        # Split Conformalized Quantile Regression (Romano et al., 2019) in PM2.5 units
        scores = np.maximum(pred_cal_low - y_cal_raw, y_cal_raw - pred_cal_high)
        n_cal = len(scores)
        conf_level = min(1.0, (1.0 - self.alpha) * (1.0 + 1.0 / max(1, n_cal)))
        self.q_hat = float(np.quantile(scores, conf_level, method="higher"))
        self.is_fitted = True
        return self

    def predict_intervals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict calibrated PM2.5 estimates with monotonic non-negative conformal intervals."""
        if not self.is_fitted:
            raise RuntimeError("ConformalQuantileCalibrator must be fitted before calling predict_intervals().")

        prep = self._prepare_input_df(df)
        X = prep[self.feature_cols]
        anchor = prep[self.anchor_col].to_numpy(dtype="float64") if self.anchor_col is not None else 0.0
        q_low, q_mid, q_high = self.quantiles[0], self.quantiles[1], self.quantiles[-1]

        raw_lo = anchor + self.models[q_low].predict(X) - self.q_hat
        raw_mid = anchor + self.models[q_mid].predict(X)
        raw_hi = anchor + self.models[q_high].predict(X) + self.q_hat

        # Enforce physical non-negativity (>= 0.0) and strict non-crossing (q10 <= q50 <= q90)
        stacked = np.column_stack([raw_lo, raw_mid, raw_hi])
        stacked = np.maximum(stacked, 0.0)
        stacked = np.sort(stacked, axis=1)

        out = pd.DataFrame(
            {
                "q10": stacked[:, 0],
                "q50": stacked[:, 1],
                "q90": stacked[:, 2],
            },
            index=df.index,
        )
        out["interval_width"] = out["q90"] - out["q10"]
        return out

    def explain_predictions(
        self,
        df: pd.DataFrame,
        high_rh_threshold: float | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Compute native LightGBM TreeSHAP feature contributions (``pred_contrib=True``) for q50."""
        if not self.is_fitted:
            raise RuntimeError("ConformalQuantileCalibrator must be fitted before calling explain_predictions().")

        if high_rh_threshold is None:
            high_rh_threshold = float(self.config["quality_control"]["high_humidity_threshold"])

        prep = self._prepare_input_df(df)
        q_mid = self.quantiles[1]
        model_mid = self.models[q_mid]
        X = prep[self.feature_cols]
        contrib = model_mid.predict(X, pred_contrib=True)

        shap_cols = list(self.feature_cols) + ["base_value"]
        shap_df = pd.DataFrame(contrib, columns=shap_cols, index=df.index)

        gains = model_mid.booster_.feature_importance(importance_type="gain")
        has_rh = "relative_humidity_2m" in df.columns
        high_rh_mask = (
            (df["relative_humidity_2m"] >= high_rh_threshold).to_numpy()
            if has_rh
            else np.zeros(len(df), dtype=bool)
        )

        summary_rows: list[dict[str, Any]] = []
        for idx_col, col in enumerate(self.feature_cols):
            vals = contrib[:, idx_col]
            mean_high_rh = float(np.mean(vals[high_rh_mask])) if high_rh_mask.any() else None
            summary_rows.append(
                {
                    "feature": col,
                    "mean_abs_shap_ugm3": round(float(np.mean(np.abs(vals))), 4),
                    "mean_shap_ugm3": round(float(np.mean(vals)), 4),
                    "mean_shap_high_rh_ugm3": round(mean_high_rh, 4) if mean_high_rh is not None else None,
                    "lgbm_gain": round(float(gains[idx_col]), 2),
                }
            )

        importance_df = (
            pd.DataFrame(summary_rows)
            .sort_values("mean_abs_shap_ugm3", ascending=False)
            .reset_index(drop=True)
        )
        return shap_df, importance_df

    def measure_inference_latency_ms(
        self,
        df: pd.DataFrame,
        batch_size: int | None = None,
    ) -> float:
        """Measure inference wall-clock time in milliseconds on a batch of ``batch_size`` rows."""
        if batch_size is None:
            batch_size = int(self.config["calibration"]["benchmark_batch_size"])
        if len(df) >= batch_size:
            batch_df = df.iloc[:batch_size].copy()
        else:
            reps = int(np.ceil(batch_size / max(1, len(df))))
            batch_df = pd.concat([df] * reps, ignore_index=True).iloc[:batch_size].copy()

        # Warmup once, then time batch predict_intervals
        _ = self.predict_intervals(batch_df.iloc[: min(64, len(batch_df))])
        t0 = time.perf_counter()
        _ = self.predict_intervals(batch_df)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return round(float(elapsed_ms), 2)

    def evaluate_temporal_split(
        self,
        df: pd.DataFrame,
        target_col: str,
        feature_cols: list[str],
        split_timestamp: str | None = None,
    ) -> dict[str, Any]:
        """Evaluate calibration accuracy and coverage using a strict chronological 3-way split."""
        self._validate_features(feature_cols)
        cal_cfg = self.config["calibration"]

        if split_timestamp is not None:
            cutoff_ts = pd.Timestamp(split_timestamp)
            if cutoff_ts.tzinfo is None:
                cutoff_ts = cutoff_ts.tz_localize("UTC")
            else:
                cutoff_ts = cutoff_ts.tz_convert("UTC")
            ts = _to_utc_ns(df["timestamp_utc"])
            pre_test = df.loc[ts <= cutoff_ts].copy()
            test_df = df.loc[ts > cutoff_ts].copy()
            train_df, cal_df = temporal_two_way_split(
                pre_test,
                train_ratio=1.0 - float(cal_cfg["cal_ratio"]),
                time_col="timestamp_utc",
            )
        else:
            train_df, cal_df, test_df = temporal_three_way_split(
                df,
                train_ratio=float(cal_cfg["train_ratio"]),
                cal_ratio=float(cal_cfg["cal_ratio"]),
                time_col="timestamp_utc",
            )

        self.fit(train_df, target_col=target_col, feature_cols=feature_cols, cal_df=cal_df)
        preds = self.predict_intervals(test_df)
        return compute_regression_metrics(
            y_true=test_df[target_col],
            y_pred=preds["q50"],
            q10=preds["q10"],
            q90=preds["q90"],
        )

    def evaluate_loso_cv(
        self,
        df: pd.DataFrame,
        target_col: str,
        feature_cols: list[str],
        station_col: str = "sensor_id",
    ) -> tuple[dict[str, Any], pd.DataFrame]:
        """Evaluate spatial generalization via Leave-One-Station-Out Cross-Validation."""
        self._validate_features(feature_cols)
        cal_cfg = self.config["calibration"]
        loso_cal_ratio = float(cal_cfg["loso_cal_ratio"])
        ridge_alpha = float(cal_cfg["ridge_alpha"])

        pred_frames: list[pd.DataFrame] = []
        unique_stations = sorted(df[station_col].unique().tolist())

        for held_out_station in unique_stations:
            test_df = df.loc[df[station_col] == held_out_station].copy()
            train_pool = df.loc[df[station_col] != held_out_station].copy()

            if not set(train_pool[station_col]).isdisjoint(set(test_df[station_col])):
                raise AssertionError(f"LOSO leakage detected for station {held_out_station}.")

            fit_df, cal_df = temporal_two_way_split(
                train_pool,
                train_ratio=1.0 - loso_cal_ratio,
                time_col="timestamp_utc",
            )

            fit_prep = self._prepare_input_df(fit_df)
            test_prep = self._prepare_input_df(test_df)

            ridge_pipe = _build_ridge_pipeline(ridge_alpha)
            ridge_pipe.fit(fit_prep[feature_cols], fit_prep[target_col].to_numpy(dtype="float64"))
            ridge_preds = np.maximum(ridge_pipe.predict(test_prep[feature_cols]), 0.0)

            fold_calibrator = ConformalQuantileCalibrator(self.config, track=self.track)
            fold_calibrator.fit(fit_df, target_col=target_col, feature_cols=feature_cols, cal_df=cal_df)
            cqr_preds = fold_calibrator.predict_intervals(test_df)

            fold_out = pd.DataFrame(
                {
                    "sensor_id": test_df["sensor_id"].to_numpy(),
                    "station_name": test_df["station_name"].to_numpy()
                    if "station_name" in test_df.columns
                    else str(held_out_station),
                    "lat": test_df["lat"].to_numpy(),
                    "lon": test_df["lon"].to_numpy(),
                    "timestamp_utc": _to_utc_ns(test_df["timestamp_utc"]).to_numpy(),
                    "y_true": test_df[target_col].to_numpy(dtype="float64"),
                    "cams": test_df["cams_pm2_5"].to_numpy(dtype="float64")
                    if "cams_pm2_5" in test_df.columns
                    else np.nan,
                    "idw": test_df["ref_idw_pm25"].to_numpy(dtype="float64")
                    if "ref_idw_pm25" in test_df.columns
                    else np.nan,
                    "ridge": ridge_preds,
                    "q10": cqr_preds["q10"].to_numpy(),
                    "q50": cqr_preds["q50"].to_numpy(),
                    "q90": cqr_preds["q90"].to_numpy(),
                    "relative_humidity_2m": test_df["relative_humidity_2m"].to_numpy(dtype="float64")
                    if "relative_humidity_2m" in test_df.columns
                    else np.nan,
                    "is_high_humidity": test_df["is_high_humidity"].to_numpy()
                    if "is_high_humidity" in test_df.columns
                    else False,
                }
            )
            pred_frames.append(fold_out)

        all_preds = pd.concat(pred_frames, ignore_index=True)
        metrics = compute_regression_metrics(
            y_true=all_preds["y_true"],
            y_pred=all_preds["q50"],
            q10=all_preds["q10"],
            q90=all_preds["q90"],
        )
        return metrics, all_preds


def _evaluate_track_a_predictions(pred_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Compute Raw, Ridge, and Conformal LightGBM metrics on a Track A prediction table."""
    return {
        "raw_sensor": compute_regression_metrics(pred_df["y_true"], pred_df["raw"]),
        "ridge": compute_regression_metrics(pred_df["y_true"], pred_df["ridge"]),
        "conformal_lgbm": compute_regression_metrics(
            pred_df["y_true"],
            pred_df["q50"],
            q10=pred_df["q10"],
            q90=pred_df["q90"],
        ),
    }


def _evaluate_track_b_predictions(pred_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Compute CAMS, Spatial IDW, Ridge, and Conformal LightGBM metrics on Track B predictions."""
    return {
        "cams_raw": compute_regression_metrics(pred_df["y_true"], pred_df["cams"]),
        "spatial_idw": compute_regression_metrics(pred_df["y_true"], pred_df["idw"]),
        "ridge": compute_regression_metrics(pred_df["y_true"], pred_df["ridge"]),
        "conformal_lgbm": compute_regression_metrics(
            pred_df["y_true"],
            pred_df["q50"],
            q10=pred_df["q10"],
            q90=pred_df["q90"],
        ),
    }


def _run_track_a_walk_forward(
    track_a_df: pd.DataFrame,
    feature_cols: list[str],
    config: dict[str, Any],
) -> pd.DataFrame:
    """Run expanding-window Walk-Forward Temporal CV (4 folds) on Track A."""
    cal_cfg = config["calibration"]
    n_folds = int(cal_cfg["walk_forward_n_folds"])
    cal_share = float(cal_cfg["loso_cal_ratio"])
    ridge_alpha = float(cal_cfg["ridge_alpha"])

    unique_ts = np.sort(_to_utc_ns(track_a_df["timestamp_utc"]).unique())
    blocks = np.array_split(unique_ts, n_folds + 1)

    wf_frames: list[pd.DataFrame] = []
    for fold_idx in range(1, n_folds + 1):
        pre_test_ts = np.concatenate(blocks[:fold_idx])
        test_ts = blocks[fold_idx]

        pre_test_df = track_a_df.loc[track_a_df["timestamp_utc"].isin(pre_test_ts)].copy()
        test_df = track_a_df.loc[track_a_df["timestamp_utc"].isin(test_ts)].copy()

        train_df, cal_df = temporal_two_way_split(
            pre_test_df,
            train_ratio=1.0 - cal_share,
            time_col="timestamp_utc",
        )
        if not (cal_df["timestamp_utc"].max() < test_df["timestamp_utc"].min()):
            raise AssertionError("Walk-forward temporal leakage: cal_max >= test_min.")

        ridge_pipe = _build_ridge_pipeline(ridge_alpha)
        ridge_pipe.fit(train_df[feature_cols], train_df["ref_idw_pm25"].to_numpy(dtype="float64"))
        ridge_preds = np.maximum(ridge_pipe.predict(test_df[feature_cols]), 0.0)

        calibrator = ConformalQuantileCalibrator(config, track="A")
        calibrator.fit(train_df, target_col="ref_idw_pm25", feature_cols=feature_cols, cal_df=cal_df)
        cqr_preds = calibrator.predict_intervals(test_df)

        wf_frames.append(
            pd.DataFrame(
                {
                    "timestamp_utc": _to_utc_ns(test_df["timestamp_utc"]).to_numpy(),
                    "y_true": test_df["ref_idw_pm25"].to_numpy(dtype="float64"),
                    "raw": test_df["pm25_raw"].to_numpy(dtype="float64"),
                    "ridge": ridge_preds,
                    "q10": cqr_preds["q10"].to_numpy(),
                    "q50": cqr_preds["q50"].to_numpy(),
                    "q90": cqr_preds["q90"].to_numpy(),
                    "relative_humidity_2m": test_df["relative_humidity_2m"].to_numpy(dtype="float64"),
                    "is_high_humidity": test_df["is_high_humidity"].to_numpy(),
                    "split_type": "walk_forward",
                    "fold_id": fold_idx,
                }
            )
        )

    return pd.concat(wf_frames, ignore_index=True)


def run_calibration_benchmark(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Execute full Track A and Track B CQR benchmarks on Gold data and save artifacts."""
    config = load_config(config_path)
    paths_cfg = config["paths"]
    cal_cfg = config["calibration"]
    high_rh_threshold = float(config["quality_control"]["high_humidity_threshold"])

    gold_df = pd.read_parquet(paths_cfg["features_gold_parquet"])
    gold_df["timestamp_utc"] = _to_utc_ns(gold_df["timestamp_utc"])

    # ======================== TRACK A: DRAGON CALIBRATION ========================
    target_sid = int(cal_cfg["target_sensor_id"])
    target_cohort = str(cal_cfg["target_cohort"])
    track_a_features = validate_track_a_features(list(cal_cfg["track_a_features"]))

    track_a_df = (
        gold_df.loc[
            (gold_df["sensor_id"] == target_sid)
            & (gold_df["cohort"] == target_cohort)
            & (gold_df["is_valid_hardware"].astype(bool))
            & (gold_df["ref_idw_pm25"].notna())
        ]
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )

    train_a, cal_a, test_a = temporal_three_way_split(
        track_a_df,
        train_ratio=float(cal_cfg["train_ratio"]),
        cal_ratio=float(cal_cfg["cal_ratio"]),
        time_col="timestamp_utc",
    )

    ridge_a = _build_ridge_pipeline(float(cal_cfg["ridge_alpha"]))
    ridge_a.fit(train_a[track_a_features], train_a["ref_idw_pm25"].to_numpy(dtype="float64"))
    ridge_a_test = np.maximum(ridge_a.predict(test_a[track_a_features]), 0.0)

    calibrator_a = ConformalQuantileCalibrator(config, track="A")
    calibrator_a.fit(train_a, target_col="ref_idw_pm25", feature_cols=track_a_features, cal_df=cal_a)
    cqr_a_test = calibrator_a.predict_intervals(test_a)

    holdout_a_preds = pd.DataFrame(
        {
            "timestamp_utc": _to_utc_ns(test_a["timestamp_utc"]).to_numpy(),
            "y_true": test_a["ref_idw_pm25"].to_numpy(dtype="float64"),
            "raw": test_a["pm25_raw"].to_numpy(dtype="float64"),
            "ridge": ridge_a_test,
            "q10": cqr_a_test["q10"].to_numpy(),
            "q50": cqr_a_test["q50"].to_numpy(),
            "q90": cqr_a_test["q90"].to_numpy(),
            "relative_humidity_2m": test_a["relative_humidity_2m"].to_numpy(dtype="float64"),
            "is_high_humidity": test_a["is_high_humidity"].to_numpy(),
            "split_type": "holdout",
            "fold_id": 0,
        }
    )

    wf_a_preds = _run_track_a_walk_forward(track_a_df, track_a_features, config)
    all_track_a_preds = pd.concat([holdout_a_preds, wf_a_preds], ignore_index=True)

    track_a_preds_path = Path(paths_cfg["track_a_predictions_parquet"])
    track_a_preds_path.parent.mkdir(parents=True, exist_ok=True)
    all_track_a_preds.to_parquet(track_a_preds_path, index=False)

    _, importance_a_df = calibrator_a.explain_predictions(test_a, high_rh_threshold=high_rh_threshold)
    latency_a_ms = calibrator_a.measure_inference_latency_ms(track_a_df)

    mon_cfg = cal_cfg["retrain_monitor"]
    retrain_holdout = check_retrain_required(
        y_true=holdout_a_preds["y_true"],
        q10=holdout_a_preds["q10"],
        q90=holdout_a_preds["q90"],
        timestamps=holdout_a_preds["timestamp_utc"],
        window_days=int(mon_cfg["window_days"]),
        min_coverage=float(mon_cfg["min_coverage"]),
        max_coverage=float(mon_cfg["max_coverage"]),
    )
    retrain_wf = check_retrain_required(
        y_true=wf_a_preds["y_true"],
        q10=wf_a_preds["q10"],
        q90=wf_a_preds["q90"],
        timestamps=wf_a_preds["timestamp_utc"],
        window_days=int(mon_cfg["window_days"]),
        min_coverage=float(mon_cfg["min_coverage"]),
        max_coverage=float(mon_cfg["max_coverage"]),
    )

    model_a_path = Path(paths_cfg["track_a_model_joblib"])
    model_a_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrator_a, model_a_path)

    holdout_rh85 = holdout_a_preds.loc[holdout_a_preds["relative_humidity_2m"] >= high_rh_threshold]
    wf_rh85 = wf_a_preds.loc[wf_a_preds["relative_humidity_2m"] >= high_rh_threshold]

    # ======================== TRACK B: SPATIAL LOSO-CV ========================
    track_b_features = validate_track_b_features(list(cal_cfg["track_b_features"]))
    track_b_df = (
        gold_df.loc[
            (gold_df["station_type"] == "REFERENCE")
            & (gold_df["sensor_status"] == "HEALTHY")
            & (gold_df["pm25_raw"].notna())
            & (gold_df["ref_idw_pm25"].notna())
        ]
        .sort_values(["timestamp_utc", "sensor_id"])
        .reset_index(drop=True)
    )

    loso_eval = ConformalQuantileCalibrator(config, track="B")
    _, track_b_loso_preds = loso_eval.evaluate_loso_cv(
        track_b_df,
        target_col="pm25_raw",
        feature_cols=track_b_features,
        station_col="sensor_id",
    )

    track_b_preds_path = Path(paths_cfg["track_b_predictions_parquet"])
    track_b_preds_path.parent.mkdir(parents=True, exist_ok=True)
    track_b_loso_preds.to_parquet(track_b_preds_path, index=False)

    # Fit final production Track B estimator across all reference stations (80/20 temporal cal split)
    fit_b_all, cal_b_all = temporal_two_way_split(
        track_b_df,
        train_ratio=1.0 - float(cal_cfg["loso_cal_ratio"]),
        time_col="timestamp_utc",
    )
    calibrator_b_prod = ConformalQuantileCalibrator(config, track="B")
    calibrator_b_prod.fit(
        fit_b_all,
        target_col="pm25_raw",
        feature_cols=track_b_features,
        cal_df=cal_b_all,
    )
    _, importance_b_df = calibrator_b_prod.explain_predictions(
        cal_b_all,
        high_rh_threshold=high_rh_threshold,
    )
    latency_b_ms = calibrator_b_prod.measure_inference_latency_ms(track_b_df)

    model_b_path = Path(paths_cfg["track_b_model_joblib"])
    model_b_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrator_b_prod, model_b_path)

    track_b_rh85 = track_b_loso_preds.loc[
        track_b_loso_preds["relative_humidity_2m"] >= high_rh_threshold
    ]
    per_station_rows: list[dict[str, Any]] = []
    for (sid, sname), grp in track_b_loso_preds.groupby(["sensor_id", "station_name"], sort=True):
        m_cqr = compute_regression_metrics(grp["y_true"], grp["q50"], q10=grp["q10"], q90=grp["q90"])
        m_idw = compute_regression_metrics(grp["y_true"], grp["idw"])
        m_cams = compute_regression_metrics(grp["y_true"], grp["cams"])
        per_station_rows.append(
            {
                "sensor_id": int(sid),
                "station_name": str(sname),
                "n_samples": m_cqr["n_samples"],
                "cams_mae": m_cams["mae"],
                "idw_mae": m_idw["mae"],
                "cqr_mae": m_cqr["mae"],
                "cqr_rmse": m_cqr["rmse"],
                "cqr_r2": m_cqr["r2"],
                "cqr_bias": m_cqr["bias"],
                "cqr_coverage_pct": m_cqr["coverage_pct"],
                "cqr_mean_width": m_cqr["mean_width"],
            }
        )

    report: dict[str, Any] = {
        "track_a": {
            "sensor_id": target_sid,
            "cohort": target_cohort,
            "n_total_valid_rows": int(len(track_a_df)),
            "split_sizes": {
                "train": int(len(train_a)),
                "cal": int(len(cal_a)),
                "test": int(len(test_a)),
            },
            "split_time_bounds": {
                "train_max": train_a["timestamp_utc"].max().isoformat(),
                "cal_min": cal_a["timestamp_utc"].min().isoformat(),
                "cal_max": cal_a["timestamp_utc"].max().isoformat(),
                "test_min": test_a["timestamp_utc"].min().isoformat(),
                "test_max": test_a["timestamp_utc"].max().isoformat(),
            },
            "conformal_q_hat": round(calibrator_a.q_hat, 4),
            "holdout_full": _evaluate_track_a_predictions(holdout_a_preds),
            "holdout_high_rh": _evaluate_track_a_predictions(holdout_rh85),
            "walk_forward_full": _evaluate_track_a_predictions(wf_a_preds),
            "walk_forward_high_rh": _evaluate_track_a_predictions(wf_rh85),
            "retrain_monitor_holdout": retrain_holdout,
            "retrain_monitor_walk_forward": retrain_wf,
            "top_10_features": importance_a_df.head(10).to_dict(orient="records"),
            "inference_batch_4800_ms": latency_a_ms,
        },
        "track_b": {
            "n_total_healthy_reference_rows": int(len(track_b_df)),
            "n_stations": int(track_b_df["sensor_id"].nunique()),
            "production_conformal_q_hat": round(calibrator_b_prod.q_hat, 4),
            "loso_full": _evaluate_track_b_predictions(track_b_loso_preds),
            "loso_high_rh": _evaluate_track_b_predictions(track_b_rh85),
            "per_station_loso": per_station_rows,
            "top_10_features": importance_b_df.head(10).to_dict(orient="records"),
            "inference_batch_4800_ms": latency_b_ms,
        },
    }

    report_path = Path(paths_cfg["calibration_benchmark_report_json"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _format_metrics_table(sections: dict[str, dict[str, dict[str, Any]]]) -> str:
    """Format nested benchmark metrics dictionary into a readable multi-row table."""
    rows: list[dict[str, Any]] = []
    for slice_name, model_map in sections.items():
        for model_name, metrics in model_map.items():
            rows.append(
                {
                    "slice": slice_name,
                    "model": model_name,
                    **metrics,
                }
            )
    return pd.DataFrame(rows).to_string(index=False)


if __name__ == "__main__":
    from src.calibration import run_calibration_benchmark as _run_calibration_benchmark

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 260)

    report = _run_calibration_benchmark("config.yaml")

    print("=== [1] TRACK A BENCHMARK: DRAGON (14581375) ===")
    print(f"Split sizes: {report['track_a']['split_sizes']} | q_hat={report['track_a']['conformal_q_hat']}")
    print(
        _format_metrics_table(
            {
                "Holdout (Full)": report["track_a"]["holdout_full"],
                "Holdout (RH>=85%)": report["track_a"]["holdout_high_rh"],
                "Walk-Forward CV (Full)": report["track_a"]["walk_forward_full"],
                "Walk-Forward CV (RH>=85%)": report["track_a"]["walk_forward_high_rh"],
            }
        )
    )

    print("\n=== [2] TRACK B BENCHMARK: SPATIAL LOSO-CV (16 REFERENCE STATIONS) ===")
    print(
        _format_metrics_table(
            {
                "LOSO-CV (Full)": report["track_b"]["loso_full"],
                "LOSO-CV (RH>=85%)": report["track_b"]["loso_high_rh"],
            }
        )
    )
    print("\n--- Track B Per-Station LOSO Breakdown ---")
    print(pd.DataFrame(report["track_b"]["per_station_loso"]).to_string(index=False))

    print("\n=== [3] TOP 10 FEATURES (TreeSHAP & LGBM Gain) ===")
    print("--- Track A Top 10 ---")
    print(pd.DataFrame(report["track_a"]["top_10_features"]).to_string(index=False))
    print("\n--- Track B Top 10 ---")
    print(pd.DataFrame(report["track_b"]["top_10_features"]).to_string(index=False))

    print("\n=== [4] INFERENCE LATENCY & RETRAIN MONITORING ===")
    print(f"Track A batch 4,800 rows latency: {report['track_a']['inference_batch_4800_ms']} ms")
    print(f"Track B batch 4,800 rows latency: {report['track_b']['inference_batch_4800_ms']} ms")
    print(f"check_retrain_required (Holdout): {report['track_a']['retrain_monitor_holdout']}")
    print(f"check_retrain_required (Walk-Forward): {report['track_a']['retrain_monitor_walk_forward']}")
