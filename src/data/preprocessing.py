"""Feature encoding, gap interpolation, and daily aggregation for weather data."""

from __future__ import annotations

import numpy as np
import pandas as pd

CONTINUOUS_SPECS: tuple[tuple[str, str], ...] = (
    ("temperature", "temp"),
    ("humidity", "humidity"),
    ("pressure", "pressure"),
    ("wind_speed", "wind_speed"),
)

WEATHER_FLAGS: tuple[str, ...] = (
    "clear",
    "cloudy",
    "rain",
    "snow",
    "storm",
    "fog",
)

DAILY_TARGET_COLS: tuple[str, ...] = ("target_temp", "target_wind")

DAILY_FEATURE_COLS: tuple[str, ...] = (
    *(
        f"{prefix}_{stat}"
        for _, prefix in CONTINUOUS_SPECS
        for stat in ("mean", "min", "max", "std", "range")
    ),
    "wind_u_mean",
    "wind_v_mean",
    "wind_dir_sin_mean",
    "wind_dir_cos_mean",
    *(f"frac_{flag}" for flag in WEATHER_FLAGS),
    "doy_sin",
    "doy_cos",
)


def encode_weather_flags(descriptions: pd.Series) -> pd.DataFrame:
    """Map raw OpenWeatherMap text descriptions into 6 binary meteorological flags."""
    lower = descriptions.astype("string").str.lower()
    missing = lower.isna()

    flags = pd.DataFrame(index=descriptions.index)
    flags["is_clear"] = lower.str.contains("clear", na=False).astype(float)
    flags["is_cloudy"] = lower.str.contains("cloud", na=False).astype(float)
    flags["is_rain"] = lower.str.contains("rain|drizzle|squall", na=False).astype(float)
    flags["is_snow"] = lower.str.contains("snow|sleet|freezing", na=False).astype(float)
    flags["is_storm"] = lower.str.contains("thunderstorm|tornado", na=False).astype(float)
    flags["is_fog"] = lower.str.contains(
        "mist|fog|haze|smoke|dust|sand", na=False
    ).astype(float)

    for col in flags.columns:
        flags.loc[missing, col] = np.nan

    return flags


def encode_hourly_features(hourly_panel: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical wind direction, wind vector components, and weather flags."""
    df = hourly_panel.copy()

    rad = np.deg2rad(df["wind_direction"].to_numpy(dtype=float))
    wind_dir_sin = np.sin(rad)
    wind_dir_cos = np.cos(rad)
    wind_speed = df["wind_speed"].to_numpy(dtype=float)

    df["wind_dir_sin"] = wind_dir_sin
    df["wind_dir_cos"] = wind_dir_cos
    df["wind_u"] = wind_speed * wind_dir_cos
    df["wind_v"] = wind_speed * wind_dir_sin

    weather_flags = encode_weather_flags(df["weather_description"])
    for col in weather_flags.columns:
        df[col] = weather_flags[col]

    return df


def interpolate_short_gaps(
    hourly_panel: pd.DataFrame,
    max_gap_hours: int = 6,
) -> pd.DataFrame:
    """Linearly interpolate short internal missing gaps per city (no extrapolation)."""
    if max_gap_hours <= 0:
        return hourly_panel.copy()

    numeric_cols = [
        "temperature",
        "humidity",
        "pressure",
        "wind_speed",
        "wind_dir_sin",
        "wind_dir_cos",
        "wind_u",
        "wind_v",
    ]
    present_cols = [c for c in numeric_cols if c in hourly_panel.columns]

    df = hourly_panel.copy()
    df[present_cols] = df.groupby(level="city", group_keys=False)[present_cols].apply(
        lambda grp: grp.interpolate(
            method="linear",
            limit=max_gap_hours,
            limit_area="inside",
        )
    )
    return df


def aggregate_daily(
    hourly_panel: pd.DataFrame,
    min_hours: int = 18,
    strong_wind_threshold: float = 6.0,
    max_gap_hours: int = 6,
) -> pd.DataFrame:
    """Aggregate an hourly (city, datetime) panel into daily features and targets.

    Computes uniform daily metrics (mean, min, max, std, range) for temperature,
    humidity, pressure, and wind_speed, plus wind vector/direction averages,
    weather description fractions, cyclical day-of-year seasonality (doy_sin, doy_cos),
    and the two project targets (target_temp, target_wind).

    Days with fewer than ``min_hours`` valid hourly readings for a given variable
    are masked as NaN to prevent biased daily statistics on truncated boundary days
    or missing blocks.
    """
    enriched = encode_hourly_features(hourly_panel)
    cleaned = interpolate_short_gaps(enriched, max_gap_hours=max_gap_hours)

    cities = cleaned.index.get_level_values("city")
    dates = cleaned.index.get_level_values("datetime").normalize()
    group_keys = [cities, dates]

    daily_parts: dict[str, pd.Series] = {}

    # 1. Uniform daily statistics for all 4 continuous weather variables.
    for raw_col, prefix in CONTINUOUS_SPECS:
        grouped = cleaned[raw_col].groupby(group_keys)
        counts = grouped.count()
        valid_mask = counts >= min_hours

        mean_s = grouped.mean().where(valid_mask)
        min_s = grouped.min().where(valid_mask)
        max_s = grouped.max().where(valid_mask)
        std_s = grouped.std(ddof=0).where(valid_mask)
        range_s = (max_s - min_s).where(valid_mask)

        daily_parts[f"{prefix}_mean"] = mean_s
        daily_parts[f"{prefix}_min"] = min_s
        daily_parts[f"{prefix}_max"] = max_s
        daily_parts[f"{prefix}_std"] = std_s
        daily_parts[f"{prefix}_range"] = range_s

    # 2. Wind vector and cyclical wind direction daily means.
    for col in ("wind_u", "wind_v", "wind_dir_sin", "wind_dir_cos"):
        grouped = cleaned[col].groupby(group_keys)
        valid_mask = grouped.count() >= min_hours
        daily_parts[f"{col}_mean"] = grouped.mean().where(valid_mask)

    # 3. Weather description daily fractions.
    for flag in WEATHER_FLAGS:
        col = f"is_{flag}"
        grouped = cleaned[col].groupby(group_keys)
        valid_mask = grouped.count() >= min_hours
        daily_parts[f"frac_{flag}"] = grouped.mean().where(valid_mask)

    daily = pd.DataFrame(daily_parts)
    daily.index.set_names(["city", "date"], inplace=True)
    daily = daily.sort_index()

    # 4. Cyclical day-of-year seasonality.
    day_of_year = daily.index.get_level_values("date").dayofyear.to_numpy(dtype=float)
    angle = 2.0 * np.pi * day_of_year / 365.25
    daily["doy_sin"] = np.sin(angle)
    daily["doy_cos"] = np.cos(angle)

    # 5. Project targets for day O:
    #    - target_temp: daily mean temperature (°C)
    #    - target_wind: 1 if any hourly wind_speed >= strong_wind_threshold m/s, else 0
    daily["target_temp"] = daily["temp_mean"]
    wind_max = daily["wind_speed_max"]
    target_wind = (wind_max >= strong_wind_threshold).astype(float)
    daily["target_wind"] = target_wind.where(wind_max.notna())

    ordered_cols = list(DAILY_FEATURE_COLS) + list(DAILY_TARGET_COLS)
    return daily[ordered_cols]
