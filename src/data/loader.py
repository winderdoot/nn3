"""Raw CSV loading utilities for the Historical Hourly Weather dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

RAW_NUMERIC_FEATURES: tuple[str, ...] = (
    "temperature",
    "humidity",
    "pressure",
    "wind_speed",
    "wind_direction",
)
RAW_CATEGORICAL_FEATURES: tuple[str, ...] = ("weather_description",)
RAW_ALL_FEATURES: tuple[str, ...] = RAW_NUMERIC_FEATURES + RAW_CATEGORICAL_FEATURES

CSV_SEPARATOR = ";"
DATETIME_FORMAT = "%d.%m.%Y %H:%M"
KELVIN_OFFSET = 273.15


def load_city_attributes(data_dir: str | Path = "data") -> pd.DataFrame:
    """Load city metadata (country, latitude, longitude) indexed by city name."""
    path = Path(data_dir) / "city_attributes.csv"
    df = pd.read_csv(path, sep=CSV_SEPARATOR)
    df = df.rename(
        columns={
            "City": "city",
            "Country": "country",
            "Latitude": "latitude",
            "Longitude": "longitude",
        }
    )
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    return df.set_index("city").sort_index()


def load_raw_split(
    data_dir: str | Path = "data",
    split: Literal["train", "test"] = "train",
    convert_temp_to_celsius: bool = True,
) -> dict[str, pd.DataFrame]:
    """Load all 6 raw hourly CSV tables for a given split ('train' or 'test').

    Each returned DataFrame has a sorted DatetimeIndex and city names as columns.
    Temperature is converted from Kelvin to degrees Celsius by default.
    """
    split_dir = Path(data_dir) / split
    tables: dict[str, pd.DataFrame] = {}

    for feature in RAW_ALL_FEATURES:
        path = split_dir / f"{feature}_{split}.csv"
        df = pd.read_csv(path, sep=CSV_SEPARATOR, low_memory=False)
        df["datetime"] = pd.to_datetime(df["datetime"], format=DATETIME_FORMAT)
        df = df.set_index("datetime").sort_index()

        if feature in RAW_NUMERIC_FEATURES:
            df = df.apply(pd.to_numeric, errors="coerce")
            if feature == "temperature" and convert_temp_to_celsius:
                df = df - KELVIN_OFFSET
        else:
            df = df.replace("", np.nan)

        tables[feature] = df

    return tables


def to_hourly_panel(raw_tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Convert wide raw feature tables into a long panel indexed by (city, datetime)."""
    reference_df = raw_tables["temperature"]
    datetimes = reference_df.index
    cities = list(reference_df.columns)

    # Ensure all tables share identical index and city ordering.
    aligned: dict[str, np.ndarray] = {}
    for feature, df in raw_tables.items():
        reindexed = df.reindex(index=datetimes, columns=cities)
        # Transpose to (n_cities, n_timestamps) then flatten to match MultiIndex order.
        aligned[feature] = reindexed.to_numpy().T.ravel()

    index = pd.MultiIndex.from_product(
        [cities, datetimes],
        names=["city", "datetime"],
    )
    panel = pd.DataFrame(aligned, index=index)
    return panel.sort_index()


def load_hourly_panel(
    data_dir: str | Path = "data",
    split: Literal["train", "test"] = "train",
    convert_temp_to_celsius: bool = True,
) -> pd.DataFrame:
    """Convenience helper: load a raw split and convert it directly to an hourly panel."""
    raw = load_raw_split(
        data_dir=data_dir,
        split=split,
        convert_temp_to_celsius=convert_temp_to_celsius,
    )
    return to_hourly_panel(raw)
