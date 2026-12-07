"""Chronological splitting, scaling, city encoding, and IIIXO window generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import pandas as pd

from src.data.preprocessing import DAILY_FEATURE_COLS


@dataclass
class WindowedDataset:
    """Container for IIIXO sliding-window arrays ready for MLP training/evaluation."""

    X: np.ndarray
    y_temp: np.ndarray
    y_wind: np.ndarray
    feature_names: list[str]
    cities: np.ndarray
    target_dates: np.ndarray
    y_temp_x: np.ndarray | None = None
    y_wind_x: np.ndarray | None = None


def temporal_train_val_split(
    daily_df: pd.DataFrame,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a daily (city, date) DataFrame chronologically without leakage.

    All cities share the same cutoff date so train and validation cover strictly
    disjoint time intervals. Because windows are built separately on train and
    validation DataFrames, no target in validation uses input days from train.
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}.")

    dates = daily_df.index.get_level_values("date")
    unique_dates = np.sort(dates.unique())
    split_idx = int(len(unique_dates) * (1.0 - val_ratio))
    split_idx = max(1, min(split_idx, len(unique_dates) - 1))
    cutoff_date = unique_dates[split_idx - 1]

    train_df = daily_df.loc[dates <= cutoff_date].copy()
    val_df = daily_df.loc[dates > cutoff_date].copy()
    return train_df, val_df


class FeatureScaler:
    """Global or per-city feature scaler fit exclusively on training data."""

    def __init__(
        self,
        mode: Literal["global", "per_city"] = "per_city",
        method: Literal["standard", "minmax"] = "standard",
        eps: float = 1e-8,
    ) -> None:
        if mode not in ("global", "per_city"):
            raise ValueError(f"Unsupported scaling mode: {mode}")
        if method not in ("standard", "minmax"):
            raise ValueError(f"Unsupported scaling method: {method}")
        self.mode = mode
        self.method = method
        self.eps = eps
        self.feature_cols_: list[str] = []
        self._loc: pd.Series | pd.DataFrame | None = None
        self._scale: pd.Series | pd.DataFrame | None = None

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: Sequence[str] | None = None,
    ) -> FeatureScaler:
        """Compute scaling parameters from the training DataFrame."""
        cols = list(feature_cols) if feature_cols is not None else list(DAILY_FEATURE_COLS)
        self.feature_cols_ = cols
        sub = train_df[cols]

        if self.mode == "global":
            if self.method == "standard":
                self._loc = sub.mean(axis=0)
                self._scale = sub.std(axis=0, ddof=0).clip(lower=self.eps)
            else:
                min_v = sub.min(axis=0)
                max_v = sub.max(axis=0)
                self._loc = min_v
                self._scale = (max_v - min_v).clip(lower=self.eps)
        else:
            grouped = sub.groupby(level="city")
            if self.method == "standard":
                self._loc = grouped.mean()
                self._scale = grouped.std(ddof=0).clip(lower=self.eps)
            else:
                min_v = grouped.min()
                max_v = grouped.max()
                self._loc = min_v
                self._scale = (max_v - min_v).clip(lower=self.eps)

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted scaling parameters to a daily DataFrame."""
        if self._loc is None or self._scale is None:
            raise RuntimeError("FeatureScaler must be fitted before calling transform().")

        result = df.copy()
        cols = self.feature_cols_

        if self.mode == "global":
            result[cols] = (result[cols] - self._loc) / self._scale
        else:
            cities = result.index.get_level_values("city")
            loc_aligned = self._loc.reindex(cities).to_numpy(dtype=float)
            scale_aligned = self._scale.reindex(cities).to_numpy(dtype=float)
            result[cols] = (result[cols].to_numpy(dtype=float) - loc_aligned) / scale_aligned

        return result

    def fit_transform(
        self,
        train_df: pd.DataFrame,
        feature_cols: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Fit on train_df and return the scaled copy."""
        return self.fit(train_df, feature_cols=feature_cols).transform(train_df)


class CityEncoder:
    """Encode city identity as one-hot vectors, normalized coordinates, or omit."""

    def __init__(self, mode: Literal["onehot", "coords", "none"] = "onehot") -> None:
        if mode not in ("onehot", "coords", "none"):
            raise ValueError(f"Unsupported city encoding mode: {mode}")
        self.mode = mode
        self.cities_: list[str] = []
        self._coords_norm: pd.DataFrame | None = None

    def fit(self, city_attributes: pd.DataFrame) -> CityEncoder:
        """Fit city vocabulary or coordinate normalization from city_attributes."""
        self.cities_ = sorted(city_attributes.index.astype(str).tolist())
        if self.mode == "coords":
            coords = city_attributes.loc[self.cities_, ["latitude", "longitude"]].astype(float)
            mean = coords.mean(axis=0)
            std = coords.std(axis=0, ddof=0).clip(lower=1e-8)
            self._coords_norm = (coords - mean) / std
        return self

    def transform(self, cities: Sequence[str] | np.ndarray) -> tuple[np.ndarray, list[str]]:
        """Return encoded city features (N, C) and their column names."""
        city_arr = np.asarray(cities, dtype=str)
        n = len(city_arr)

        if self.mode == "none":
            return np.empty((n, 0), dtype=np.float64), []

        if not self.cities_:
            raise RuntimeError("CityEncoder must be fitted before calling transform().")

        if self.mode == "onehot":
            city_to_idx = {c: i for i, c in enumerate(self.cities_)}
            out = np.zeros((n, len(self.cities_)), dtype=np.float64)
            for row_idx, c in enumerate(city_arr):
                if c not in city_to_idx:
                    raise KeyError(f"Unknown city encountered during encoding: {c!r}")
                out[row_idx, city_to_idx[c]] = 1.0
            names = [f"city_{c}" for c in self.cities_]
            return out, names

        assert self._coords_norm is not None
        out = self._coords_norm.reindex(city_arr).to_numpy(dtype=np.float64)
        return out, ["city_lat_norm", "city_lon_norm"]


def build_iiixo_windows(
    daily_df: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
    mode: Literal["flatten", "3d", "summary"] = "flatten",
    include_trends: bool = True,
    include_day_x_target: bool = False,
    city_encoder: CityEncoder | None = None,
) -> WindowedDataset:
    """Build sliding 5-day IIIXO windows per city without cross-city or gap leakage.

    Window layout:
        I1 (t-4), I2 (t-3), I3 (t-2) -> inputs
        X  (t-1)                     -> skipped intermediate day (optional auxiliary target)
        O  (t)                       -> prediction target day

    Only windows with 5 consecutive calendar days and no NaNs in inputs or required
    targets are kept.
    """
    if mode not in ("flatten", "3d", "summary"):
        raise ValueError(f"Unsupported window mode: {mode}")

    cols = list(feature_cols) if feature_cols is not None else list(DAILY_FEATURE_COLS)
    one_day = np.timedelta64(1, "D")

    x_blocks: list[np.ndarray] = []
    y_temp_blocks: list[np.ndarray] = []
    y_wind_blocks: list[np.ndarray] = []
    y_temp_x_blocks: list[np.ndarray] = []
    y_wind_x_blocks: list[np.ndarray] = []
    city_blocks: list[np.ndarray] = []
    date_blocks: list[np.ndarray] = []

    for city, grp in daily_df.groupby(level="city", sort=True):
        grp = grp.droplevel("city").sort_index()
        n_days = len(grp)
        if n_days < 5:
            continue

        dates = grp.index.to_numpy(dtype="datetime64[D]")
        feats = grp[cols].to_numpy(dtype=np.float64)
        t_temp = grp["target_temp"].to_numpy(dtype=np.float64)
        t_wind = grp["target_wind"].to_numpy(dtype=np.float64)

        # Indices for windows starting at i: I1=i, I2=i+1, I3=i+2, X=i+3, O=i+4.
        n_cand = n_days - 4
        consecutive = (
            (dates[1 : n_cand + 1] - dates[0:n_cand] == one_day)
            & (dates[2 : n_cand + 2] - dates[1 : n_cand + 1] == one_day)
            & (dates[3 : n_cand + 3] - dates[2 : n_cand + 2] == one_day)
            & (dates[4 : n_cand + 4] - dates[3 : n_cand + 3] == one_day)
        )

        i1 = feats[0:n_cand]
        i2 = feats[1 : n_cand + 1]
        i3 = feats[2 : n_cand + 2]
        seq3 = np.stack([i1, i2, i3], axis=1)  # (n_cand, 3, F)

        o_temp = t_temp[4 : n_cand + 4]
        o_wind = t_wind[4 : n_cand + 4]

        valid = (
            consecutive
            & np.all(np.isfinite(seq3), axis=(1, 2))
            & np.isfinite(o_temp)
            & np.isfinite(o_wind)
        )

        if include_day_x_target:
            x_temp = t_temp[3 : n_cand + 3]
            x_wind = t_wind[3 : n_cand + 3]
            valid &= np.isfinite(x_temp) & np.isfinite(x_wind)
        else:
            x_temp = None
            x_wind = None

        if not np.any(valid):
            continue

        seq3_v = seq3[valid]
        n_valid = len(seq3_v)

        if mode == "3d":
            x_city = seq3_v
        elif mode == "flatten":
            parts = [seq3_v.reshape(n_valid, -1)]
            if include_trends:
                parts.append(seq3_v[:, 2, :] - seq3_v[:, 0, :])
            x_city = np.concatenate(parts, axis=1)
        else:  # summary
            mean_3 = seq3_v.mean(axis=1)
            min_3 = seq3_v.min(axis=1)
            max_3 = seq3_v.max(axis=1)
            parts = [mean_3, min_3, max_3]
            if include_trends:
                parts.append(seq3_v[:, 2, :] - seq3_v[:, 0, :])
            x_city = np.concatenate(parts, axis=1)

        x_blocks.append(x_city)
        y_temp_blocks.append(o_temp[valid])
        y_wind_blocks.append(o_wind[valid])
        city_blocks.append(np.full(n_valid, str(city), dtype=object))
        date_blocks.append(dates[4 : n_cand + 4][valid])

        if include_day_x_target and x_temp is not None and x_wind is not None:
            y_temp_x_blocks.append(x_temp[valid])
            y_wind_x_blocks.append(x_wind[valid])

    if not x_blocks:
        raise ValueError("No valid IIIXO windows could be constructed from the DataFrame.")

    X = np.concatenate(x_blocks, axis=0)
    y_temp = np.concatenate(y_temp_blocks, axis=0)
    y_wind = np.concatenate(y_wind_blocks, axis=0)
    cities_all = np.concatenate(city_blocks, axis=0)
    dates_all = np.concatenate(date_blocks, axis=0)

    if mode == "3d":
        feature_names = list(cols)
    elif mode == "flatten":
        feature_names = [f"I{day}_{col}" for day in (1, 2, 3) for col in cols]
        if include_trends:
            feature_names.extend(f"trend_{col}" for col in cols)
    else:
        feature_names = [
            *(f"win_mean_{col}" for col in cols),
            *(f"win_min_{col}" for col in cols),
            *(f"win_max_{col}" for col in cols),
        ]
        if include_trends:
            feature_names.extend(f"trend_{col}" for col in cols)

    if city_encoder is not None and city_encoder.mode != "none":
        if mode == "3d":
            raise ValueError(
                "City encoding cannot be concatenated directly onto 3D windows; "
                "pass city_encoder=None for mode='3d' and encode cities separately."
            )
        city_feats, city_names = city_encoder.transform(cities_all)
        X = np.concatenate([X, city_feats], axis=1)
        feature_names.extend(city_names)

    y_temp_x = np.concatenate(y_temp_x_blocks, axis=0) if include_day_x_target else None
    y_wind_x = np.concatenate(y_wind_x_blocks, axis=0) if include_day_x_target else None

    return WindowedDataset(
        X=X,
        y_temp=y_temp,
        y_wind=y_wind,
        feature_names=feature_names,
        cities=cities_all,
        target_dates=dates_all,
        y_temp_x=y_temp_x,
        y_wind_x=y_wind_x,
    )
