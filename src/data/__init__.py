"""Data loading, daily aggregation, IIIXO windowing, scaling, and EDA plots."""

from src.data.loader import (
    load_city_attributes,
    load_hourly_panel,
    load_raw_split,
    to_hourly_panel,
)
from src.data.plots import (
    DEFAULT_CORR_FEATURES,
    compute_acf_by_city,
    compute_lagged_target_correlations,
    compute_within_city_correlation,
    generate_all_eda_plots,
    plot_city_correlation_comparison,
    plot_lagged_target_correlations,
    plot_target_acf,
    plot_within_city_correlation,
)
from src.data.preprocessing import (
    DAILY_FEATURE_COLS,
    DAILY_TARGET_COLS,
    aggregate_daily,
    encode_hourly_features,
    encode_weather_flags,
    interpolate_short_gaps,
)
from src.data.windowing import (
    CityEncoder,
    FeatureScaler,
    WindowedDataset,
    build_iiixo_windows,
    temporal_train_val_split,
)

__all__ = [
    "CityEncoder",
    "DAILY_FEATURE_COLS",
    "DAILY_TARGET_COLS",
    "DEFAULT_CORR_FEATURES",
    "FeatureScaler",
    "WindowedDataset",
    "aggregate_daily",
    "build_iiixo_windows",
    "compute_acf_by_city",
    "compute_lagged_target_correlations",
    "compute_within_city_correlation",
    "encode_hourly_features",
    "encode_weather_flags",
    "generate_all_eda_plots",
    "interpolate_short_gaps",
    "load_city_attributes",
    "load_hourly_panel",
    "load_raw_split",
    "plot_city_correlation_comparison",
    "plot_lagged_target_correlations",
    "plot_target_acf",
    "plot_within_city_correlation",
    "temporal_train_val_split",
    "to_hourly_panel",
]
