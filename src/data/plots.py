"""Correlation, lagged cross-correlation, and ACF plotting utilities for weather EDA."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal, Sequence

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.loader import load_hourly_panel
from src.data.preprocessing import DAILY_FEATURE_COLS, aggregate_daily

CorrMethod = Literal["pearson", "spearman"]

FEATURE_LABELS_PL: dict[str, str] = {
    "temp_mean": "Temp. (śr.)",
    "temp_min": "Temp. (min)",
    "temp_max": "Temp. (maks.)",
    "temp_std": "Temp. (odch.)",
    "temp_range": "Temp. (zakres)",
    "humidity_mean": "Wilg. (śr.)",
    "humidity_min": "Wilg. (min)",
    "humidity_max": "Wilg. (maks.)",
    "humidity_std": "Wilg. (odch.)",
    "humidity_range": "Wilg. (zakres)",
    "pressure_mean": "Ciśn. (śr.)",
    "pressure_min": "Ciśn. (min)",
    "pressure_max": "Ciśn. (maks.)",
    "pressure_std": "Ciśn. (odch.)",
    "pressure_range": "Ciśn. (zakres)",
    "wind_speed_mean": "Wiatr (śr.)",
    "wind_speed_min": "Wiatr (min)",
    "wind_speed_max": "Wiatr (maks.)",
    "wind_speed_std": "Wiatr (odch.)",
    "wind_speed_range": "Wiatr (zakres)",
    "wind_u_mean": "Wiatr skł. u (śr.)",
    "wind_v_mean": "Wiatr skł. v (śr.)",
    "wind_dir_sin_mean": "Kier. wiatru (sin)",
    "wind_dir_cos_mean": "Kier. wiatru (cos)",
    "frac_clear": "Pogoda: bezchm.",
    "frac_cloudy": "Pogoda: pochm.",
    "frac_rain": "Pogoda: deszcz",
    "frac_snow": "Pogoda: śnieg",
    "frac_storm": "Pogoda: burza",
    "frac_fog": "Pogoda: mgła",
    "doy_sin": "Pora roku (sin)",
    "doy_cos": "Pora roku (cos)",
    "target_temp": "Cel: temp. dnia O",
    "target_wind": "Cel: silny wiatr O",
}

DEFAULT_CORR_FEATURES: tuple[str, ...] = (
    "temp_mean",
    "temp_min",
    "temp_max",
    "temp_std",
    "humidity_mean",
    "humidity_min",
    "humidity_max",
    "pressure_mean",
    "pressure_std",
    "wind_speed_mean",
    "wind_speed_max",
    "wind_speed_std",
    "wind_u_mean",
    "wind_v_mean",
    "frac_clear",
    "frac_rain",
    "frac_storm",
    "frac_fog",
    "doy_sin",
    "doy_cos",
)


def _label(col: str) -> str:
    return FEATURE_LABELS_PL.get(col, col)


def _reindex_city_daily(grp: pd.DataFrame) -> pd.DataFrame:
    """Reindex a single city's daily DataFrame to a contiguous calendar date range."""
    city_df = grp.droplevel("city").sort_index()
    full_range = pd.date_range(city_df.index.min(), city_df.index.max(), freq="D")
    return city_df.reindex(full_range)


def _pairwise_corr(x: pd.Series, y: pd.Series, method: CorrMethod = "pearson") -> float:
    valid = x.notna() & y.notna()
    if valid.sum() < 10:
        return float("nan")
    xv = x[valid]
    yv = y[valid]
    if xv.nunique() <= 1 or yv.nunique() <= 1:
        return float("nan")
    return float(xv.corr(yv, method=method))


def compute_within_city_correlation(
    daily_df: pd.DataFrame,
    cols: Sequence[str] | None = None,
    method: CorrMethod = "pearson",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute correlation matrix separately per city, returning (mean, std) across cities."""
    selected = list(cols) if cols is not None else list(DEFAULT_CORR_FEATURES)
    matrices: list[np.ndarray] = []

    for _, grp in daily_df.groupby(level="city", sort=True):
        corr = grp[selected].corr(method=method)
        matrices.append(corr.to_numpy(dtype=float))

    stacked = np.stack(matrices, axis=0)
    with np.errstate(all="ignore"):
        mean_mat = np.nanmean(stacked, axis=0)
        std_mat = np.nanstd(stacked, axis=0)

    mean_df = pd.DataFrame(mean_mat, index=selected, columns=selected)
    std_df = pd.DataFrame(std_mat, index=selected, columns=selected)
    return mean_df, std_df


def plot_within_city_correlation(
    daily_df: pd.DataFrame,
    cols: Sequence[str] | None = None,
    output_path: str | Path | None = None,
    method: CorrMethod = "pearson",
    dpi: int = 300,
) -> plt.Figure:
    """Plot mean within-city correlation heatmap for daily features."""
    mean_df, _ = compute_within_city_correlation(daily_df, cols=cols, method=method)
    labels = [_label(c) for c in mean_df.columns]
    n = len(labels)

    fig_size = max(9.5, 0.52 * n)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.88))

    im = ax.imshow(mean_df.to_numpy(), cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    method_label = "Pearsona" if method == "pearson" else "Spearmana"
    cbar.set_label(f"Średnia korelacja {method_label} (wewnątrz miast)", fontsize=10)

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)

    values = mean_df.to_numpy()
    font_size = 7.0 if n <= 22 else 5.5
    for i in range(n):
        for j in range(n):
            val = values[i, j]
            if np.isnan(val):
                continue
            color = "white" if abs(val) >= 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=font_size)

    ax.set_title(
        f"Uśredniona macierz korelacji cech dziennych wewnątrz miast ({method_label})",
        fontsize=12,
        pad=14,
    )
    fig.tight_layout()

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")

    return fig


def compute_lagged_target_correlations(
    daily_df: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
    lags: Sequence[int] = (4, 3, 2),
    include_trends: bool = True,
    method: CorrMethod = "pearson",
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Compute lagged correlations of input days I1 (t-4), I2 (t-3), I3 (t-2) and
    window trends (I3 - I1) against day-O targets, averaged across cities.
    """
    cols = list(feature_cols) if feature_cols is not None else list(DEFAULT_CORR_FEATURES)
    lag_names = [f"I{idx + 1} (t-{lag})" for idx, lag in enumerate(lags)]
    col_names = list(lag_names) + (["Trend (I3−I1)"] if include_trends else [])

    targets = ("target_temp", "target_wind")
    per_city: dict[str, list[np.ndarray]] = {t: [] for t in targets}

    for _, grp in daily_df.groupby(level="city", sort=True):
        city_df = _reindex_city_daily(grp)
        for target in targets:
            y = city_df[target]
            mat = np.full((len(cols), len(col_names)), np.nan, dtype=float)
            for r_idx, feat in enumerate(cols):
                s = city_df[feat]
                for c_idx, lag in enumerate(lags):
                    mat[r_idx, c_idx] = _pairwise_corr(s.shift(lag), y, method=method)
                if include_trends:
                    trend = s.shift(min(lags)) - s.shift(max(lags))
                    mat[r_idx, -1] = _pairwise_corr(trend, y, method=method)
            per_city[target].append(mat)

    means: dict[str, pd.DataFrame] = {}
    stds: dict[str, pd.DataFrame] = {}
    for target in targets:
        stacked = np.stack(per_city[target], axis=0)
        with np.errstate(all="ignore"):
            means[target] = pd.DataFrame(
                np.nanmean(stacked, axis=0), index=cols, columns=col_names
            )
            stds[target] = pd.DataFrame(
                np.nanstd(stacked, axis=0), index=cols, columns=col_names
            )

    return means, stds


def plot_lagged_target_correlations(
    daily_df: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
    output_path: str | Path | None = None,
    method: CorrMethod = "pearson",
    dpi: int = 300,
) -> plt.Figure:
    """Plot two-panel heatmap of lagged correlations (I1, I2, I3, Trend) vs day-O targets."""
    means, _ = compute_lagged_target_correlations(
        daily_df, feature_cols=feature_cols, lags=(4, 3, 2), include_trends=True, method=method
    )
    temp_df = means["target_temp"]
    wind_df = means["target_wind"]

    row_labels = [_label(c) for c in temp_df.index]
    col_labels = list(temp_df.columns)
    n_rows = len(row_labels)

    fig, axes = plt.subplots(
        1, 2, figsize=(11.5, max(7.5, 0.38 * n_rows)), sharey=True
    )

    panels = [
        (axes[0], temp_df, "Cel: średnia temperatura dnia O", (-1.0, 1.0)),
        (axes[1], wind_df, "Cel: silny wiatr dnia O (≥ 6 m/s)", (-0.5, 0.5)),
    ]

    for ax, df, title, (vmin, vmax) in panels:
        vals = df.to_numpy()
        im = ax.imshow(vals, cmap="RdBu_r", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(np.arange(len(col_labels)))
        ax.set_xticklabels(col_labels, rotation=20, ha="right", fontsize=9)
        ax.set_yticks(np.arange(n_rows))
        ax.set_yticklabels(row_labels, fontsize=8.5)
        ax.set_title(title, fontsize=11, pad=10)

        thresh = 0.55 * vmax
        for i in range(n_rows):
            for j in range(len(col_labels)):
                v = vals[i, j]
                if np.isnan(v):
                    continue
                color = "white" if abs(v) >= thresh else "black"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=color, fontsize=8)

        cbar = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
        cbar.ax.tick_params(labelsize=8)

    method_label = "Pearsona" if method == "pearson" else "Spearmana"
    fig.suptitle(
        f"Korelacje opóźnione cech z okna I I I i trendu z celami dnia O ({method_label}, średnia po miastach)",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")

    return fig


def compute_acf_by_city(
    daily_df: pd.DataFrame,
    target_col: str,
    max_lag: int = 7,
) -> pd.DataFrame:
    """Compute daily autocorrelation function (lags 1..max_lag) separately for each city."""
    lags = list(range(1, max_lag + 1))
    rows: dict[str, list[float]] = {}

    for city, grp in daily_df.groupby(level="city", sort=True):
        city_df = _reindex_city_daily(grp)
        s = city_df[target_col]
        rows[str(city)] = [_pairwise_corr(s, s.shift(lag), method="pearson") for lag in lags]

    acf_df = pd.DataFrame.from_dict(rows, orient="index", columns=lags)
    acf_df.index.name = "city"
    return acf_df


def plot_target_acf(
    daily_df: pd.DataFrame,
    max_lag: int = 7,
    highlight_cities: Sequence[str] = ("Vancouver", "Chicago", "Phoenix"),
    output_path: str | Path | None = None,
    dpi: int = 300,
) -> plt.Figure:
    """Plot ACF for daily temperature and strong wind across all 36 cities."""
    acf_temp = compute_acf_by_city(daily_df, "target_temp", max_lag=max_lag)
    acf_wind = compute_acf_by_city(daily_df, "target_wind", max_lag=max_lag)
    lags = np.arange(1, max_lag + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    palette = ("#d95f02", "#1b9e77", "#7570b3")

    panels = [
        (axes[0], acf_temp, "Autokorelacja: średnia temperatura dzienna"),
        (axes[1], acf_wind, "Autokorelacja: silny wiatr (≥ 6 m/s)"),
    ]

    for ax, acf_df, title in panels:
        mean_acf = acf_df.mean(axis=0).to_numpy()
        q25 = acf_df.quantile(0.25, axis=0).to_numpy()
        q75 = acf_df.quantile(0.75, axis=0).to_numpy()

        ax.fill_between(
            lags, q25, q75, color="#4c72b0", alpha=0.20, label="Rozstęp Q25–Q75 (36 miast)"
        )
        ax.plot(
            lags, mean_acf, color="#1f4e79", marker="o", linewidth=2.2, label="Średnia (36 miast)"
        )

        for city, color in zip(highlight_cities, palette):
            if city in acf_df.index:
                ax.plot(
                    lags,
                    acf_df.loc[city].to_numpy(),
                    linestyle="--",
                    marker="s",
                    markersize=4.5,
                    linewidth=1.3,
                    color=color,
                    label=city,
                )

        ax.axvline(2, color="#b2182b", linestyle=":", linewidth=1.4, label="Horyzont I3 → O (lag 2)")
        ax.axvspan(2, 4, color="#b2182b", alpha=0.06)

        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Opóźnienie (dni)", fontsize=10)
        ax.set_xticks(lags)
        ax.set_ylim(-0.05, 1.02)
        ax.grid(True, linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Współczynnik autokorelacji (ACF)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=True,
        fontsize=8.5,
        bbox_to_anchor=(0.5, -0.06),
    )
    fig.suptitle("Funkcja autokorelacji zmiennych docelowych dla opóźnień 1–7 dni", fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")

    return fig


def plot_city_correlation_comparison(
    daily_df: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
    cities: Sequence[str] = ("Vancouver", "Chicago", "Phoenix"),
    lag: int = 2,
    output_path: str | Path | None = None,
    method: CorrMethod = "pearson",
    dpi: int = 300,
) -> plt.Figure:
    """Compare lag-2 (day I3 -> day O) feature-target correlations across contrasting cities."""
    cols = list(feature_cols) if feature_cols is not None else list(DEFAULT_CORR_FEATURES)
    available_cities = [c for c in cities if c in daily_df.index.get_level_values("city")]
    means_all, _ = compute_lagged_target_correlations(
        daily_df, feature_cols=cols, lags=(lag,), include_trends=False, method=method
    )

    col_names = [*available_cities, "Średnia (36 miast)"]
    tables: dict[str, pd.DataFrame] = {}

    for target in ("target_temp", "target_wind"):
        data = np.full((len(cols), len(col_names)), np.nan, dtype=float)
        for c_idx, city in enumerate(available_cities):
            city_df = _reindex_city_daily(daily_df.loc[[city]])
            y = city_df[target]
            for r_idx, feat in enumerate(cols):
                data[r_idx, c_idx] = _pairwise_corr(city_df[feat].shift(lag), y, method=method)
        data[:, -1] = means_all[target].iloc[:, 0].to_numpy()
        tables[target] = pd.DataFrame(data, index=cols, columns=col_names)

    row_labels = [_label(c) for c in cols]
    n_rows = len(row_labels)

    fig, axes = plt.subplots(
        1, 2, figsize=(11.5, max(7.5, 0.38 * n_rows)), sharey=True
    )
    panels = [
        (axes[0], tables["target_temp"], "Temperatura dnia O (cechy z dnia I3)", (-1.0, 1.0)),
        (axes[1], tables["target_wind"], "Silny wiatr dnia O (cechy z dnia I3)", (-0.5, 0.5)),
    ]

    for ax, df, title, (vmin, vmax) in panels:
        vals = df.to_numpy()
        im = ax.imshow(vals, cmap="RdBu_r", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(np.arange(len(col_names)))
        ax.set_xticklabels(col_names, rotation=18, ha="right", fontsize=9)
        ax.set_yticks(np.arange(n_rows))
        ax.set_yticklabels(row_labels, fontsize=8.5)
        ax.set_title(title, fontsize=11, pad=10)

        thresh = 0.55 * vmax
        for i in range(n_rows):
            for j in range(len(col_names)):
                v = vals[i, j]
                if np.isnan(v):
                    continue
                color = "white" if abs(v) >= thresh else "black"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=color, fontsize=8)

        cbar = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
        cbar.ax.tick_params(labelsize=8)

    method_label = "Pearsona" if method == "pearson" else "Spearmana"
    fig.suptitle(
        f"Porównanie korelacji (lag = {lag} dni) w wybranych strefach klimatycznych ({method_label})",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")

    return fig


def generate_all_eda_plots(
    data_dir: str | Path = "data",
    output_dir: str | Path = "report/figures",
    feature_cols: Sequence[str] | None = None,
    method: CorrMethod = "pearson",
    dpi: int = 300,
) -> list[Path]:
    """Load training data, aggregate daily, and generate all EDA PNG plots."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hourly_train = load_hourly_panel(data_dir=data_dir, split="train")
    daily_train = aggregate_daily(hourly_train)

    selected = list(feature_cols) if feature_cols is not None else list(DEFAULT_CORR_FEATURES)

    paths = [
        out_dir / "corr_within_city.png",
        out_dir / "corr_lagged_targets.png",
        out_dir / "acf_targets.png",
        out_dir / "corr_city_comparison.png",
    ]

    fig1 = plot_within_city_correlation(
        daily_train, cols=selected, output_path=paths[0], method=method, dpi=dpi
    )
    plt.close(fig1)

    fig2 = plot_lagged_target_correlations(
        daily_train,
        feature_cols=list(DAILY_FEATURE_COLS),
        output_path=paths[1],
        method=method,
        dpi=dpi,
    )
    plt.close(fig2)

    fig3 = plot_target_acf(daily_train, max_lag=7, output_path=paths[2], dpi=dpi)
    plt.close(fig3)

    fig4 = plot_city_correlation_comparison(
        daily_train, feature_cols=selected, lag=2, output_path=paths[3], method=method, dpi=dpi
    )
    plt.close(fig4)

    return paths


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generuje wykresy korelacji i autokorelacji (PNG) na podstawie danych treningowych."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("report/figures"))
    parser.add_argument("--method", choices=("pearson", "spearman"), default="pearson")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    saved = generate_all_eda_plots(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        method=args.method,
        dpi=args.dpi,
    )
    print("Wygenerowano wykresy:")
    for p in saved:
        print(f"  - {p}")
