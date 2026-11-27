"""Functions extracted from the investigation notebook."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from .config import BPS_PER_UNIT, Config, Regime, config_int, config_pair
from .premise_audit import DecisionGrid, TICKER_SUFFIX

# Cell 4.2: distribution audit - which standard family describes each data series, and how well?
FIT_SUBSAMPLE_SIZE = 20_000
MIN_AUDIT_OBSERVATIONS = 30
AUDIT_GRID_COLUMNS = 5
AUDIT_PANEL_WIDTH = 3.7
AUDIT_PANEL_HEIGHT = 3.1
AUDIT_HISTOGRAM_BINS = 60
DENSITY_CURVE_POINTS = 400
DISPLAY_QUANTILES = (0.001, 0.999)
QQ_POINT_COUNT = 200
QQ_PROBABILITY_BOUNDS = (0.001, 0.999)
HILL_TAIL_SHARE = 0.01
KS_VERDICT_BOUNDS: tuple[tuple[float, str], ...] = ((0.02, "excellent"), (0.05, "good"), (0.10, "fair"))
KS_VERDICT_BEYOND_BOUNDS = "poor"
REGIME_LABELS: dict[int, str] = {int(Regime.RISK_ON): "Risk-On", int(Regime.RISK_OFF): "Risk-Off"}
FrozenDistribution = stats.distributions.rv_frozen


class FitFamily(Enum):
    """Parametric families that the audit fits by maximum likelihood."""

    LOGNORMAL = "lognormal"
    EXPONENTIAL = "exponential"
    WEIBULL = "Weibull"
    NORMAL = "normal"
    STUDENT_T = "Student-t"


FAMILY_DISTRIBUTIONS: dict[FitFamily, stats.rv_continuous] = {
    FitFamily.LOGNORMAL: stats.lognorm,
    FitFamily.EXPONENTIAL: stats.expon,
    FitFamily.WEIBULL: stats.weibull_min,
    FitFamily.NORMAL: stats.norm,
    FitFamily.STUDENT_T: stats.t,
}
# Families of positive quantities are fitted with the location pinned at zero,
# otherwise the optimiser can trade location against scale and overfit.
ZERO_LOCATION_FAMILIES: frozenset[FitFamily] = frozenset(
    {FitFamily.LOGNORMAL, FitFamily.EXPONENTIAL, FitFamily.WEIBULL}
)
FAMILY_COLORS: dict[FitFamily, str] = {
    FitFamily.LOGNORMAL: "tab:blue",
    FitFamily.EXPONENTIAL: "tab:orange",
    FitFamily.WEIBULL: "tab:green",
    FitFamily.NORMAL: "tab:orange",
    FitFamily.STUDENT_T: "tab:red",
}


@dataclass(frozen=True)
class AuditSeries:
    """One observable data series and the families it is compared with."""

    label: str
    values: np.ndarray
    families: tuple[FitFamily, ...]
    is_log_axis: bool


@dataclass(frozen=True)
class FamilyFit:
    """A family fitted to one series, with its Kolmogorov-Smirnov distance."""

    series: AuditSeries
    family: FitFamily
    distribution: FrozenDistribution
    ks_distance: float


def etf_inter_arrival_seconds(etf: pd.DataFrame) -> np.ndarray:
    """
    Compute the time between consecutive trades of the same ETF within a session.

    :param etf: ``etf_events`` table.
    :return: Positive inter-arrival times in seconds.
    """
    ordered = etf.sort_values(["ticker", "timestamp"])
    gaps_sec = ordered.groupby(["ticker", "day"])["timestamp"].diff().dt.total_seconds()
    return gaps_sec[gaps_sec > 0.0].to_numpy()


def etf_minute_returns_bps(quotes: pd.DataFrame, grid: DecisionGrid) -> np.ndarray:
    """
    Compute 1-minute log returns of the ETF mid prices on the decision grid.

    :param quotes: Output of ``snapshot_etf_quotes``.
    :param grid: The decision grid.
    :return: Returns of both ETFs in bps, pooled; overnight gaps are excluded.
    """
    day = grid.frame["day"].to_numpy()
    returns: list[pd.Series] = []
    for suffix in TICKER_SUFFIX.values():
        log_mid = np.log(quotes[f"mid_price_{suffix}"])
        returns.append(log_mid.groupby(day).diff() * BPS_PER_UNIT)
    return pd.concat(returns).dropna().to_numpy()


def trace_reporting_lag_seconds(trace: pd.DataFrame) -> np.ndarray:
    """
    Compute the reporting lag of every TRACE print.

    :param trace: ``trace_events`` table.
    :return: Lag in seconds.
    """
    return (trace["dissemination_time"] - trace["execution_time"]).dt.total_seconds().to_numpy()


def etf_spread_bps_by_regime(etf: pd.DataFrame, market: pd.DataFrame) -> dict[int, np.ndarray]:
    """
    Compute the quoted ETF spread, grouped by the regime in force at the time of the quote.

    The spread level depends on the regime, so pooling regimes would give a
    two-humped series that no single family can describe.

    :param etf: ``etf_events`` table.
    :param market: ``market_state`` table.
    :return: Quoted spread in bps per regime code.
    """
    quotes = etf.sort_values("timestamp")[["timestamp", "mid_price", "bid", "ask"]]
    regimes = market.sort_values("timestamp")[["timestamp", "regime"]]
    labelled = pd.merge_asof(quotes, regimes, on="timestamp").dropna(subset=["regime"])
    spread_bps = (labelled["ask"] - labelled["bid"]) / labelled["mid_price"] * BPS_PER_UNIT
    return {
        int(regime_code): spread_bps[labelled["regime"] == regime_code].to_numpy()
        for regime_code in sorted(labelled["regime"].unique())
    }


def lag_mode_boundary_sec(config: Config) -> float:
    """
    Locate the boundary between the fast and the slow reporting mode.

    :param config: Configuration dictionary.
    :return: Geometric midpoint between the top of the fast range and the bottom of the slow range.
    """
    fast_high = config_pair(config, "trace_lag_fast_sec")[1]
    slow_low = config_pair(config, "trace_lag_slow_sec")[0]
    return float(np.sqrt(fast_high * slow_low))


def build_etf_audit_series(etf: pd.DataFrame, quotes: pd.DataFrame, grid: DecisionGrid) -> list[AuditSeries]:
    """
    Collect the series of the ETF tape that do not depend on the regime.

    :param etf: ``etf_events`` table.
    :param quotes: Output of ``snapshot_etf_quotes``.
    :param grid: The decision grid.
    :return: Series in display order.
    """
    return [
        AuditSeries(
            "ETF trade size (shares)", etf["size"].to_numpy(dtype=np.float64), (FitFamily.LOGNORMAL,), True
        ),
        AuditSeries(
            "ETF inter-arrival time (s)", etf_inter_arrival_seconds(etf),
            (FitFamily.EXPONENTIAL, FitFamily.WEIBULL), True,
        ),
        AuditSeries(
            "ETF 1-min mid return (bps)", etf_minute_returns_bps(quotes, grid),
            (FitFamily.NORMAL, FitFamily.STUDENT_T), False,
        ),
    ]


def build_trace_audit_series(trace: pd.DataFrame, config: Config) -> list[AuditSeries]:
    """
    Collect the series of the TRACE tape.

    :param trace: ``trace_events`` table.
    :param config: Configuration dictionary.
    :return: Series in display order.
    """
    lag_sec = trace_reporting_lag_seconds(trace)
    is_fast = lag_sec < lag_mode_boundary_sec(config)
    uncapped_notional = trace.loc[~trace["is_capped"], "notional"].to_numpy()
    return [
        AuditSeries("TRACE notional, uncapped ($)", uncapped_notional, (FitFamily.LOGNORMAL,), True),
        AuditSeries("TRACE lag, fast mode (s)", lag_sec[is_fast], (FitFamily.LOGNORMAL,), True),
        AuditSeries("TRACE lag, slow mode (s)", lag_sec[~is_fast], (FitFamily.LOGNORMAL,), True),
    ]


def build_regime_audit_series(etf: pd.DataFrame, market: pd.DataFrame) -> list[AuditSeries]:
    """
    Collect the series whose level depends on the regime, one series per regime.

    :param etf: ``etf_events`` table.
    :param market: ``market_state`` table.
    :return: Series in display order.
    """
    series: list[AuditSeries] = []
    for regime_code, spread_bps in etf_spread_bps_by_regime(etf, market).items():
        label = f"ETF quoted spread (bps), {REGIME_LABELS[regime_code]}"
        series.append(AuditSeries(label, spread_bps, (FitFamily.LOGNORMAL,), False))
    for column, name in (("vix", "VIX"), ("dispersion_bps", "Dispersion (bps)")):
        for regime_code in sorted(market["regime"].unique()):
            values = market.loc[market["regime"] == regime_code, column].to_numpy()
            label = f"{name}, {REGIME_LABELS[int(regime_code)]}"
            series.append(AuditSeries(label, values, (FitFamily.LOGNORMAL,), False))
    series.append(
        AuditSeries(
            "CDX change (bps per min)", market["cdx_chg_bps"].to_numpy(), (FitFamily.NORMAL, FitFamily.STUDENT_T), False
        )
    )
    return series


def fit_family(series: AuditSeries, family: FitFamily, rng: np.random.Generator) -> FamilyFit:
    """
    Fit one family to one series by maximum likelihood and measure the fit.

    Parameters are estimated on a random subsample to keep the notebook fast;
    the Kolmogorov-Smirnov distance is measured on every observation.

    :param series: The series.
    :param family: The family to fit.
    :param rng: Random generator for the subsample.
    :return: The fitted family.
    :raises ValueError: If the series is too short to fit.
    """
    if series.values.size < MIN_AUDIT_OBSERVATIONS:
        raise ValueError(f"'{series.label}' has {series.values.size} observations; too few to fit a distribution")
    if series.values.size > FIT_SUBSAMPLE_SIZE:
        sample = rng.choice(series.values, FIT_SUBSAMPLE_SIZE, replace=False)
    else:
        sample = series.values
    distribution = FAMILY_DISTRIBUTIONS[family]
    if family in ZERO_LOCATION_FAMILIES:
        parameters = distribution.fit(sample, floc=0.0)
    else:
        parameters = distribution.fit(sample)
    frozen = distribution(*parameters)
    ks_distance = float(stats.kstest(series.values, frozen.cdf).statistic)
    return FamilyFit(series=series, family=family, distribution=frozen, ks_distance=ks_distance)


def fit_all_series(all_series: list[AuditSeries], config: Config) -> list[list[FamilyFit]]:
    """
    Fit every candidate family to every series.

    :param all_series: Series to audit.
    :param config: Configuration dictionary.
    :return: One list of fits per series, best fit first.
    """
    rng = np.random.default_rng(config_int(config, "seed"))
    fits_by_series: list[list[FamilyFit]] = []
    for series in all_series:
        fits = [fit_family(series, family, rng) for family in series.families]
        fits_by_series.append(sorted(fits, key=lambda fit: fit.ks_distance))
    return fits_by_series


def ks_verdict(ks_distance: float) -> str:
    """
    Translate a Kolmogorov-Smirnov distance into a plain-language verdict.

    The distance is the largest gap between the empirical and the fitted CDF.
    It is used instead of a p-value because, with tens of thousands of
    dependent observations, a p-value rejects every family.

    :param ks_distance: Largest absolute CDF gap, between 0 and 1.
    :return: One of excellent, good, fair, poor.
    """
    for upper_bound, verdict in KS_VERDICT_BOUNDS:
        if ks_distance < upper_bound:
            return verdict
    return KS_VERDICT_BEYOND_BOUNDS


def describe_parameters(fit: FamilyFit) -> str:
    """
    Describe the fitted parameters in the family's usual terms.

    :param fit: The fitted family.
    :return: Short parameter description.
    :raises ValueError: If the family is unknown.
    """
    arguments = fit.distribution.args
    if fit.family == FitFamily.LOGNORMAL:
        return f"median {arguments[2]:,.3g}, sigma {arguments[0]:.2f}"
    if fit.family == FitFamily.EXPONENTIAL:
        return f"mean {arguments[1]:,.3g}"
    if fit.family == FitFamily.WEIBULL:
        return f"shape {arguments[0]:.2f}, scale {arguments[2]:,.3g}"
    if fit.family == FitFamily.NORMAL:
        return f"mean {arguments[0]:.3g}, std {arguments[1]:.3g}"
    if fit.family == FitFamily.STUDENT_T:
        return f"dof {arguments[0]:.1f}, scale {arguments[2]:.3g}"
    raise ValueError(f"no parameter description for family {fit.family}")


def build_fit_table(fits_by_series: list[list[FamilyFit]]) -> pd.DataFrame:
    """
    Tabulate every fit with its distance and verdict.

    :param fits_by_series: Output of ``fit_all_series``.
    :return: One row per (series, family); the best family of a series comes first.
    """
    rows: list[dict[str, str | float | int]] = []
    for fits in fits_by_series:
        for fit in fits:
            rows.append(
                {
                    "series": fit.series.label,
                    "family": fit.family.value,
                    "observations": int(fit.series.values.size),
                    "fitted parameters": describe_parameters(fit),
                    "KS distance": fit.ks_distance,
                    "fit": ks_verdict(fit.ks_distance),
                }
            )
    return pd.DataFrame(rows).set_index(["series", "family"])


def fitted_density(fit: FamilyFit, plot_positions: np.ndarray) -> np.ndarray:
    """
    Evaluate the fitted density in the coordinates of the histogram.

    :param fit: The fitted family.
    :param plot_positions: Positions on the x axis (log10 units for log-axis series).
    :return: Density per unit of the x axis.
    """
    if fit.series.is_log_axis:
        values = 10.0**plot_positions
        # Change of variable: density per unit of log10(x) is pdf(x) * x * ln(10).
        return fit.distribution.pdf(values) * values * np.log(10.0)
    return fit.distribution.pdf(plot_positions)


def plot_fit_panel(axis: plt.Axes, fits: list[FamilyFit]) -> None:
    """
    Draw the histogram of one series with its fitted densities.

    :param axis: Target axis.
    :param fits: Fits of the series, best first.
    :return: None.
    """
    series = fits[0].series
    if series.is_log_axis:
        plotted = np.log10(series.values)
        axis.set_xlabel("log10 scale")
    else:
        low, high = np.quantile(series.values, DISPLAY_QUANTILES)
        plotted = series.values[(series.values >= low) & (series.values <= high)]
        axis.set_xlabel("")
    sns.histplot(x=plotted, stat="density", bins=AUDIT_HISTOGRAM_BINS, color="lightgray", edgecolor="white", ax=axis)
    positions = np.linspace(plotted.min(), plotted.max(), DENSITY_CURVE_POINTS)
    for fit in fits:
        axis.plot(
            positions, fitted_density(fit, positions), color=FAMILY_COLORS[fit.family], linewidth=1.8,
            label=f"{fit.family.value} (D={fit.ks_distance:.3f})",
        )
    axis.set_title(series.label, fontsize=10)
    axis.set_ylabel("")
    axis.legend(fontsize=7, loc="upper right")


def plot_qq_panel(axis: plt.Axes, best_fit: FamilyFit) -> None:
    """
    Draw a quantile-quantile plot of one series against its best-fitting family.

    :param axis: Target axis.
    :param best_fit: Best fit of the series.
    :return: None.
    """
    probabilities = np.linspace(QQ_PROBABILITY_BOUNDS[0], QQ_PROBABILITY_BOUNDS[1], QQ_POINT_COUNT)
    sample_quantiles = np.quantile(best_fit.series.values, probabilities)
    fitted_quantiles = best_fit.distribution.ppf(probabilities)
    sns.scatterplot(x=fitted_quantiles, y=sample_quantiles, s=12, color="tab:blue", edgecolor=None, ax=axis)
    lowest_quantile = min(fitted_quantiles.min(), sample_quantiles.min())
    highest_quantile = max(fitted_quantiles.max(), sample_quantiles.max())
    diagonal = [lowest_quantile, highest_quantile]
    axis.plot(diagonal, diagonal, color="tab:red", linewidth=1.0)
    if best_fit.series.is_log_axis:
        axis.set_xscale("log")
        axis.set_yscale("log")
    axis.set_title(f"{best_fit.series.label}\nvs fitted {best_fit.family.value}", fontsize=9)
    axis.set_xlabel("fitted quantile", fontsize=8)
    axis.set_ylabel("data quantile", fontsize=8)


def create_audit_grid(n_panels: int, title: str) -> tuple[plt.Figure, list[plt.Axes]]:
    """
    Create a grid of panels, hiding the ones that stay empty.

    :param n_panels: Number of panels needed.
    :param title: Figure title.
    :return: The figure and the axes that will be drawn on.
    """
    n_rows = int(np.ceil(n_panels / AUDIT_GRID_COLUMNS))
    figure, axes = plt.subplots(
        n_rows, AUDIT_GRID_COLUMNS, figsize=(AUDIT_PANEL_WIDTH * AUDIT_GRID_COLUMNS, AUDIT_PANEL_HEIGHT * n_rows)
    )
    flat_axes = list(np.atleast_1d(axes).ravel())
    for unused_axis in flat_axes[n_panels:]:
        unused_axis.set_visible(False)
    figure.suptitle(title, fontsize=12)
    return figure, flat_axes[:n_panels]


def plot_distribution_audit(fits_by_series: list[list[FamilyFit]]) -> None:
    """
    Plot the fitted densities and the quantile-quantile checks of every series.

    :param fits_by_series: Output of ``fit_all_series``.
    :return: None.
    """
    density_figure, density_axes = create_audit_grid(
        len(fits_by_series), "Data series versus fitted families (D = Kolmogorov-Smirnov distance)"
    )
    for axis, fits in zip(density_axes, fits_by_series, strict=True):
        plot_fit_panel(axis, fits)
    density_figure.tight_layout()
    plt.show()
    qq_figure, qq_axes = create_audit_grid(
        len(fits_by_series), "Quantile-quantile check against the best family (points on the line = perfect fit)"
    )
    for axis, fits in zip(qq_axes, fits_by_series, strict=True):
        plot_qq_panel(axis, fits[0])
    qq_figure.tight_layout()
    plt.show()


def hill_tail_exponent(values: np.ndarray) -> float:
    """
    Estimate the power-law exponent of the upper tail with the Hill estimator.

    :param values: Positive observations.
    :return: Tail exponent of the largest ``HILL_TAIL_SHARE`` of the observations.
    """
    n_tail = int(np.ceil(HILL_TAIL_SHARE * values.size))
    largest = np.sort(values)[-(n_tail + 1):]
    return float(1.0 / np.mean(np.log(largest[1:] / largest[0])))


def build_shape_statistics(etf: pd.DataFrame, trace: pd.DataFrame, all_series: list[AuditSeries],
                           config: Config) -> pd.Series:
    """
    Compute the shape statistics that a density fit alone does not show.

    :param etf: ``etf_events`` table.
    :param trace: ``trace_events`` table.
    :param all_series: Output of the series builders.
    :param config: Configuration dictionary.
    :return: Statistics indexed by a descriptive name.
    """
    values_by_label = {series.label: series.values for series in all_series}
    sizes = values_by_label["ETF trade size (shares)"]
    gaps_sec = values_by_label["ETF inter-arrival time (s)"]
    etf_returns_bps = values_by_label["ETF 1-min mid return (bps)"]
    cdx_changes_bps = values_by_label["CDX change (bps per min)"]
    lag_sec = trace_reporting_lag_seconds(trace)
    return pd.Series(
        {
            "ETF trades in multiples of 100 shares (share)": float(np.mean(sizes % 100.0 == 0.0)),
            "ETF trade size tail exponent (Hill, largest 1%)": hill_tail_exponent(sizes),
            "ETF inter-arrival std / mean (Poisson = 1)": float(gaps_sec.std() / gaps_sec.mean()),
            "ETF 1-min return excess kurtosis (normal = 0)": float(stats.kurtosis(etf_returns_bps)),
            "CDX change excess kurtosis (normal = 0)": float(stats.kurtosis(cdx_changes_bps)),
            "TRACE prints at the dissemination cap (share)": float(trace["is_capped"].mean()),
            "TRACE prints in the slow lag mode (share)": float(np.mean(lag_sec >= lag_mode_boundary_sec(config))),
        },
        name="value",
    )


def print_fit_commentary(fits_by_series: list[list[FamilyFit]]) -> None:
    """
    Print one sentence per series on how well the candidate families fit.

    :param fits_by_series: Output of ``fit_all_series``.
    :return: None.
    """
    print("How good is the fit? (KS distance: below 0.02 excellent, below 0.05 good, below 0.10 fair, else poor)")
    for fits in fits_by_series:
        best = fits[0]
        sentence = (
            f"- {best.series.label}: {best.family.value} is {ks_verdict(best.ks_distance)} (D = {best.ks_distance:.3f})"
        )
        for other in fits[1:]:
            sentence += f"; {other.family.value} is {ks_verdict(other.ks_distance)} (D = {other.ks_distance:.3f})"
        print(sentence + ".")
