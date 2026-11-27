"""Functions extracted from the investigation notebook."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import BPS_PER_UNIT, Config, ETF_EVENT_COLUMNS, MARKET_STATE_COLUMNS, Regime, SECONDS_PER_MINUTE, TICKER_A, TICKER_B, TRACE_EVENT_COLUMNS, TraceTimeColumn, config_flag, config_number

# Cell 4: data and premise audit (pre-modeling diagnostics).
# From here on the notebook reads only etf_events, trace_events, market_state and CONFIG.
LAG_PERCENTILES: tuple[int, ...] = (50, 90, 99)
LAG_HISTOGRAM_BINS = 60
LAG_LABEL_TOP_SHARE = 0.92
LAG_LABEL_STEP_SHARE = 0.09
ETF_QUOTE_FIELDS: tuple[str, ...] = ("mid_price", "bid", "ask", "stale_nav")
MARKET_STATE_FIELDS: tuple[str, ...] = ("cdx_chg_bps", "vix", "dispersion_bps", "regime")
TICKER_SUFFIX: dict[str, str] = {TICKER_A: "a", TICKER_B: "b"}
ETF_COMPONENT_COLOR = "tab:blue"
NAV_COMPONENT_COLOR = "tab:orange"


@dataclass(frozen=True)
class DecisionGrid:
    """
    The decision grid shared by every feature.

    ``frame`` holds ``day``, ``timestamp``, ``sec_of_day`` and ``clock_sec``
    (seconds since ``origin``); ``origin`` is midnight of the first grid day.
    """

    frame: pd.DataFrame
    origin: pd.Timestamp


def validate_input_schemas(etf: pd.DataFrame, trace: pd.DataFrame, market: pd.DataFrame) -> None:
    """
    Check the three input tables against the production schemas.

    :param etf: ``etf_events`` table.
    :param trace: ``trace_events`` table.
    :param market: ``market_state`` table.
    :return: None.
    :raises ValueError: If a required column is missing or a print is disseminated before it executes.
    """
    required = (
        ("etf_events", etf, ETF_EVENT_COLUMNS),
        ("trace_events", trace, TRACE_EVENT_COLUMNS),
        ("market_state", market, MARKET_STATE_COLUMNS),
    )
    for table_name, table, columns in required:
        missing = [column for column in columns if column not in table.columns]
        if len(missing) > 0:
            raise ValueError(f"{table_name} is missing required columns: {missing}")
    reported_early = trace["dissemination_time"] < trace["execution_time"]
    if bool(reported_early.any()):
        raise ValueError(f"{int(reported_early.sum())} TRACE prints are disseminated before execution")


def resolve_trace_time_column(config: Config) -> TraceTimeColumn:
    """
    Select the TRACE timestamp that drives the event clock.

    :param config: Configuration dictionary.
    :return: ``dissemination_time`` unless the leaky stress test is switched on.
    """
    if config_flag(config, "use_leaky_execution_time"):
        return TraceTimeColumn.EXECUTION
    return TraceTimeColumn.DISSEMINATION


def assert_trace_clock_guardrail(trace_time_column: TraceTimeColumn, config: Config) -> None:
    """
    Leakage guardrail: the TRACE event clock must be the public dissemination time.

    The only permitted exception is the intentional lookahead stress test.

    :param trace_time_column: Timestamp column about to be used as the event clock.
    :param config: Configuration dictionary.
    :return: None.
    :raises AssertionError: If execution time is used without the stress-test toggle.
    """
    is_leak_intended = config_flag(config, "use_leaky_execution_time")
    assert trace_time_column == TraceTimeColumn.DISSEMINATION or is_leak_intended, (
        "TRACE event clock must be dissemination_time unless use_leaky_execution_time=True"
    )


def to_clock_seconds(timestamps: pd.Series, origin: pd.Timestamp) -> np.ndarray:
    """
    Convert timestamps to float seconds since the grid origin.

    :param timestamps: Timestamp column.
    :param origin: Grid origin.
    :return: Seconds since the origin.
    """
    return ((timestamps - origin) / pd.Timedelta(seconds=1)).to_numpy(dtype=np.float64)


def build_decision_grid(market: pd.DataFrame, config: Config) -> DecisionGrid:
    """
    Build the decision grid for every trading day present in ``market_state``.

    :param market: ``market_state`` table (supplies the day-to-date calendar).
    :param config: Configuration dictionary.
    :return: The decision grid.
    """
    grid_freq_sec = config_number(config, "grid_freq_sec")
    sec_of_day_axis = np.arange(
        config_number(config, "session_start_sec"),
        config_number(config, "session_end_sec") + grid_freq_sec / 2.0,
        grid_freq_sec,
    )
    session_dates = market.groupby("day")["timestamp"].min().dt.normalize().sort_index()
    origin = session_dates.min()
    day_offset_sec = to_clock_seconds(session_dates, origin)
    n_days = session_dates.size
    n_steps = sec_of_day_axis.size
    sec_of_day = np.tile(sec_of_day_axis, n_days)
    clock_sec = np.repeat(day_offset_sec, n_steps) + sec_of_day
    frame = pd.DataFrame(
        {
            "day": np.repeat(session_dates.index.to_numpy(), n_steps),
            "timestamp": origin + pd.to_timedelta(clock_sec, unit="s"),
            "sec_of_day": sec_of_day,
            "clock_sec": clock_sec,
        }
    )
    return DecisionGrid(frame=frame, origin=origin)


def snapshot_asof(
    event_clock_sec: np.ndarray, event_day: np.ndarray, event_values: pd.DataFrame, grid: DecisionGrid
) -> pd.DataFrame:
    """
    Take the last observation at or before every grid time, within the same day.

    Grid points with no earlier same-day observation are left as NaN rather than
    filled from a previous session.

    :param event_clock_sec: Observation times, sorted ascending.
    :param event_day: Trading day of every observation.
    :param event_values: Numeric columns to snapshot, aligned with the observations.
    :param grid: The decision grid.
    :return: Snapshot values aligned with the grid rows.
    :raises ValueError: If the observations are not sorted by time.
    """
    if bool(np.any(np.diff(event_clock_sec) < 0.0)):
        raise ValueError("observations must be sorted by time before an as-of snapshot")
    n_grid = len(grid.frame)
    if event_clock_sec.size == 0:
        empty = np.full((n_grid, event_values.shape[1]), np.nan)
        return pd.DataFrame(empty, columns=event_values.columns, index=grid.frame.index)
    last_index = np.searchsorted(event_clock_sec, grid.frame["clock_sec"].to_numpy(), side="right") - 1
    safe_index = np.clip(last_index, 0, None)
    is_available = (last_index >= 0) & (event_day[safe_index] == grid.frame["day"].to_numpy())
    values = event_values.to_numpy(dtype=np.float64)[safe_index]
    values[~is_available] = np.nan
    return pd.DataFrame(values, columns=event_values.columns, index=grid.frame.index)


def snapshot_etf_quotes(etf: pd.DataFrame, grid: DecisionGrid) -> pd.DataFrame:
    """
    Snapshot the latest quote and stale NAV of both ETFs onto the grid.

    :param etf: ``etf_events`` table.
    :param grid: The decision grid.
    :return: Columns ``<field>_a`` / ``<field>_b`` for every quote field.
    """
    snapshots: list[pd.DataFrame] = []
    for ticker, suffix in TICKER_SUFFIX.items():
        ticker_events = etf.loc[etf["ticker"] == ticker].sort_values("timestamp", kind="stable")
        snapshot = snapshot_asof(
            to_clock_seconds(ticker_events["timestamp"], grid.origin),
            ticker_events["day"].to_numpy(),
            ticker_events[list(ETF_QUOTE_FIELDS)],
            grid,
        )
        snapshots.append(snapshot.add_suffix(f"_{suffix}"))
    return pd.concat(snapshots, axis=1)


def snapshot_market_state(market: pd.DataFrame, grid: DecisionGrid) -> pd.DataFrame:
    """
    Snapshot the latest market-state row onto the grid.

    :param market: ``market_state`` table.
    :param grid: The decision grid.
    :return: Market-state fields aligned with the grid rows.
    """
    ordered = market.sort_values("timestamp", kind="stable")
    return snapshot_asof(
        to_clock_seconds(ordered["timestamp"], grid.origin),
        ordered["day"].to_numpy(),
        ordered[list(MARKET_STATE_FIELDS)],
        grid,
    )


def relative_premium_bps(quotes: pd.DataFrame) -> pd.Series:
    """
    Compute the relative premium Delta P_AB against the published (stale) NAVs.

    Log premiums are used so that changes decompose exactly into an ETF price
    part and a NAV part.

    :param quotes: Output of ``snapshot_etf_quotes``.
    :return: Relative premium in bps.
    """
    premium_a = np.log(quotes["mid_price_a"] / quotes["stale_nav_a"])
    premium_b = np.log(quotes["mid_price_b"] / quotes["stale_nav_b"])
    return (premium_a - premium_b) * BPS_PER_UNIT


def horizon_steps(config: Config) -> int:
    """
    Express the target horizon in grid steps.

    :param config: Configuration dictionary.
    :return: Number of grid steps in the horizon.
    :raises ValueError: If the horizon is not a whole number of grid steps.
    """
    steps = config_number(config, "horizon_sec") / config_number(config, "grid_freq_sec")
    if steps != round(steps):
        raise ValueError("horizon_sec must be a whole multiple of grid_freq_sec")
    return int(round(steps))


def value_ahead_within_day(values: pd.Series, grid: DecisionGrid, steps: int) -> pd.Series:
    """
    Look up the value ``steps`` grid rows later in the same session.

    :param values: Series aligned with the grid rows.
    :param grid: The decision grid.
    :param steps: Number of grid rows to look ahead.
    :return: Future values; NaN where the horizon runs past the close.
    """
    return values.groupby(grid.frame["day"].to_numpy()).shift(-steps)


def summarize_trace_lags(trace: pd.DataFrame) -> pd.Series:
    """
    Summarise the TRACE reporting lag distribution.

    :param trace: ``trace_events`` table.
    :return: Lag percentiles in seconds.
    """
    lag_sec = (trace["dissemination_time"] - trace["execution_time"]) / pd.Timedelta(seconds=1)
    percentiles = np.percentile(lag_sec.to_numpy(), LAG_PERCENTILES)
    return pd.Series(percentiles, index=[f"p{level}" for level in LAG_PERCENTILES], name="lag_sec")


def plot_trace_lag_histogram(trace: pd.DataFrame, lag_summary: pd.Series) -> None:
    """
    Plot the TRACE reporting lag on a log axis so both modes are visible.

    :param trace: ``trace_events`` table.
    :param lag_summary: Output of ``summarize_trace_lags``.
    :return: None.
    """
    lag_sec = ((trace["dissemination_time"] - trace["execution_time"]) / pd.Timedelta(seconds=1)).to_numpy()
    bins = np.logspace(np.log10(lag_sec.min()), np.log10(lag_sec.max()), LAG_HISTOGRAM_BINS)
    figure, axis = plt.subplots()
    axis.hist(lag_sec, bins=bins, color="tab:gray")
    axis_top = axis.get_ylim()[1]
    for position, (label, value) in enumerate(lag_summary.items()):
        # Labels step downward so that neighbouring percentiles do not overprint each other.
        label_height = axis_top * (LAG_LABEL_TOP_SHARE - LAG_LABEL_STEP_SHARE * position)
        axis.axvline(value, linestyle="--", color="tab:red", linewidth=1.0)
        axis.text(value, label_height, f" {label}={value:.0f}s", color="tab:red", ha="right")
    axis.set_xscale("log")
    axis.set_xlabel("dissemination_time - execution_time (seconds, log scale)")
    axis.set_ylabel("TRACE prints")
    axis.set_title("TRACE reporting lag: fast electronic prints versus slow voice blocks")
    plt.show()


def decompose_gap_closure(
    grid: DecisionGrid, quotes: pd.DataFrame, market_snapshot: pd.DataFrame, config: Config
) -> pd.DataFrame:
    """
    Split the next-horizon closure of wide relative premiums into its two sources.

    Closure is positive when the gap narrows. ``etf_part_bps`` is the tradable
    ETF price convergence; ``nav_part_bps`` is the stale NAV catching up.

    :param grid: The decision grid.
    :param quotes: Output of ``snapshot_etf_quotes``.
    :param market_snapshot: Output of ``snapshot_market_state``.
    :param config: Configuration dictionary.
    :return: One row per grid point whose relative premium exceeds the entry threshold.
    """
    steps = horizon_steps(config)
    premium = relative_premium_bps(quotes)
    log_price_gap = np.log(quotes["mid_price_a"] / quotes["mid_price_b"]) * BPS_PER_UNIT
    log_nav_gap = np.log(quotes["stale_nav_a"] / quotes["stale_nav_b"]) * BPS_PER_UNIT
    direction = np.sign(premium)
    decomposition = pd.DataFrame(
        {
            "rel_prem_bps": premium,
            "etf_part_bps": -direction * (value_ahead_within_day(log_price_gap, grid, steps) - log_price_gap),
            "nav_part_bps": direction * (value_ahead_within_day(log_nav_gap, grid, steps) - log_nav_gap),
            "regime": market_snapshot["regime"],
            "dispersion_bps": market_snapshot["dispersion_bps"],
        }
    )
    decomposition["closure_bps"] = decomposition["etf_part_bps"] + decomposition["nav_part_bps"]
    is_wide = decomposition["rel_prem_bps"].abs() > config_number(config, "entry_threshold_bps")
    return decomposition.loc[is_wide].dropna()


def gap_closure_groups(decomposition: pd.DataFrame, config: Config) -> dict[str, pd.Series]:
    """
    Define the regime and dispersion groups shown in the decomposition chart.

    :param decomposition: Output of ``decompose_gap_closure``.
    :param config: Configuration dictionary.
    :return: Boolean row masks keyed by group label.
    """
    dispersion_split = decomposition["dispersion_bps"].quantile(config_number(config, "dispersion_split_quantile"))
    return {
        "All": pd.Series(True, index=decomposition.index),
        "Risk-On": decomposition["regime"] == int(Regime.RISK_ON),
        "Risk-Off": decomposition["regime"] == int(Regime.RISK_OFF),
        "Low dispersion": decomposition["dispersion_bps"] <= dispersion_split,
        "High dispersion": decomposition["dispersion_bps"] > dispersion_split,
    }


def summarize_gap_closure(decomposition: pd.DataFrame, config: Config) -> pd.DataFrame:
    """
    Aggregate the closure decomposition by regime and dispersion group.

    Source shares are measured over the grid points whose gap actually closed,
    so that widening episodes do not flip the sign of the denominator.

    :param decomposition: Output of ``decompose_gap_closure``.
    :param config: Configuration dictionary.
    :return: One row per group with counts, mean closure, and source shares.
    """
    rows: list[dict[str, float | str]] = []
    for label, mask in gap_closure_groups(decomposition, config).items():
        group = decomposition.loc[mask]
        closing = group.loc[group["closure_bps"] > 0.0]
        total_closure = closing["closure_bps"].sum()
        rows.append(
            {
                "group": label,
                "grid_points": float(len(group)),
                "share_closing": float((group["closure_bps"] > 0.0).mean()),
                "mean_closure_bps": float(group["closure_bps"].mean()),
                "mean_etf_part_bps": float(group["etf_part_bps"].mean()),
                "mean_nav_part_bps": float(group["nav_part_bps"].mean()),
                "etf_share_of_closure": float(closing["etf_part_bps"].sum() / total_closure),
                "nav_share_of_closure": float(closing["nav_part_bps"].sum() / total_closure),
            }
        )
    return pd.DataFrame(rows).set_index("group")


def plot_gap_closure_decomposition(summary: pd.DataFrame, config: Config) -> None:
    """
    Plot the stacked shares of gap closure by source.

    :param summary: Output of ``summarize_gap_closure``.
    :param config: Configuration dictionary.
    :return: None.
    """
    horizon_min = config_number(config, "horizon_sec") / SECONDS_PER_MINUTE
    figure, axis = plt.subplots()
    axis.bar(
        summary.index, summary["etf_share_of_closure"],
        color=ETF_COMPONENT_COLOR, label="Tradable ETF price convergence",
    )
    axis.bar(
        summary.index, summary["nav_share_of_closure"], bottom=summary["etf_share_of_closure"],
        color=NAV_COMPONENT_COLOR, label="Stale-NAV catch-up (not tradable)",
    )
    axis.set_ylabel(f"Share of next {horizon_min:.0f}-minute gap closure")
    axis.set_title("Where does the gap closure come from when |Delta P_AB| exceeds the entry threshold?")
    axis.legend(loc="lower right")
    plt.show()


# Diagnostic 0: schema contract of the three inputs.
