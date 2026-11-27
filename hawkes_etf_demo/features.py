"""Functions extracted from the investigation notebook."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import BPS_PER_UNIT, Config, Regime, SECONDS_PER_MINUTE, TraceTimeColumn, config_int, config_int_list, config_number
from .premise_audit import DecisionGrid, TICKER_SUFFIX, assert_trace_clock_guardrail, build_decision_grid, horizon_steps, relative_premium_bps, resolve_trace_time_column, snapshot_etf_quotes, snapshot_market_state, to_clock_seconds, value_ahead_within_day
from .presentation import FIGURE_SIZE
from .flow_mapper import HawkesChannel, compute_hawkes_states, half_life_decay_rates, hawkes_state_column

# Cell 6: feature matrix and tradable target construction.
MILLION = 1.0e6
CAUSALITY_TOLERANCE = 1.0e-8
IMBALANCE_GROUPS: dict[str, tuple[HawkesChannel, HawkesChannel]] = {
    "etf_a": (HawkesChannel.ETF_A_BUY, HawkesChannel.ETF_A_SELL),
    "etf_b": (HawkesChannel.ETF_B_BUY, HawkesChannel.ETF_B_SELL),
    "pcf": (HawkesChannel.PCF_BUY, HawkesChannel.PCF_SELL),
    "peer": (HawkesChannel.PEER_BUY, HawkesChannel.PEER_SELL),
}
HAWKES_INTERACTION_PREFIXES: tuple[str, ...] = ("hawkes_ofi_div_", "hawkes_imb_pcf_", "hawkes_imb_peer_")
BAR_INTERACTION_PREFIXES: tuple[str, ...] = ("bar_ofi_div_", "bar_imb_trace_")
INTERACTION_NAME_PREFIX = "rel_prem_x"
TARGET_DISPLAY_QUANTILES = (0.01, 0.99)
SIGNAL_HEATMAP_ROWS: dict[str, str] = {
    "hawkes_ofi_div_": "Delta P x ETF OFI divergence",
    "hawkes_imb_pcf_": "Delta P x PCF TRACE imbalance",
    "hawkes_imb_peer_": "Delta P x peer TRACE imbalance",
}


class FeatureBlock(Enum):
    """Feature blocks that the ablation models are assembled from."""

    VALUATION = "Block 1: Valuation"
    HAWKES = "Block 2: Hawkes"
    MARKET_STATE = "Block 3: Market State"
    DISPERSION = "Block 4: Dispersion"
    HAWKES_INTERACTION = "Block 4: Delta P x Hawkes flow"
    SIMPLE_BARS = "Simple volume bars"
    BAR_INTERACTION = "Delta P x bar flow"


@dataclass(frozen=True)
class FeatureSet:
    """Grid-level features and targets plus the column names of every block."""

    frame: pd.DataFrame
    columns_by_block: dict[FeatureBlock, list[str]]


def build_valuation_block(grid: DecisionGrid, premium: pd.Series, config: Config) -> pd.DataFrame:
    """
    Build Block 1: relative premium, rolling z-score, momentum, minutes to close.

    Rolling statistics restart every session so that no overnight gap is bridged.

    :param grid: The decision grid.
    :param premium: Relative premium in bps, aligned with the grid rows.
    :param config: Configuration dictionary.
    :return: Block 1 columns.
    """
    grid_freq_sec = config_number(config, "grid_freq_sec")
    day = grid.frame["day"].to_numpy()
    window_bars = int(round(config_number(config, "zscore_window_min") * SECONDS_PER_MINUTE / grid_freq_sec))
    rolling = premium.groupby(day).rolling(window_bars, min_periods=config_int(config, "zscore_min_periods"))
    rolling_mean = rolling.mean().reset_index(level=0, drop=True)
    rolling_std = rolling.std().reset_index(level=0, drop=True)
    block = pd.DataFrame({"rel_prem_bps": premium})
    block["rel_prem_zscore"] = (premium - rolling_mean) / rolling_std
    for window_sec in config_int_list(config, "momentum_windows_sec"):
        lag_bars = int(round(window_sec / grid_freq_sec))
        block[f"rel_prem_mom_{window_sec}s"] = premium - premium.groupby(day).shift(lag_bars)
    seconds_to_close = config_number(config, "session_end_sec") - grid.frame["sec_of_day"]
    block["minutes_to_close"] = seconds_to_close / SECONDS_PER_MINUTE
    return block


def build_hawkes_block(states: pd.DataFrame, config: Config) -> pd.DataFrame:
    """
    Build Block 2: buy-minus-sell intensity imbalances and cross-ETF OFI divergence.

    States are scaled by their decay rate so that every half-life is expressed
    as an intensity (marks per second) and the timescales are comparable.

    :param states: Output of ``compute_hawkes_states``.
    :param config: Configuration dictionary.
    :return: Block 2 columns.
    """
    half_lives_sec = config_int_list(config, "half_lives_sec")
    decay_rates = half_life_decay_rates(half_lives_sec)
    block = pd.DataFrame(index=states.index)
    for half_life_sec, decay_rate in zip(half_lives_sec, decay_rates, strict=True):
        for group, (buy_channel, sell_channel) in IMBALANCE_GROUPS.items():
            buy_state = states[hawkes_state_column(buy_channel, half_life_sec)]
            sell_state = states[hawkes_state_column(sell_channel, half_life_sec)]
            block[f"hawkes_imb_{group}_{half_life_sec}s"] = decay_rate * (buy_state - sell_state)
        block[f"hawkes_ofi_div_{half_life_sec}s"] = (
            block[f"hawkes_imb_etf_a_{half_life_sec}s"] - block[f"hawkes_imb_etf_b_{half_life_sec}s"]
        )
    return block


def build_market_state_block(market_snapshot: pd.DataFrame, quotes: pd.DataFrame) -> pd.DataFrame:
    """
    Build Block 3: CDX change, VIX, and the live bid-ask spread of both ETFs.

    :param market_snapshot: Output of ``snapshot_market_state``.
    :param quotes: Output of ``snapshot_etf_quotes``.
    :return: Block 3 columns.
    """
    block = market_snapshot[["cdx_chg_bps", "vix"]].copy()
    for suffix in TICKER_SUFFIX.values():
        quoted_spread = quotes[f"ask_{suffix}"] - quotes[f"bid_{suffix}"]
        block[f"spread_{suffix}_bps"] = quoted_spread / quotes[f"mid_price_{suffix}"] * BPS_PER_UNIT
    return block


def build_dispersion_block(market_snapshot: pd.DataFrame, premium: pd.Series) -> pd.DataFrame:
    """
    Build the flow-free part of Block 4: dispersion and premium scaled by dispersion.

    :param market_snapshot: Output of ``snapshot_market_state``.
    :param premium: Relative premium in bps.
    :return: Flow-free Block 4 columns.
    """
    return pd.DataFrame(
        {
            "dispersion_bps": market_snapshot["dispersion_bps"],
            "rel_prem_over_dispersion": premium / market_snapshot["dispersion_bps"],
        }
    )


def build_interaction_block(premium: pd.Series, flow_block: pd.DataFrame, prefixes: tuple[str, ...]) -> pd.DataFrame:
    """
    Build the Block 4 flow interactions Delta P_AB x flow imbalance.

    The target is aligned with the sign of Delta P_AB, so a flow imbalance only
    predicts it jointly with that sign. Greedy tree splits cannot discover a
    pure sign-by-sign interaction, hence the explicit products.

    :param premium: Relative premium in bps.
    :param flow_block: Flow imbalance columns.
    :param prefixes: Name prefixes of the flow columns to interact.
    :return: One interaction column per selected flow column.
    """
    block = pd.DataFrame(index=flow_block.index)
    for column in flow_block.columns:
        if column.startswith(prefixes):
            block[f"{INTERACTION_NAME_PREFIX}_{column}"] = premium * flow_block[column]
    return block


def windowed_signed_sum(
    event_clock_sec: np.ndarray, signed_value: np.ndarray, grid_clock_sec: np.ndarray, window_sec: float
) -> np.ndarray:
    """
    Sum signed event values over the trailing window (t - window, t] of every grid time.

    :param event_clock_sec: Event times.
    :param signed_value: Signed value of every event.
    :param grid_clock_sec: Grid times.
    :param window_sec: Window length in seconds.
    :return: Windowed sum per grid time.
    """
    order = np.argsort(event_clock_sec, kind="stable")
    sorted_clock = event_clock_sec[order]
    cumulative = np.concatenate([[0.0], np.cumsum(signed_value[order])])
    window_end = np.searchsorted(sorted_clock, grid_clock_sec, side="right")
    window_start = np.searchsorted(sorted_clock, grid_clock_sec - window_sec, side="right")
    return cumulative[window_end] - cumulative[window_start]


def build_simple_bar_block(
    etf: pd.DataFrame, trace: pd.DataFrame, grid: DecisionGrid, trace_time_column: TraceTimeColumn, config: Config
) -> pd.DataFrame:
    """
    Build the fixed-window volume imbalances used by Model 2.

    ETF imbalances are signed dollar volume, the TRACE imbalance is signed
    notional over all prints, both in millions; no mark weights, no basket
    split, and no decay, which is what separates them from the Hawkes block.

    :param etf: ``etf_events`` table.
    :param trace: ``trace_events`` table.
    :param grid: The decision grid.
    :param trace_time_column: TRACE timestamp that drives the event clock.
    :param config: Configuration dictionary.
    :return: Simple-bar columns.
    :raises AssertionError: If the TRACE clock violates the leakage guardrail.
    """
    assert_trace_clock_guardrail(trace_time_column, config)
    grid_clock_sec = grid.frame["clock_sec"].to_numpy()
    trace_clock = to_clock_seconds(trace[trace_time_column.value], grid.origin)
    trace_signed = (trace["side"] * trace["notional"]).to_numpy(dtype=np.float64) / MILLION
    block = pd.DataFrame(index=grid.frame.index)
    for window_sec in config_int_list(config, "bar_windows_sec"):
        for ticker, suffix in TICKER_SUFFIX.items():
            trades = etf.loc[etf["ticker"] == ticker]
            signed_dollars = (trades["side"] * trades["size"] * trades["mid_price"]).to_numpy(dtype=np.float64)
            block[f"bar_imb_etf_{suffix}_{window_sec}s"] = windowed_signed_sum(
                to_clock_seconds(trades["timestamp"], grid.origin), signed_dollars / MILLION, grid_clock_sec, window_sec
            )
        block[f"bar_imb_trace_{window_sec}s"] = windowed_signed_sum(
            trace_clock, trace_signed, grid_clock_sec, window_sec
        )
        block[f"bar_ofi_div_{window_sec}s"] = (
            block[f"bar_imb_etf_a_{window_sec}s"] - block[f"bar_imb_etf_b_{window_sec}s"]
        )
    return block


def build_targets(grid: DecisionGrid, quotes: pd.DataFrame, premium: pd.Series, config: Config) -> pd.DataFrame:
    """
    Build the tradable targets over the next horizon.

    y = -sign(Delta P_AB) * (r_A - beta_dur * r_B) in bps: the return of fading
    the relative premium with a duration-hedged pair. The classification label
    marks the trades that clear the round-trip cost.

    :param grid: The decision grid.
    :param quotes: Output of ``snapshot_etf_quotes``.
    :param premium: Relative premium in bps.
    :param config: Configuration dictionary.
    :return: ``target_bps`` and ``target_cls``; NaN where the horizon runs past the close.
    """
    steps = horizon_steps(config)
    returns_bps: dict[str, pd.Series] = {}
    for suffix in TICKER_SUFFIX.values():
        mid_now = quotes[f"mid_price_{suffix}"]
        mid_ahead = value_ahead_within_day(mid_now, grid, steps)
        returns_bps[suffix] = (mid_ahead / mid_now - 1.0) * BPS_PER_UNIT
    hedged_return = returns_bps["a"] - config_number(config, "beta_dur") * returns_bps["b"]
    target_bps = -np.sign(premium) * hedged_return
    clears_cost = (target_bps > config_number(config, "round_trip_cost_bps")).astype(np.float64)
    return pd.DataFrame({"target_bps": target_bps, "target_cls": clears_cost.where(target_bps.notna())})


def build_feature_set(etf: pd.DataFrame, trace: pd.DataFrame, market: pd.DataFrame, config: Config) -> FeatureSet:
    """
    Assemble every feature block and the targets on the decision grid.

    :param etf: ``etf_events`` table.
    :param trace: ``trace_events`` table.
    :param market: ``market_state`` table.
    :param config: Configuration dictionary.
    :return: The grid-level feature set.
    """
    trace_time_column = resolve_trace_time_column(config)
    grid = build_decision_grid(market, config)
    quotes = snapshot_etf_quotes(etf, grid)
    snapshot = snapshot_market_state(market, grid)
    premium = relative_premium_bps(quotes)
    hawkes_block = build_hawkes_block(compute_hawkes_states(etf, trace, grid, trace_time_column, config), config)
    bar_block = build_simple_bar_block(etf, trace, grid, trace_time_column, config)
    blocks: dict[FeatureBlock, pd.DataFrame] = {
        FeatureBlock.VALUATION: build_valuation_block(grid, premium, config),
        FeatureBlock.HAWKES: hawkes_block,
        FeatureBlock.MARKET_STATE: build_market_state_block(snapshot, quotes),
        FeatureBlock.DISPERSION: build_dispersion_block(snapshot, premium),
        FeatureBlock.HAWKES_INTERACTION: build_interaction_block(premium, hawkes_block, HAWKES_INTERACTION_PREFIXES),
        FeatureBlock.SIMPLE_BARS: bar_block,
        FeatureBlock.BAR_INTERACTION: build_interaction_block(premium, bar_block, BAR_INTERACTION_PREFIXES),
    }
    context = grid.frame.assign(regime=snapshot["regime"])
    frame = pd.concat([context, *blocks.values(), build_targets(grid, quotes, premium, config)], axis=1)
    return FeatureSet(frame=frame, columns_by_block={block: list(data.columns) for block, data in blocks.items()})


def all_feature_columns(columns_by_block: dict[FeatureBlock, list[str]]) -> list[str]:
    """
    Flatten the feature columns of every block.

    :param columns_by_block: Column names per block.
    :return: All feature column names.
    """
    return [column for columns in columns_by_block.values() for column in columns]


def select_event_samples(frame: pd.DataFrame, config: Config) -> pd.DataFrame:
    """
    Keep the grid points that qualify as trade candidates.

    A sample needs a relative premium beyond the entry threshold, warm filters,
    and a full target horizon before the close.

    :param frame: Grid-level frame from ``build_feature_set``.
    :param config: Configuration dictionary.
    :return: Event samples, keeping the grid row index.
    """
    warm_from_sec = config_number(config, "session_start_sec") + config_number(config, "feature_warmup_sec")
    is_wide = frame["rel_prem_bps"].abs() > config_number(config, "entry_threshold_bps")
    is_warm = frame["sec_of_day"] >= warm_from_sec
    has_target = frame["target_bps"].notna()
    return frame.loc[is_wide & is_warm & has_target].copy()


def truncate_inputs_at(
    etf: pd.DataFrame, trace: pd.DataFrame, market: pd.DataFrame, day: int, cutoff: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Keep only what was public on one day at or before a cutoff time.

    TRACE prints are cut on ``dissemination_time`` regardless of the configured
    event clock, so a leaky clock is exposed by this test rather than hidden.

    :param etf: ``etf_events`` table.
    :param trace: ``trace_events`` table.
    :param market: ``market_state`` table.
    :param day: Trading day of the cutoff.
    :param cutoff: Cutoff timestamp.
    :return: Truncated copies of the three tables.
    """
    etf_public = etf.loc[(etf["day"] == day) & (etf["timestamp"] <= cutoff)]
    trace_public = trace.loc[
        (trace["dissemination_time"].dt.normalize() == cutoff.normalize()) & (trace["dissemination_time"] <= cutoff)
    ]
    market_public = market.loc[(market["day"] == day) & (market["timestamp"] <= cutoff)]
    return etf_public, trace_public, market_public


def check_feature_causality(
    etf: pd.DataFrame,
    trace: pd.DataFrame,
    market: pd.DataFrame,
    samples: pd.DataFrame,
    feature_columns: list[str],
    config: Config,
) -> float:
    """
    Verify that features at time t are unchanged when everything after t is deleted.

    A handful of event samples is re-derived from inputs truncated at the
    sample's own timestamp; any use of later information changes the values.

    :param etf: ``etf_events`` table.
    :param trace: ``trace_events`` table.
    :param market: ``market_state`` table.
    :param samples: Event samples computed from the full inputs.
    :param feature_columns: Feature columns to compare.
    :param config: Configuration dictionary.
    :return: Largest absolute feature difference across the checked samples.
    :raises ValueError: If a feature is missing in one derivation but present in the other.
    """
    rng = np.random.default_rng(config_int(config, "seed"))
    n_checks = min(config_int(config, "causality_check_samples"), len(samples))
    checked_positions = np.sort(rng.choice(len(samples), size=n_checks, replace=False))
    largest_difference = 0.0
    for position in checked_positions:
        reference = samples.iloc[int(position)]
        truncated_inputs = truncate_inputs_at(etf, trace, market, reference["day"], reference["timestamp"])
        truncated_frame = build_feature_set(*truncated_inputs, config).frame
        recomputed = truncated_frame.loc[truncated_frame["timestamp"] == reference["timestamp"]].iloc[0]
        recomputed_values = recomputed[feature_columns].to_numpy(dtype=np.float64)
        reference_values = reference[feature_columns].to_numpy(dtype=np.float64)
        if not np.array_equal(np.isnan(recomputed_values), np.isnan(reference_values)):
            raise ValueError(f"missing-value pattern changed at {reference['timestamp']} when the future was deleted")
        difference = np.abs(recomputed_values - reference_values)
        largest_difference = max(largest_difference, float(np.nanmax(difference)))
    return largest_difference


def flow_signal_correlations(samples: pd.DataFrame, config: Config) -> pd.DataFrame:
    """
    Rank-correlate every Hawkes flow interaction with the regression target.

    :param samples: Event samples.
    :param config: Configuration dictionary.
    :return: Spearman correlation with one row per flow type and one column per half-life.
    """
    half_lives_sec = config_int_list(config, "half_lives_sec")
    correlations = pd.DataFrame(
        index=list(SIGNAL_HEATMAP_ROWS.values()), columns=[f"{half_life}s" for half_life in half_lives_sec], dtype=float
    )
    for prefix, row_label in SIGNAL_HEATMAP_ROWS.items():
        for half_life_sec in half_lives_sec:
            feature = samples[f"{INTERACTION_NAME_PREFIX}_{prefix}{half_life_sec}s"]
            correlations.loc[row_label, f"{half_life_sec}s"] = feature.corr(samples["target_bps"], method="spearman")
    return correlations


def plot_target_and_signal(samples: pd.DataFrame, config: Config) -> None:
    """
    Plot the target distribution by regime next to the flow-signal correlations.

    :param samples: Event samples.
    :param config: Configuration dictionary.
    :return: None.
    """
    low, high = samples["target_bps"].quantile(list(TARGET_DISPLAY_QUANTILES))
    shown = samples.loc[samples["target_bps"].between(low, high), ["target_bps", "regime"]].copy()
    shown["Regime"] = shown["regime"].map({int(Regime.RISK_ON): "Risk-On", int(Regime.RISK_OFF): "Risk-Off"})
    figure, (density_axis, heatmap_axis) = plt.subplots(1, 2, figsize=(FIGURE_SIZE[0] + 3.0, FIGURE_SIZE[1]))
    sns.kdeplot(
        data=shown, x="target_bps", hue="Regime", hue_order=["Risk-On", "Risk-Off"], common_norm=False, fill=True,
        alpha=0.35, ax=density_axis,
    )
    density_axis.axvline(config_number(config, "round_trip_cost_bps"), color="black", linestyle="--", linewidth=1.0)
    density_axis.set_xlabel("Gross return of fading the gap over the horizon (bps)")
    density_axis.set_title("Target distribution by regime (dashed line = round-trip cost)")
    sns.heatmap(
        flow_signal_correlations(samples, config), annot=True, fmt=".2f", cmap="vlag", center=0.0,
        cbar_kws={"label": "Spearman correlation with the target"}, ax=heatmap_axis,
    )
    heatmap_axis.set_xlabel("Hawkes half-life")
    heatmap_axis.set_title("Which flow footprint, at which timescale, lines up with the target")
    plt.tight_layout()
    plt.show()
