"""Functions extracted from the investigation notebook."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd

from .config import BUY_SIDE, Config, SELL_SIDE, TICKER_A, TICKER_B, TraceTimeColumn, config_int_list, config_number
from .premise_audit import DecisionGrid, assert_trace_clock_guardrail, to_clock_seconds

# Cell 5: O(1) multi-timescale Hawkes filter bank.
HAWKES_SELF_CHECK_DAYS = 1
HAWKES_SELF_CHECK_TOLERANCE = 1.0e-9


class HawkesChannel(str, Enum):
    """
    Signed event streams tracked by the filter bank.

    The specification lists four instruments (ETF A, ETF B, PCF-core TRACE,
    non-PCF peer TRACE), each split into buys and sells: eight streams.
    """

    ETF_A_BUY = "etf_a_buy"
    ETF_A_SELL = "etf_a_sell"
    ETF_B_BUY = "etf_b_buy"
    ETF_B_SELL = "etf_b_sell"
    PCF_BUY = "pcf_buy"
    PCF_SELL = "pcf_sell"
    PEER_BUY = "peer_buy"
    PEER_SELL = "peer_sell"


@dataclass(frozen=True)
class ChannelEvents:
    """Time-sorted marks of one channel."""

    clock_sec: np.ndarray
    weight: np.ndarray


ETF_CHANNELS: dict[tuple[str, int], HawkesChannel] = {
    (TICKER_A, BUY_SIDE): HawkesChannel.ETF_A_BUY,
    (TICKER_A, SELL_SIDE): HawkesChannel.ETF_A_SELL,
    (TICKER_B, BUY_SIDE): HawkesChannel.ETF_B_BUY,
    (TICKER_B, SELL_SIDE): HawkesChannel.ETF_B_SELL,
}
TRACE_CHANNELS: dict[tuple[bool, int], HawkesChannel] = {
    (True, BUY_SIDE): HawkesChannel.PCF_BUY,
    (True, SELL_SIDE): HawkesChannel.PCF_SELL,
    (False, BUY_SIDE): HawkesChannel.PEER_BUY,
    (False, SELL_SIDE): HawkesChannel.PEER_SELL,
}


def compute_trace_mark_weights(trace: pd.DataFrame, config: Config) -> np.ndarray:
    """
    Compute the custom-basket mark weight of every TRACE print.

    w = log(1 + notional * dv01 / d_0) * gamma(is_pcf, is_d2c, is_portfolio_trade),
    where gamma multiplies a base weight by one factor per raised flag.

    :param trace: ``trace_events`` table.
    :param config: Configuration dictionary.
    :return: Mark weight of every print.
    """
    dollar_dv01 = trace["notional"].to_numpy(dtype=np.float64) * trace["dv01"].to_numpy(dtype=np.float64)
    size_weight = np.log1p(dollar_dv01 / config_number(config, "d_0"))
    gamma = np.full(len(trace), config_number(config, "gamma_base"))
    gamma = gamma * np.where(trace["is_pcf"].to_numpy(dtype=bool), config_number(config, "gamma_pcf"), 1.0)
    gamma = gamma * np.where(trace["is_d2c"].to_numpy(dtype=bool), config_number(config, "gamma_d2c"), 1.0)
    gamma = gamma * np.where(
        trace["is_portfolio_trade"].to_numpy(dtype=bool), config_number(config, "gamma_portfolio_trade"), 1.0
    )
    return size_weight * gamma


def compute_etf_mark_weights(etf: pd.DataFrame, config: Config) -> np.ndarray:
    """
    Compute the mark weight of every ETF trade.

    The log keeps one very large trade from dominating a burst of smaller ones.

    :param etf: ``etf_events`` table.
    :param config: Configuration dictionary.
    :return: Mark weight of every trade.
    """
    return np.log1p(etf["size"].to_numpy(dtype=np.float64) / config_number(config, "etf_size_0"))


def select_channel_events(clock_sec: np.ndarray, weight: np.ndarray, in_channel: np.ndarray) -> ChannelEvents:
    """
    Extract and time-sort the marks of one channel.

    :param clock_sec: Event times of the whole table.
    :param weight: Mark weights of the whole table.
    :param in_channel: Boolean mask of the events that belong to the channel.
    :return: The channel's events sorted by time.
    """
    channel_clock = clock_sec[in_channel]
    order = np.argsort(channel_clock, kind="stable")
    return ChannelEvents(clock_sec=channel_clock[order], weight=weight[in_channel][order])


def build_channel_events(
    etf: pd.DataFrame,
    trace: pd.DataFrame,
    grid: DecisionGrid,
    trace_time_column: TraceTimeColumn,
    config: Config,
) -> dict[HawkesChannel, ChannelEvents]:
    """
    Split ETF trades and TRACE prints into their signed channels.

    :param etf: ``etf_events`` table.
    :param trace: ``trace_events`` table.
    :param grid: The decision grid.
    :param trace_time_column: TRACE timestamp that drives the event clock.
    :param config: Configuration dictionary.
    :return: Events per channel.
    """
    etf_clock = to_clock_seconds(etf["timestamp"], grid.origin)
    etf_weight = compute_etf_mark_weights(etf, config)
    trace_clock = to_clock_seconds(trace[trace_time_column.value], grid.origin)
    trace_weight = compute_trace_mark_weights(trace, config)
    channels: dict[HawkesChannel, ChannelEvents] = {}
    for (ticker, side), channel in ETF_CHANNELS.items():
        in_channel = ((etf["ticker"] == ticker) & (etf["side"] == side)).to_numpy()
        channels[channel] = select_channel_events(etf_clock, etf_weight, in_channel)
    for (is_pcf, side), channel in TRACE_CHANNELS.items():
        in_channel = ((trace["is_pcf"].astype(bool) == is_pcf) & (trace["side"] == side)).to_numpy()
        channels[channel] = select_channel_events(trace_clock, trace_weight, in_channel)
    return channels


def half_life_decay_rates(half_lives_sec: Sequence[float]) -> np.ndarray:
    """
    Convert half-lives into exponential decay rates beta = ln(2) / half-life.

    :param half_lives_sec: Half-lives in seconds.
    :return: Decay rates per second.
    """
    return np.log(2.0) / np.asarray(half_lives_sec, dtype=np.float64)


def initial_state_time(event_times: list[float], first_grid_time: float) -> float:
    """
    Pick the time from which the (empty) state starts decaying.

    :param event_times: Sorted event times of the channel.
    :param first_grid_time: First grid time.
    :return: The earlier of the first event and the first grid time.
    """
    if len(event_times) == 0:
        return first_grid_time
    return min(event_times[0], first_grid_time)


def decay_states_onto_grid(
    events: ChannelEvents, grid_clock_sec: np.ndarray, decay_rates: np.ndarray
) -> np.ndarray:
    """
    Run the recursive Hawkes state of one channel and sample it on the grid.

    Each event costs one O(1) update per half-life:
    R(t_n) = R(t_{n-1}) * exp(-beta * (t_n - t_{n-1})) + w_n.
    A grid point is sampled only after every event with time <= t_grid has been
    absorbed, and never sees a later event.

    :param events: Time-sorted marks of the channel.
    :param grid_clock_sec: Grid times, sorted ascending.
    :param decay_rates: Decay rate of every half-life.
    :return: Array of shape (grid points, half-lives) with the decayed states.
    """
    event_times = events.clock_sec.tolist()
    event_weights = events.weight.tolist()
    n_events = len(event_times)
    snapshots = np.zeros((grid_clock_sec.size, decay_rates.size))
    state = np.zeros(decay_rates.size)
    state_time = initial_state_time(event_times, float(grid_clock_sec[0]))
    event_position = 0
    for grid_position, grid_time in enumerate(grid_clock_sec.tolist()):
        while event_position < n_events and event_times[event_position] <= grid_time:
            event_time = event_times[event_position]
            state = state * np.exp(-decay_rates * (event_time - state_time)) + event_weights[event_position]
            state_time = event_time
            event_position += 1
        snapshots[grid_position] = state * np.exp(-decay_rates * (grid_time - state_time))
    return snapshots


def hawkes_state_column(channel: HawkesChannel, half_life_sec: int) -> str:
    """
    Name the state column of one channel and half-life.

    :param channel: Event channel.
    :param half_life_sec: Half-life in seconds.
    :return: Column name.
    """
    return f"hawkes_state_{channel.value}_{half_life_sec}s"


def compute_hawkes_states(
    etf: pd.DataFrame,
    trace: pd.DataFrame,
    grid: DecisionGrid,
    trace_time_column: TraceTimeColumn,
    config: Config,
) -> pd.DataFrame:
    """
    Compute the multi-timescale Hawkes states of all channels on the decision grid.

    :param etf: ``etf_events`` table.
    :param trace: ``trace_events`` table.
    :param grid: The decision grid.
    :param trace_time_column: TRACE timestamp that drives the event clock.
    :param config: Configuration dictionary.
    :return: One column per (channel, half-life), aligned with the grid rows.
    :raises AssertionError: If the TRACE clock violates the leakage guardrail.
    """
    assert_trace_clock_guardrail(trace_time_column, config)
    half_lives_sec = config_int_list(config, "half_lives_sec")
    decay_rates = half_life_decay_rates(half_lives_sec)
    grid_clock_sec = grid.frame["clock_sec"].to_numpy()
    channel_events = build_channel_events(etf, trace, grid, trace_time_column, config)
    columns: dict[str, np.ndarray] = {}
    for channel, events in channel_events.items():
        states = decay_states_onto_grid(events, grid_clock_sec, decay_rates)
        for position, half_life_sec in enumerate(half_lives_sec):
            columns[hawkes_state_column(channel, half_life_sec)] = states[:, position]
    return pd.DataFrame(columns, index=grid.frame.index)


def direct_sum_states(events: ChannelEvents, grid_clock_sec: np.ndarray, decay_rates: np.ndarray) -> np.ndarray:
    """
    Evaluate the Hawkes states by brute force, as a reference for the recursion.

    :param events: Time-sorted marks of the channel.
    :param grid_clock_sec: Grid times.
    :param decay_rates: Decay rate of every half-life.
    :return: Array of shape (grid points, half-lives).
    """
    elapsed = grid_clock_sec[:, None] - events.clock_sec[None, :]
    is_past = elapsed >= 0.0
    states = np.zeros((grid_clock_sec.size, decay_rates.size))
    for position, decay_rate in enumerate(decay_rates):
        kernel = np.where(is_past, np.exp(-decay_rate * np.where(is_past, elapsed, 0.0)), 0.0)
        states[:, position] = kernel @ events.weight
    return states


def check_recursion_against_direct_sum(
    etf: pd.DataFrame, trace: pd.DataFrame, grid: DecisionGrid, trace_time_column: TraceTimeColumn, config: Config
) -> float:
    """
    Compare the O(1) recursion with the brute-force sum on the first session.

    :param etf: ``etf_events`` table.
    :param trace: ``trace_events`` table.
    :param grid: The decision grid.
    :param trace_time_column: TRACE timestamp that drives the event clock.
    :param config: Configuration dictionary.
    :return: Largest absolute difference across channels, half-lives, and grid points.
    """
    decay_rates = half_life_decay_rates(config_int_list(config, "half_lives_sec"))
    first_days = np.sort(grid.frame["day"].unique())[:HAWKES_SELF_CHECK_DAYS]
    grid_clock_sec = grid.frame.loc[grid.frame["day"].isin(first_days), "clock_sec"].to_numpy()
    largest_difference = 0.0
    for events in build_channel_events(etf, trace, grid, trace_time_column, config).values():
        in_window = events.clock_sec <= grid_clock_sec[-1]
        window_events = ChannelEvents(clock_sec=events.clock_sec[in_window], weight=events.weight[in_window])
        recursive = decay_states_onto_grid(window_events, grid_clock_sec, decay_rates)
        direct = direct_sum_states(window_events, grid_clock_sec, decay_rates)
        largest_difference = max(largest_difference, float(np.abs(recursive - direct).max()))
    return largest_difference
