"""Functions extracted from the investigation notebook."""

from __future__ import annotations

import random
from enum import Enum, IntEnum

import numpy as np


# Cell 2: CONFIG (every economic and model knob), shared constants, seed locking.
ConfigValue = int | float | bool | str | list[int] | tuple[int, int] | tuple[float, float]
Config = dict[str, ConfigValue]

CONFIG: Config = {
    # ------------------------------------------------------------------
    # Keys fixed by the specification (names and values unchanged).
    # ------------------------------------------------------------------
    "seed": 42,
    "n_days": 40,                          # Trading days to simulate
    "session_start_sec": 9.75 * 3600,      # 9:45 AM ET
    "session_end_sec": 15.75 * 3600,       # 3:45 PM ET
    "grid_freq_sec": 60,                   # Decision grid (1-minute bars)
    "horizon_sec": 900,                    # Target horizon h = 15 min
    "entry_threshold_bps": 8.0,            # Min |Delta P_AB| to sample an event
    "round_trip_cost_bps": 4.0,            # Combined half-spread of ETF A + B
    "half_lives_sec": [30, 300, 1800],     # Hawkes filter bank: 30s, 5m, 30m
    "trace_lag_fast_sec": (1, 10),         # Electronic / portfolio trade lag range
    "trace_lag_slow_sec": (300, 900),      # Voice block lag range (5-15 min)
    "prob_risk_off": 0.25,                 # Fraction of days in Risk-Off regime
    "embargo_days": 1,                     # Purged walk-forward embargo
    "train_days": 20,
    "val_days": 5,
    "test_days": 5,
    "use_leaky_execution_time": False,     # Toggle True to see lookahead bias in action
    # ------------------------------------------------------------------
    # Assumptions: knobs the specification leaves undefined.
    # Feature, target, and mark-weight parameters (Cells 5-6).
    # ------------------------------------------------------------------
    "beta_dur": 1.10,                      # Duration hedge ratio of ETF A versus ETF B
    "d_0": 500.0,                          # Dollar DV01 normaliser (a 1MM, 5y print)
    "gamma_base": 1.0,                     # Mark multiplier for a plain print
    "gamma_pcf": 1.5,                      # Multiplier when the bond is in the PCF basket
    "gamma_d2c": 1.25,                     # Multiplier for dealer-to-customer prints
    "gamma_portfolio_trade": 2.0,          # Multiplier for portfolio-trade prints
    "etf_size_0": 1000.0,                  # Share normaliser for ETF trade marks
    "zscore_window_min": 60,               # Rolling z-score lookback on the grid
    "zscore_min_periods": 20,              # Minimum bars before a z-score is emitted
    "momentum_windows_sec": [300, 1800],   # 5m / 30m relative-premium momentum
    "bar_windows_sec": [300, 1800],        # 5m / 30m simple volume-imbalance bars
    "feature_warmup_sec": 1800,            # No samples until the 30m filters are warm
    # ------------------------------------------------------------------
    # Assumptions: model and evaluation parameters (Cells 8-9).
    # ------------------------------------------------------------------
    "lgbm_n_estimators": 400,
    "lgbm_learning_rate": 0.05,
    "lgbm_num_leaves": 15,
    "lgbm_min_child_samples": 40,
    "lgbm_subsample": 0.8,
    "lgbm_subsample_freq": 1,
    "lgbm_colsample_bytree": 0.8,
    "lgbm_reg_lambda": 1.0,
    "lgbm_early_stopping_rounds": 40,
    "lgbm_num_threads": 1,                 # Single thread keeps tree building deterministic
    "annualization_days": 252,             # Trading days used to annualise daily Sharpe
    "dispersion_split_quantile": 0.5,      # High / Low dispersion split for slicing
    "causality_check_samples": 6,          # Grid points re-derived from truncated data
    # ------------------------------------------------------------------
    # Assumptions: synthetic DGP (Cell 3 only). "_by_regime" pairs are
    # (Risk-On value, Risk-Off value).
    # ------------------------------------------------------------------
    "sim_start_date": "2026-01-05",        # First synthetic trading day (a Monday)
    "sim_nav_start_a": 100.0,
    "sim_nav_start_b": 50.0,
    "sim_vix_level_by_regime": (15.0, 28.0),
    "sim_vix_day_sigma": 0.08,
    "sim_vix_intraday_sigma": 0.03,
    "sim_dispersion_level_by_regime": (22.0, 55.0),
    "sim_dispersion_day_sigma": 0.20,
    "sim_dispersion_intraday_sigma": 0.06,
    "sim_state_half_life_sec": 3600,
    "sim_factor_sigma_bps_by_regime": (0.20, 0.50),   # Common NAV factor, bps per sqrt(sec)
    "sim_factor_vol_of_vol": 0.4,          # Std of log volatility: fat tails and volatility clustering
    "sim_factor_vol_half_life_sec": 1800,  # Persistence of a volatility burst
    "sim_cdx_price_beta": 4.5,             # bps of NAV return per bp of CDX change
    "sim_cdx_noise_bps": 0.05,
    "sim_idio_nav_sigma_bps": 0.05,        # Basket-specific NAV noise, bps per sqrt(sec)
    "sim_common_premium_sigma_bps_by_regime": (2.0, 6.0),
    "sim_common_premium_half_life_sec": 1800,
    "sim_micro_noise_sigma_bps_by_regime": (0.8, 1.5),
    "sim_micro_noise_half_life_sec": 120,
    "sim_half_spread_bps_by_regime": (1.0, 1.6),
    "sim_half_spread_sigma": 0.10,
    "sim_stale_nav_half_life_sec": 600,    # Speed at which stale_nav catches live_nav
    "sim_episode_gap_mean_sec": 300,       # Mean quiet time between dislocations
    "sim_session_end_margin_sec": 60,
    "sim_stale_trap_fraction": 0.25,       # Share of dislocations that are stale-NAV traps
    "sim_leg_a_prob": 0.65,                # Share of dislocations that originate in ETF A
    "sim_open_peak_floor_bps": 9.0,
    "sim_open_peak_excess_mean_bps_by_regime": (6.0, 8.0),
    "sim_open_duration_sec": (120, 360),
    "sim_band_dispersion_mult": 0.35,      # Arbitrage band = mult x dispersion
    "sim_band_noise_sigma": 0.30,
    "sim_band_overshoot": (1.0, 1.15),
    "sim_widen_rate_bps_per_min": (0.6, 1.4),
    "sim_widen_max_sec": 2400,
    "sim_ap_wait_mean_sec_by_regime": (1200.0, 2400.0),  # Mean wait before APs start working
    "sim_wait_creep_bps_per_min": 0.25,    # Slow widening while no AP has stepped in
    "sim_ap_voice_fraction": 0.50,         # Share of collapses sourced via voice blocks
    "sim_ap_lead_sec_electronic": (300, 720),
    "sim_ap_lead_sec_voice": (300, 720),
    "sim_collapse_half_life_sec": (90, 240),
    "sim_collapse_duration_half_lives": 6.0,
    "sim_trap_jump_floor_bps": 12.0,
    "sim_trap_jump_excess_mean_bps": 8.0,
    "sim_trap_ramp_sec": (60, 120),
    "sim_trap_exit_gap_bps": 3.0,
    "sim_etf_background_rate_per_sec": 0.08,   # Session-average background rate
    "sim_etf_intraday_u_amplitude": 1.5,   # Open / close rate is (1 + amplitude) x the midday rate
    "sim_etf_pressure_rate_per_sec": 0.15,
    "sim_etf_widen_rate_per_sec": 0.08,
    "sim_etf_creep_rate_per_sec": 0.03,
    "sim_etf_ap_rate_per_sec": 0.12,       # Immigrant rate; offspring roughly double it
    "sim_etf_hedge_rate_per_sec": 0.06,
    "sim_ap_branching_ratio": 0.5,         # Self-excitation: children per AP trade
    "sim_ap_offspring_decay_sec": 10.0,
    "sim_ap_tail_half_lives": 2.0,         # AP flow persists this long into the collapse
    "sim_flow_side_purity": 0.90,          # Share of directional trades on the driven side
    "sim_etf_size_median_shares": 1500.0,
    "sim_etf_ap_size_median_shares": 800.0,
    "sim_etf_size_sigma": 1.0,             # Lognormal body of the trade-size distribution
    "sim_etf_round_lot_prob": 0.70,        # Share of trades in multiples of 100 shares; the rest are odd lots
    "sim_etf_block_prob": 0.02,            # Share of background ETF trades that are blocks
    "sim_etf_block_min_shares": 20000.0,   # Smallest block; start of the power-law tail
    "sim_etf_block_tail_exponent": 1.5,    # Pareto tail exponent of block sizes
    "sim_etf_block_max_shares": 1.0e6,     # Largest block (truncates the tail)
    "sim_n_pcf_cusips": 60,
    "sim_n_peer_cusips": 140,
    "sim_cusip_duration_years": (3.0, 12.0),
    "sim_trace_background_rate_per_sec": 0.04,
    "sim_trace_background_voice_prob": 0.20,
    "sim_trace_background_d2c_prob": 0.60,
    "sim_trace_background_pt_prob": 0.05,
    "sim_trace_electronic_notional_median": 3.0e5,
    "sim_trace_electronic_notional_sigma": 1.0,
    "sim_trace_voice_notional_median": 3.0e6,
    "sim_trace_voice_notional_sigma": 0.8,
    "sim_trace_round_size_prob": 0.60,     # Share of non-portfolio prints at round sizes (100k, 250k, 1MM, ...)
    "sim_trace_cap_notional": 5.0e6,       # TRACE investment-grade dissemination cap
    "sim_trace_lag_fast_median_sec": 3.0,  # Lognormal reporting lag, truncated to trace_lag_fast_sec
    "sim_trace_lag_fast_sigma": 0.8,
    "sim_trace_lag_slow_median_sec": 600.0,  # Lognormal reporting lag, truncated to trace_lag_slow_sec
    "sim_trace_lag_slow_sigma": 0.30,
    "sim_ap_pt_prints_per_etf_trade": 0.5, # Cross-excitation: TRACE prints per AP ETF trade
    "sim_ap_pt_delay_mean_sec": 15.0,
    "sim_ap_pt_notional_median": 4.0e5,
    "sim_ap_pt_notional_sigma": 0.6,
    "sim_ap_voice_block_count_base": 8,    # Minimum voice blocks per voice-sourced arbitrage
    "sim_ap_voice_block_count_extra_mean": 6.0,  # Mean number of additional blocks (Poisson)
    "sim_ap_voice_block_window_sec": 120,
}

ETF_EVENT_COLUMNS: tuple[str, ...] = (
    "timestamp", "day", "ticker", "side", "size",
    "mid_price", "bid", "ask", "live_nav", "stale_nav",
)
TRACE_EVENT_COLUMNS: tuple[str, ...] = (
    "execution_time", "dissemination_time", "day", "cusip", "side", "notional",
    "dv01", "is_pcf", "is_d2c", "is_portfolio_trade", "is_capped",
)
MARKET_STATE_COLUMNS: tuple[str, ...] = (
    "timestamp", "day", "cdx_chg_bps", "vix", "dispersion_bps", "regime",
)

TICKER_A = "A"
TICKER_B = "B"
BUY_SIDE = 1
SELL_SIDE = -1
BPS_PER_UNIT = 1.0e4
SECONDS_PER_MINUTE = 60.0
SECONDS_PER_HOUR = 3600.0


class Regime(IntEnum):
    """Market regime codes used in ``market_state['regime']``."""

    RISK_ON = 0
    RISK_OFF = 1


class TraceTimeColumn(str, Enum):
    """TRACE timestamp columns that can drive the event clock."""

    DISSEMINATION = "dissemination_time"
    EXECUTION = "execution_time"


def config_number(config: Config, key: str) -> float:
    """
    Read a numeric knob.

    :param config: Configuration dictionary.
    :param key: Name of the knob.
    :return: The value as a float.
    :raises KeyError: If the knob is missing.
    :raises TypeError: If the knob is not an int or float.
    """
    value = config[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"CONFIG['{key}'] must be a number, got {type(value).__name__}")
    return float(value)


def config_int(config: Config, key: str) -> int:
    """
    Read an integer knob.

    :param config: Configuration dictionary.
    :param key: Name of the knob.
    :return: The value as an int.
    :raises KeyError: If the knob is missing.
    :raises TypeError: If the knob is not an int.
    """
    value = config[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"CONFIG['{key}'] must be an int, got {type(value).__name__}")
    return value


def config_flag(config: Config, key: str) -> bool:
    """
    Read a boolean knob.

    :param config: Configuration dictionary.
    :param key: Name of the knob.
    :return: The value as a bool.
    :raises KeyError: If the knob is missing.
    :raises TypeError: If the knob is not a bool.
    """
    value = config[key]
    if not isinstance(value, bool):
        raise TypeError(f"CONFIG['{key}'] must be a bool, got {type(value).__name__}")
    return value


def config_text(config: Config, key: str) -> str:
    """
    Read a string knob.

    :param config: Configuration dictionary.
    :param key: Name of the knob.
    :return: The value as a str.
    :raises KeyError: If the knob is missing.
    :raises TypeError: If the knob is not a str.
    """
    value = config[key]
    if not isinstance(value, str):
        raise TypeError(f"CONFIG['{key}'] must be a str, got {type(value).__name__}")
    return value


def config_pair(config: Config, key: str) -> tuple[float, float]:
    """
    Read a two-element knob such as a (low, high) range or a per-regime pair.

    :param config: Configuration dictionary.
    :param key: Name of the knob.
    :return: The two values as floats.
    :raises KeyError: If the knob is missing.
    :raises TypeError: If the knob is not a two-element tuple.
    """
    value = config[key]
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError(f"CONFIG['{key}'] must be a 2-tuple, got {value!r}")
    return float(value[0]), float(value[1])


def config_int_list(config: Config, key: str) -> list[int]:
    """
    Read a list-of-integers knob.

    :param config: Configuration dictionary.
    :param key: Name of the knob.
    :return: A copy of the list.
    :raises KeyError: If the knob is missing.
    :raises TypeError: If the knob is not a non-empty list.
    """
    value = config[key]
    if not isinstance(value, list) or len(value) == 0:
        raise TypeError(f"CONFIG['{key}'] must be a non-empty list, got {value!r}")
    return [int(item) for item in value]


def lock_random_seeds(seed: int) -> None:
    """
    Seed the global generators used by third-party libraries.

    The simulator and the models take explicit seeds as well; the global lock
    only guards against any library that falls back to global state.

    :param seed: Seed value.
    :return: None.
    """
    random.seed(seed)
    np.random.seed(seed)
