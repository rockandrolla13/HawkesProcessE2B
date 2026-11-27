"""Functions extracted from the investigation notebook."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.special import ndtr, ndtri

from .config import BPS_PER_UNIT, BUY_SIDE, Config, ETF_EVENT_COLUMNS, MARKET_STATE_COLUMNS, Regime, SECONDS_PER_MINUTE, SELL_SIDE, TICKER_A, TICKER_B, TRACE_EVENT_COLUMNS, config_int, config_number, config_pair, config_text
from .presentation import logger

# Cell 3: synthetic market and event-stream generator.
# Everything defined here is private to the simulator. Cells 4-9 consume only
# the three returned DataFrames plus CONFIG, so this cell can be replaced by a
# real TAQ / TRACE / PCF loader that returns the same three schemas.
SIM_STEP_SEC = 1.0
SHARE_LOT_SIZE = 100.0
BOND_PAR_INCREMENT = 1000.0
ROUND_SIZE_MANTISSAS = np.array([1.0, 2.0, 2.5, 5.0, 10.0])
EVEN_ODDS = 0.5
RANDOM_SIDE = 0
MILLISECONDS_PER_SECOND = 1000.0
SYNTHETIC_CUSIP_TEMPLATE = "SYN{index:06d}"
OTHER_TICKER: dict[str, str] = {TICKER_A: TICKER_B, TICKER_B: TICKER_A}
NAV_START_KEY: dict[str, str] = {TICKER_A: "sim_nav_start_a", TICKER_B: "sim_nav_start_b"}


class ApStyle(Enum):
    """How the authorised participant sources bonds for an arbitrage."""

    ELECTRONIC = "electronic"
    VOICE = "voice"


@dataclass(frozen=True)
class SessionClock:
    """Time axes of one trading session, in seconds since midnight."""

    start_sec: float
    end_sec: float
    second_axis: np.ndarray
    minute_axis: np.ndarray


@dataclass(frozen=True)
class DislocationEpisode:
    """
    A genuine ETF price dislocation that ends in an AP arbitrage collapse.

    Phases: opening ramp, fast widening while inside the arbitrage band, slow
    creep while APs have not stepped in, flat AP lead window, collapse.
    """

    leg: str
    direction: int
    style: ApStyle
    start_sec: float
    open_end_sec: float
    widen_end_sec: float
    ap_start_sec: float
    collapse_start_sec: float
    end_sec: float
    open_peak_bps: float
    widen_peak_bps: float
    collapse_peak_bps: float
    collapse_half_life_sec: float


@dataclass(frozen=True)
class StaleNavTrap:
    """A live-NAV jump that the stale NAV only catches up with slowly."""

    leg: str
    direction: int
    start_sec: float
    ramp_end_sec: float
    end_sec: float
    jump_bps: float


@dataclass(frozen=True)
class DaySchedule:
    """All episodes scheduled within one session."""

    dislocations: list[DislocationEpisode]
    traps: list[StaleNavTrap]


@dataclass(frozen=True)
class DayMarketState:
    """Macro paths of one session (minute grid) plus the common NAV factor (second grid)."""

    vix: np.ndarray
    dispersion_bps: np.ndarray
    cdx_chg_bps: np.ndarray
    factor_bps: np.ndarray


@dataclass(frozen=True)
class TickerPath:
    """Per-second latent price paths of one ETF."""

    log_mid: np.ndarray
    log_live_nav: np.ndarray
    log_stale_nav: np.ndarray
    half_spread_bps: np.ndarray


@dataclass(frozen=True)
class EtfFlow:
    """A batch of ETF trades for one ticker."""

    ticker: str
    time_sec: np.ndarray
    side: np.ndarray
    size: np.ndarray


@dataclass(frozen=True)
class TracePrints:
    """A batch of TRACE prints. ``is_voice`` only selects the reporting lag and is never emitted."""

    execution_sec: np.ndarray
    is_pcf: np.ndarray
    side: np.ndarray
    notional: np.ndarray
    is_portfolio_trade: np.ndarray
    is_d2c: np.ndarray
    is_voice: np.ndarray


@dataclass(frozen=True)
class CusipUniverse:
    """Synthetic bond universe; the first ``n_pcf`` bonds form the PCF-core basket of ETF A."""

    cusips: np.ndarray
    dv01: np.ndarray
    n_pcf: int


@dataclass(frozen=True)
class DaySimulation:
    """Output of one simulated session."""

    etf_events: pd.DataFrame
    trace_events: pd.DataFrame
    market_state: pd.DataFrame
    closing_log_nav: dict[str, float]
    n_dislocations: int
    n_traps: int


def regime_value(config: Config, key: str, regime: Regime) -> float:
    """
    Pick the regime-specific value from a (Risk-On, Risk-Off) knob.

    :param config: Configuration dictionary.
    :param key: Name of a ``_by_regime`` knob.
    :param regime: Regime of the day.
    :return: Value that applies in that regime.
    """
    risk_on_value, risk_off_value = config_pair(config, key)
    if regime == Regime.RISK_OFF:
        return risk_off_value
    return risk_on_value


def build_session_clock(config: Config) -> SessionClock:
    """
    Build the per-second and per-grid-step time axes of a session.

    :param config: Configuration dictionary.
    :return: Session clock.
    """
    start_sec = config_number(config, "session_start_sec")
    end_sec = config_number(config, "session_end_sec")
    grid_freq_sec = config_number(config, "grid_freq_sec")
    return SessionClock(
        start_sec=start_sec,
        end_sec=end_sec,
        second_axis=np.arange(start_sec, end_sec + SIM_STEP_SEC, SIM_STEP_SEC),
        minute_axis=np.arange(start_sec, end_sec + grid_freq_sec, grid_freq_sec),
    )


def draw_day_regimes(rng: np.random.Generator, n_days: int, prob_risk_off: float) -> np.ndarray:
    """
    Assign a regime to every day with stratified sampling.

    One Risk-Off day is drawn inside each equal-width block of days so that
    every walk-forward window contains both regimes; independent coin flips
    would leave some test windows without a single Risk-Off day.

    :param rng: Random generator.
    :param n_days: Number of trading days.
    :param prob_risk_off: Target fraction of Risk-Off days.
    :return: Integer array of ``Regime`` codes, one per day.
    """
    regimes = np.full(n_days, int(Regime.RISK_ON), dtype=np.int64)
    n_risk_off = int(round(prob_risk_off * n_days))
    block_edges = np.floor(np.linspace(0, n_days, n_risk_off + 1)).astype(np.int64)
    for block in range(n_risk_off):
        risk_off_day = rng.integers(block_edges[block], block_edges[block + 1])
        regimes[risk_off_day] = int(Regime.RISK_OFF)
    return regimes


def simulate_ou_noise(
    rng: np.random.Generator, n_points: int, stationary_std: float, half_life_steps: float
) -> np.ndarray:
    """
    Simulate a zero-mean stationary Ornstein-Uhlenbeck path as an AR(1) filter.

    :param rng: Random generator.
    :param n_points: Number of steps.
    :param stationary_std: Stationary standard deviation.
    :param half_life_steps: Half-life of a shock, in steps.
    :return: Simulated path.
    """
    persistence = 0.5 ** (1.0 / half_life_steps)
    innovations = rng.normal(0.0, stationary_std * np.sqrt(1.0 - persistence**2), n_points)
    innovations[0] = rng.normal(0.0, stationary_std)
    return lfilter([1.0], [1.0, -persistence], innovations)


def simulate_volatility_multiplier(
    rng: np.random.Generator, n_minutes: int, steps_per_minute: int, config: Config
) -> np.ndarray:
    """
    Simulate a lognormal stochastic-volatility multiplier for the NAV factor.

    Constant-volatility Gaussian returns have no fat tails and no volatility
    clustering, both of which real intraday returns show. A persistent
    lognormal multiplier produces both; it is scaled so that the average
    variance, and with it the regime's volatility level, is unchanged.

    :param rng: Random generator.
    :param n_minutes: Number of grid steps in the session.
    :param steps_per_minute: Simulation steps per grid step.
    :param config: Configuration dictionary.
    :return: Volatility multiplier per simulation step, with mean square one.
    """
    vol_of_vol = config_number(config, "sim_factor_vol_of_vol")
    half_life_steps = config_number(config, "sim_factor_vol_half_life_sec") / config_number(config, "grid_freq_sec")
    log_volatility = simulate_ou_noise(rng, n_minutes, vol_of_vol, half_life_steps)
    # E[exp(2 x)] = exp(2 s^2) for x ~ N(0, s^2), so subtracting s^2 keeps the mean variance at one.
    multiplier = np.exp(log_volatility - vol_of_vol**2)
    return np.repeat(multiplier, steps_per_minute)


def simulate_day_market_state(
    rng: np.random.Generator, regime: Regime, clock: SessionClock, config: Config
) -> DayMarketState:
    """
    Simulate VIX, credit dispersion, CDX changes, and the common NAV factor.

    :param rng: Random generator.
    :param regime: Regime of the day.
    :param clock: Session clock.
    :param config: Configuration dictionary.
    :return: Market state paths of the day.
    """
    n_minutes = clock.minute_axis.size
    half_life_steps = config_number(config, "sim_state_half_life_sec") / config_number(config, "grid_freq_sec")
    vix_day_shock = rng.normal(0.0, config_number(config, "sim_vix_day_sigma"))
    vix_noise = simulate_ou_noise(rng, n_minutes, config_number(config, "sim_vix_intraday_sigma"), half_life_steps)
    dispersion_day_shock = rng.normal(0.0, config_number(config, "sim_dispersion_day_sigma"))
    dispersion_noise = simulate_ou_noise(
        rng, n_minutes, config_number(config, "sim_dispersion_intraday_sigma"), half_life_steps
    )
    steps_per_minute = int(round(config_number(config, "grid_freq_sec") / SIM_STEP_SEC))
    factor_sigma = regime_value(config, "sim_factor_sigma_bps_by_regime", regime) * simulate_volatility_multiplier(
        rng, n_minutes, steps_per_minute, config
    )[:clock.second_axis.size]
    factor_bps = np.cumsum(rng.normal(0.0, 1.0, clock.second_axis.size) * factor_sigma)
    factor_change = np.diff(factor_bps[::steps_per_minute], prepend=factor_bps[0])
    cdx_noise = rng.normal(0.0, config_number(config, "sim_cdx_noise_bps"), n_minutes)
    return DayMarketState(
        vix=regime_value(config, "sim_vix_level_by_regime", regime) * np.exp(vix_day_shock + vix_noise),
        dispersion_bps=regime_value(config, "sim_dispersion_level_by_regime", regime)
        * np.exp(dispersion_day_shock + dispersion_noise),
        cdx_chg_bps=-factor_change / config_number(config, "sim_cdx_price_beta") + cdx_noise,
        factor_bps=factor_bps,
    )


def draw_widening(
    rng: np.random.Generator, open_peak_bps: float, band_bps: float, config: Config
) -> tuple[float, float]:
    """
    Decide how far a dislocation widens before arbitrage becomes worthwhile.

    A dislocation that already sits outside the arbitrage band does not widen;
    one inside the band keeps drifting until it reaches the band.

    :param rng: Random generator.
    :param open_peak_bps: Size of the dislocation after the opening ramp.
    :param band_bps: Arbitrage band implied by the current dispersion.
    :param config: Configuration dictionary.
    :return: Tuple of (final peak in bps, widening duration in seconds).
    """
    if open_peak_bps >= band_bps:
        return open_peak_bps, 0.0
    rate_low, rate_high = config_pair(config, "sim_widen_rate_bps_per_min")
    overshoot_low, overshoot_high = config_pair(config, "sim_band_overshoot")
    rate_bps_per_sec = rng.uniform(rate_low, rate_high) / SECONDS_PER_MINUTE
    target_bps = band_bps * rng.uniform(overshoot_low, overshoot_high)
    widen_sec = min((target_bps - open_peak_bps) / rate_bps_per_sec, config_number(config, "sim_widen_max_sec"))
    return open_peak_bps + rate_bps_per_sec * widen_sec, widen_sec


def draw_ap_style(rng: np.random.Generator, config: Config) -> tuple[ApStyle, float]:
    """
    Draw how the AP sources bonds and how long it works before prices collapse.

    :param rng: Random generator.
    :param config: Configuration dictionary.
    :return: Tuple of (AP style, lead time in seconds).
    """
    if rng.uniform() < config_number(config, "sim_ap_voice_fraction"):
        lead_low, lead_high = config_pair(config, "sim_ap_lead_sec_voice")
        return ApStyle.VOICE, rng.uniform(lead_low, lead_high)
    lead_low, lead_high = config_pair(config, "sim_ap_lead_sec_electronic")
    return ApStyle.ELECTRONIC, rng.uniform(lead_low, lead_high)


def draw_leg_and_direction(rng: np.random.Generator, config: Config) -> tuple[str, int]:
    """
    Draw which ETF dislocates and in which direction its premium moves.

    :param rng: Random generator.
    :param config: Configuration dictionary.
    :return: Tuple of (ticker, +1 for rich or -1 for cheap).
    """
    if rng.uniform() < config_number(config, "sim_leg_a_prob"):
        leg = TICKER_A
    else:
        leg = TICKER_B
    if rng.uniform() < EVEN_ODDS:
        direction = BUY_SIDE
    else:
        direction = SELL_SIDE
    return leg, direction


def draw_dislocation(
    rng: np.random.Generator, regime: Regime, start_sec: float, dispersion_bps: float, config: Config
) -> DislocationEpisode:
    """
    Draw one genuine dislocation: open, optionally widen, plateau, AP lead, collapse.

    :param rng: Random generator.
    :param regime: Regime of the day.
    :param start_sec: Episode start, seconds since midnight.
    :param dispersion_bps: Credit dispersion when the episode starts.
    :param config: Configuration dictionary.
    :return: The episode.
    """
    leg, direction = draw_leg_and_direction(rng, config)
    open_peak_bps = config_number(config, "sim_open_peak_floor_bps") + rng.exponential(
        regime_value(config, "sim_open_peak_excess_mean_bps_by_regime", regime)
    )
    band_noise = np.exp(rng.normal(0.0, config_number(config, "sim_band_noise_sigma")))
    band_bps = config_number(config, "sim_band_dispersion_mult") * dispersion_bps * band_noise
    widen_peak_bps, widen_sec = draw_widening(rng, open_peak_bps, band_bps, config)
    style, lead_sec = draw_ap_style(rng, config)
    open_end_sec = start_sec + rng.uniform(*config_pair(config, "sim_open_duration_sec"))
    wait_sec = rng.exponential(regime_value(config, "sim_ap_wait_mean_sec_by_regime", regime))
    creep_bps = config_number(config, "sim_wait_creep_bps_per_min") * wait_sec / SECONDS_PER_MINUTE
    ap_start_sec = open_end_sec + widen_sec + wait_sec
    half_life_sec = rng.uniform(*config_pair(config, "sim_collapse_half_life_sec"))
    collapse_start_sec = ap_start_sec + lead_sec
    return DislocationEpisode(
        leg=leg,
        direction=direction,
        style=style,
        start_sec=start_sec,
        open_end_sec=open_end_sec,
        widen_end_sec=open_end_sec + widen_sec,
        ap_start_sec=ap_start_sec,
        collapse_start_sec=collapse_start_sec,
        end_sec=collapse_start_sec + config_number(config, "sim_collapse_duration_half_lives") * half_life_sec,
        open_peak_bps=open_peak_bps,
        widen_peak_bps=widen_peak_bps,
        collapse_peak_bps=widen_peak_bps + creep_bps,
        collapse_half_life_sec=half_life_sec,
    )


def draw_stale_nav_trap(rng: np.random.Generator, start_sec: float, config: Config) -> StaleNavTrap:
    """
    Draw one stale-NAV trap: the live NAV jumps and the ETF price follows at once.

    The trap lasts until the stale NAV has closed the gap to a negligible size.

    :param rng: Random generator.
    :param start_sec: Episode start, seconds since midnight.
    :param config: Configuration dictionary.
    :return: The trap.
    """
    leg, direction = draw_leg_and_direction(rng, config)
    jump_bps = config_number(config, "sim_trap_jump_floor_bps") + rng.exponential(
        config_number(config, "sim_trap_jump_excess_mean_bps")
    )
    ramp_sec = rng.uniform(*config_pair(config, "sim_trap_ramp_sec"))
    catch_up_half_lives = np.log2(jump_bps / config_number(config, "sim_trap_exit_gap_bps"))
    catch_up_sec = catch_up_half_lives * config_number(config, "sim_stale_nav_half_life_sec")
    return StaleNavTrap(
        leg=leg,
        direction=direction,
        start_sec=start_sec,
        ramp_end_sec=start_sec + ramp_sec,
        end_sec=start_sec + ramp_sec + catch_up_sec,
        jump_bps=jump_bps,
    )


def schedule_day_episodes(
    rng: np.random.Generator, regime: Regime, clock: SessionClock, dispersion_bps: np.ndarray, config: Config
) -> DaySchedule:
    """
    Lay out non-overlapping episodes across the session.

    :param rng: Random generator.
    :param regime: Regime of the day.
    :param clock: Session clock.
    :param dispersion_bps: Minute path of credit dispersion.
    :param config: Configuration dictionary.
    :return: The schedule of the day.
    """
    gap_mean_sec = config_number(config, "sim_episode_gap_mean_sec")
    last_end_sec = clock.end_sec - config_number(config, "sim_session_end_margin_sec")
    dislocations: list[DislocationEpisode] = []
    traps: list[StaleNavTrap] = []
    cursor_sec = clock.start_sec + rng.exponential(gap_mean_sec)
    while cursor_sec < last_end_sec:
        is_trap = rng.uniform() < config_number(config, "sim_stale_trap_fraction")
        if is_trap:
            trap = draw_stale_nav_trap(rng, cursor_sec, config)
            episode_end_sec = trap.end_sec
            if episode_end_sec <= last_end_sec:
                traps.append(trap)
        else:
            minute_index = int((cursor_sec - clock.start_sec) // config_number(config, "grid_freq_sec"))
            dislocation = draw_dislocation(rng, regime, cursor_sec, float(dispersion_bps[minute_index]), config)
            episode_end_sec = dislocation.end_sec
            if episode_end_sec <= last_end_sec:
                dislocations.append(dislocation)
        cursor_sec = episode_end_sec + rng.exponential(gap_mean_sec)
    return DaySchedule(dislocations=dislocations, traps=traps)


def ramp_between(
    times_sec: np.ndarray, start_sec: float, end_sec: float, start_bps: float, end_bps: float
) -> np.ndarray:
    """
    Interpolate linearly between two levels over a time span.

    :param times_sec: Evaluation times.
    :param start_sec: Start of the span.
    :param end_sec: End of the span.
    :param start_bps: Level at the start.
    :param end_bps: Level at the end.
    :return: Interpolated level; meaningful only for times inside the span.
    """
    span_sec = max(end_sec - start_sec, SIM_STEP_SEC)
    return start_bps + (end_bps - start_bps) * (times_sec - start_sec) / span_sec


def dislocation_profile_bps(times_sec: np.ndarray, episode: DislocationEpisode) -> np.ndarray:
    """
    Evaluate the unsigned size of a dislocation over time.

    :param times_sec: Times inside the episode, seconds since midnight.
    :param episode: The dislocation.
    :return: Dislocation size in bps at each time.
    """
    collapse_half_lives = (times_sec - episode.collapse_start_sec) / episode.collapse_half_life_sec
    return np.select(
        [
            times_sec < episode.open_end_sec,
            times_sec < episode.widen_end_sec,
            times_sec < episode.ap_start_sec,
            times_sec < episode.collapse_start_sec,
        ],
        [
            ramp_between(times_sec, episode.start_sec, episode.open_end_sec, 0.0, episode.open_peak_bps),
            ramp_between(
                times_sec, episode.open_end_sec, episode.widen_end_sec, episode.open_peak_bps, episode.widen_peak_bps
            ),
            ramp_between(
                times_sec,
                episode.widen_end_sec,
                episode.ap_start_sec,
                episode.widen_peak_bps,
                episode.collapse_peak_bps,
            ),
            np.full(times_sec.shape, episode.collapse_peak_bps),
        ],
        default=episode.collapse_peak_bps * 0.5**collapse_half_lives,
    )


def build_premium_shift_bps(clock: SessionClock, schedule: DaySchedule, ticker: str) -> np.ndarray:
    """
    Sum the signed premium shifts that genuine dislocations add to one ETF.

    :param clock: Session clock.
    :param schedule: Schedule of the day.
    :param ticker: ETF ticker.
    :return: Per-second premium shift in bps.
    """
    shift_bps = np.zeros(clock.second_axis.size)
    for episode in schedule.dislocations:
        if episode.leg != ticker:
            continue
        in_episode = (clock.second_axis >= episode.start_sec) & (clock.second_axis <= episode.end_sec)
        shift_bps[in_episode] += episode.direction * dislocation_profile_bps(clock.second_axis[in_episode], episode)
    return shift_bps


def build_nav_jump_bps(clock: SessionClock, schedule: DaySchedule, ticker: str) -> np.ndarray:
    """
    Sum the permanent live-NAV jumps that stale-NAV traps add to one ETF.

    :param clock: Session clock.
    :param schedule: Schedule of the day.
    :param ticker: ETF ticker.
    :return: Per-second cumulative NAV jump in bps.
    """
    jump_bps = np.zeros(clock.second_axis.size)
    for trap in schedule.traps:
        if trap.leg != ticker:
            continue
        ramp_progress = (clock.second_axis - trap.start_sec) / (trap.ramp_end_sec - trap.start_sec)
        jump_bps += trap.direction * trap.jump_bps * np.clip(ramp_progress, 0.0, 1.0)
    return jump_bps


def smooth_stale_nav(log_live_nav: np.ndarray, half_life_sec: float) -> np.ndarray:
    """
    Derive the stale NAV as an exponential moving average of the live NAV.

    :param log_live_nav: Per-second log live NAV.
    :param half_life_sec: Half-life with which the stale NAV catches up.
    :return: Per-second log stale NAV, equal to the live NAV at the open.
    """
    retention = 0.5 ** (SIM_STEP_SEC / half_life_sec)
    initial_state = [retention * log_live_nav[0]]
    stale, _ = lfilter([1.0 - retention], [1.0, -retention], log_live_nav, zi=initial_state)
    return stale


def simulate_ticker_path(
    rng: np.random.Generator,
    regime: Regime,
    clock: SessionClock,
    ticker: str,
    opening_log_nav: float,
    market: DayMarketState,
    schedule: DaySchedule,
    common_premium_bps: np.ndarray,
    config: Config,
) -> TickerPath:
    """
    Simulate the per-second NAV, stale NAV, mid price, and half-spread of one ETF.

    :param rng: Random generator.
    :param regime: Regime of the day.
    :param clock: Session clock.
    :param ticker: ETF ticker.
    :param opening_log_nav: Log live NAV at the open.
    :param market: Market state of the day.
    :param schedule: Schedule of the day.
    :param common_premium_bps: Premium component shared by both ETFs.
    :param config: Configuration dictionary.
    :return: Latent paths of the ETF.
    """
    n_seconds = clock.second_axis.size
    if ticker == TICKER_A:
        factor_loading = config_number(config, "beta_dur")
    else:
        factor_loading = 1.0
    idio_bps = np.cumsum(rng.normal(0.0, config_number(config, "sim_idio_nav_sigma_bps"), n_seconds))
    nav_move_bps = factor_loading * market.factor_bps + idio_bps + build_nav_jump_bps(clock, schedule, ticker)
    log_live_nav = opening_log_nav + (nav_move_bps - nav_move_bps[0]) / BPS_PER_UNIT
    micro_noise_bps = simulate_ou_noise(
        rng,
        n_seconds,
        regime_value(config, "sim_micro_noise_sigma_bps_by_regime", regime),
        config_number(config, "sim_micro_noise_half_life_sec") / SIM_STEP_SEC,
    )
    premium_bps = common_premium_bps + micro_noise_bps + build_premium_shift_bps(clock, schedule, ticker)
    spread_noise = simulate_ou_noise(
        rng,
        n_seconds,
        config_number(config, "sim_half_spread_sigma"),
        config_number(config, "sim_state_half_life_sec") / SIM_STEP_SEC,
    )
    return TickerPath(
        log_mid=log_live_nav + premium_bps / BPS_PER_UNIT,
        log_live_nav=log_live_nav,
        log_stale_nav=smooth_stale_nav(log_live_nav, config_number(config, "sim_stale_nav_half_life_sec")),
        half_spread_bps=regime_value(config, "sim_half_spread_bps_by_regime", regime) * np.exp(spread_noise),
    )


def draw_poisson_times(rng: np.random.Generator, start_sec: float, end_sec: float, rate_per_sec: float) -> np.ndarray:
    """
    Draw homogeneous Poisson arrival times on an interval.

    :param rng: Random generator.
    :param start_sec: Interval start.
    :param end_sec: Interval end.
    :param rate_per_sec: Arrival rate.
    :return: Unsorted arrival times; empty when the interval has no length.
    """
    duration_sec = max(end_sec - start_sec, 0.0)
    n_arrivals = rng.poisson(rate_per_sec * duration_sec)
    return start_sec + duration_sec * rng.uniform(size=n_arrivals)


def draw_u_shaped_poisson_times(
    rng: np.random.Generator, clock: SessionClock, mean_rate_per_sec: float, amplitude: float
) -> np.ndarray:
    """
    Draw Poisson arrivals whose rate is U-shaped over the session.

    Trading is busiest just after the open and just before the close. The rate
    is proportional to 1 + amplitude * (2u - 1)^2, with u the elapsed share of
    the session, and is scaled so that the session average equals the mean
    rate. Arrivals are drawn at the peak rate and thinned.

    :param rng: Random generator.
    :param clock: Session clock.
    :param mean_rate_per_sec: Session-average arrival rate.
    :param amplitude: Extra rate at the open and close relative to midday.
    :return: Unsorted arrival times.
    """
    mean_shape = 1.0 + amplitude / 3.0
    peak_shape = 1.0 + amplitude
    candidates_sec = draw_poisson_times(
        rng, clock.start_sec, clock.end_sec, mean_rate_per_sec * peak_shape / mean_shape
    )
    session_share = (candidates_sec - clock.start_sec) / (clock.end_sec - clock.start_sec)
    shape = 1.0 + amplitude * (2.0 * session_share - 1.0) ** 2
    is_kept = rng.uniform(size=candidates_sec.size) < shape / peak_shape
    return candidates_sec[is_kept]


def add_self_exciting_offspring(
    rng: np.random.Generator, parent_times_sec: np.ndarray, branching_ratio: float, decay_sec: float
) -> np.ndarray:
    """
    Expand immigrant events into a Hawkes cluster with an exponential kernel.

    Each event triggers a Poisson number of children, generation by generation,
    which is the branching representation of a self-exciting process.

    :param rng: Random generator.
    :param parent_times_sec: Immigrant event times.
    :param branching_ratio: Mean number of children per event; must be below one.
    :param decay_sec: Mean delay between a parent and a child.
    :return: Times of immigrants and all descendants.
    :raises ValueError: If the branching ratio would make the cluster explode.
    """
    if branching_ratio >= 1.0:
        raise ValueError(f"branching ratio must be below 1, got {branching_ratio}")
    generations = [parent_times_sec]
    current_generation = parent_times_sec
    while current_generation.size > 0:
        child_counts = rng.poisson(branching_ratio, current_generation.size)
        delays_sec = rng.exponential(decay_sec, int(child_counts.sum()))
        current_generation = np.repeat(current_generation, child_counts) + delays_sec
        generations.append(current_generation)
    return np.concatenate(generations)


def draw_trade_sides(rng: np.random.Generator, n_trades: int, direction: int, config: Config) -> np.ndarray:
    """
    Draw trade sides, either balanced or tilted toward one direction.

    :param rng: Random generator.
    :param n_trades: Number of trades.
    :param direction: ``RANDOM_SIDE`` for balanced flow, else the driven side.
    :param config: Configuration dictionary.
    :return: Array of +1 / -1 sides.
    """
    uniforms = rng.uniform(size=n_trades)
    if direction == RANDOM_SIDE:
        return np.where(uniforms < EVEN_ODDS, BUY_SIDE, SELL_SIDE)
    is_driven = uniforms < config_number(config, "sim_flow_side_purity")
    return np.where(is_driven, direction, -direction)


def draw_share_sizes(rng: np.random.Generator, n_trades: int, median_size_key: str, config: Config) -> np.ndarray:
    """
    Draw lognormal ETF trade sizes, a mix of round lots and odd lots.

    Most trades print in multiples of 100 shares; the rest are odd lots of
    any whole number of shares, as on a real consolidated tape.

    :param rng: Random generator.
    :param n_trades: Number of trades.
    :param median_size_key: CONFIG knob holding the median trade size.
    :param config: Configuration dictionary.
    :return: Trade sizes in shares.
    """
    raw_sizes = config_number(config, median_size_key) * np.exp(
        rng.normal(0.0, config_number(config, "sim_etf_size_sigma"), n_trades)
    )
    is_round_lot = rng.uniform(size=n_trades) < config_number(config, "sim_etf_round_lot_prob")
    round_lot_sizes = np.maximum(np.round(raw_sizes / SHARE_LOT_SIZE), 1.0) * SHARE_LOT_SIZE
    odd_lot_sizes = np.maximum(np.round(raw_sizes), 1.0)
    return np.where(is_round_lot, round_lot_sizes, odd_lot_sizes)


def inflate_block_trades(rng: np.random.Generator, sizes: np.ndarray, config: Config) -> np.ndarray:
    """
    Turn a small share of background trades into large, uninformative blocks.

    Block sizes follow a truncated Pareto (power-law) tail, the shape reported
    for large equity trades. Blocks dominate dollar-volume imbalances while
    carrying no arbitrage signal, which is the realistic weakness of fixed
    volume bars.

    :param rng: Random generator.
    :param sizes: Trade sizes in shares.
    :param config: Configuration dictionary.
    :return: Trade sizes with blocks replaced by power-law draws.
    """
    is_block = rng.uniform(size=sizes.size) < config_number(config, "sim_etf_block_prob")
    block_min = config_number(config, "sim_etf_block_min_shares")
    tail_exponent = config_number(config, "sim_etf_block_tail_exponent")
    # Inverse-CDF draw of a Pareto variable truncated at the largest block.
    truncated_mass = 1.0 - (block_min / config_number(config, "sim_etf_block_max_shares")) ** tail_exponent
    survival = 1.0 - rng.uniform(size=sizes.size) * truncated_mass
    block_sizes = np.round(block_min * survival ** (-1.0 / tail_exponent) / SHARE_LOT_SIZE) * SHARE_LOT_SIZE
    return np.where(is_block, block_sizes, sizes)


def draw_etf_flow(
    rng: np.random.Generator, ticker: str, times_sec: np.ndarray, direction: int, median_size_key: str, config: Config
) -> EtfFlow:
    """
    Attach sides and share sizes to a set of ETF trade times.

    :param rng: Random generator.
    :param ticker: ETF ticker.
    :param times_sec: Trade times.
    :param direction: ``RANDOM_SIDE`` or the driven side.
    :param median_size_key: CONFIG knob holding the median trade size.
    :param config: Configuration dictionary.
    :return: The ETF trade batch.
    """
    return EtfFlow(
        ticker=ticker,
        time_sec=times_sec,
        side=draw_trade_sides(rng, times_sec.size, direction, config),
        size=draw_share_sizes(rng, times_sec.size, median_size_key, config),
    )


def round_to_market_sizes(
    rng: np.random.Generator, notional: np.ndarray, is_portfolio_trade: np.ndarray, config: Config
) -> np.ndarray:
    """
    Snap bond notionals to the sizes that actually print.

    Bonds trade in 1,000 par increments, and negotiated trades cluster at
    round sizes such as 100k, 250k, 1MM, or 5MM. Portfolio-trade prints are
    pro-rata slices of a basket, so they keep odd sizes.

    :param rng: Random generator.
    :param notional: Raw lognormal notionals in dollars.
    :param is_portfolio_trade: Portfolio-trade flags.
    :param config: Configuration dictionary.
    :return: Notionals in dollars, at least one par increment.
    """
    par_sizes = np.maximum(np.round(notional / BOND_PAR_INCREMENT), 1.0) * BOND_PAR_INCREMENT
    magnitude = 10.0 ** np.floor(np.log10(par_sizes))
    log_distance = np.abs(np.log(par_sizes / magnitude)[:, np.newaxis] - np.log(ROUND_SIZE_MANTISSAS))
    round_sizes = ROUND_SIZE_MANTISSAS[np.argmin(log_distance, axis=1)] * magnitude
    is_round = rng.uniform(size=notional.size) < config_number(config, "sim_trace_round_size_prob")
    return np.where(is_round & ~is_portfolio_trade, round_sizes, par_sizes)


def draw_trace_prints(
    rng: np.random.Generator,
    execution_sec: np.ndarray,
    is_pcf: np.ndarray,
    side: np.ndarray,
    is_portfolio_trade: np.ndarray,
    is_d2c: np.ndarray,
    is_voice: np.ndarray,
    notional_prefix: str,
    config: Config,
) -> TracePrints:
    """
    Attach lognormal notionals, clustered at round sizes, to a set of TRACE prints.

    :param rng: Random generator.
    :param execution_sec: Execution times.
    :param is_pcf: Whether each bond is in the PCF-core basket.
    :param side: Trade sides.
    :param is_portfolio_trade: Portfolio-trade flags.
    :param is_d2c: Dealer-to-customer flags.
    :param is_voice: Voice-block flags (select the slow reporting lag).
    :param notional_prefix: CONFIG prefix of the ``_median`` / ``_sigma`` notional knobs.
    :param config: Configuration dictionary.
    :return: The TRACE print batch.
    """
    raw_notional = config_number(config, f"{notional_prefix}_median") * np.exp(
        rng.normal(0.0, config_number(config, f"{notional_prefix}_sigma"), execution_sec.size)
    )
    return TracePrints(
        execution_sec=execution_sec,
        is_pcf=is_pcf,
        side=side,
        notional=round_to_market_sizes(rng, raw_notional, is_portfolio_trade, config),
        is_portfolio_trade=is_portfolio_trade,
        is_d2c=is_d2c,
        is_voice=is_voice,
    )


def simulate_background_etf_flow(rng: np.random.Generator, clock: SessionClock, config: Config) -> list[EtfFlow]:
    """
    Simulate balanced background trading in both ETFs.

    :param rng: Random generator.
    :param clock: Session clock.
    :param config: Configuration dictionary.
    :return: One trade batch per ticker.
    """
    rate_per_sec = config_number(config, "sim_etf_background_rate_per_sec")
    flows: list[EtfFlow] = []
    for ticker in (TICKER_A, TICKER_B):
        times_sec = draw_u_shaped_poisson_times(
            rng, clock, rate_per_sec, config_number(config, "sim_etf_intraday_u_amplitude")
        )
        sizes = draw_share_sizes(rng, times_sec.size, "sim_etf_size_median_shares", config)
        flows.append(
            EtfFlow(
                ticker=ticker,
                time_sec=times_sec,
                side=draw_trade_sides(rng, times_sec.size, RANDOM_SIDE, config),
                size=inflate_block_trades(rng, sizes, config),
            )
        )
    return flows


def simulate_background_trace(rng: np.random.Generator, clock: SessionClock, config: Config) -> list[TracePrints]:
    """
    Simulate uninformative TRACE prints: small electronic trades and voice blocks.

    :param rng: Random generator.
    :param clock: Session clock.
    :param config: Configuration dictionary.
    :return: Electronic and voice print batches.
    """
    times_sec = draw_poisson_times(
        rng, clock.start_sec, clock.end_sec, config_number(config, "sim_trace_background_rate_per_sec")
    )
    n_prints = times_sec.size
    n_pcf = config_int(config, "sim_n_pcf_cusips")
    pcf_share = n_pcf / (n_pcf + config_int(config, "sim_n_peer_cusips"))
    is_voice = rng.uniform(size=n_prints) < config_number(config, "sim_trace_background_voice_prob")
    is_pcf = rng.uniform(size=n_prints) < pcf_share
    is_d2c = rng.uniform(size=n_prints) < config_number(config, "sim_trace_background_d2c_prob")
    is_portfolio_draw = rng.uniform(size=n_prints) < config_number(config, "sim_trace_background_pt_prob")
    is_portfolio_trade = is_portfolio_draw & ~is_voice
    side = draw_trade_sides(rng, n_prints, RANDOM_SIDE, config)
    batches: list[TracePrints] = []
    for voice_flag, notional_prefix in ((False, "sim_trace_electronic_notional"), (True, "sim_trace_voice_notional")):
        keep = is_voice == voice_flag
        batches.append(
            draw_trace_prints(
                rng, times_sec[keep], is_pcf[keep], side[keep],
                is_portfolio_trade[keep], is_d2c[keep], is_voice[keep], notional_prefix, config,
            )
        )
    return batches


def ap_flow_window(episode: DislocationEpisode, config: Config) -> tuple[float, float]:
    """
    Determine when the AP trades the ETFs during a dislocation.

    An electronic AP trades the ETF throughout the lead window; a voice AP
    sources bonds by phone first and only hits the ETF once prices collapse.

    :param episode: The dislocation.
    :param config: Configuration dictionary.
    :return: Tuple of (start, end) of the AP's ETF trading, seconds since midnight.
    """
    if episode.style == ApStyle.ELECTRONIC:
        flow_start_sec = episode.ap_start_sec
    else:
        flow_start_sec = episode.collapse_start_sec
    tail_sec = config_number(config, "sim_ap_tail_half_lives") * episode.collapse_half_life_sec
    return flow_start_sec, episode.collapse_start_sec + tail_sec


def simulate_ap_trade_times(rng: np.random.Generator, episode: DislocationEpisode, config: Config) -> np.ndarray:
    """
    Simulate the self-exciting burst of AP trades in the dislocated ETF.

    :param rng: Random generator.
    :param episode: The dislocation.
    :param config: Configuration dictionary.
    :return: AP trade times in the dislocated ETF.
    """
    flow_start_sec, flow_end_sec = ap_flow_window(episode, config)
    immigrants_sec = draw_poisson_times(
        rng, flow_start_sec, flow_end_sec, config_number(config, "sim_etf_ap_rate_per_sec")
    )
    return add_self_exciting_offspring(
        rng,
        immigrants_sec,
        config_number(config, "sim_ap_branching_ratio"),
        config_number(config, "sim_ap_offspring_decay_sec"),
    )


def simulate_dislocation_etf_flow(
    rng: np.random.Generator, episode: DislocationEpisode, ap_times_sec: np.ndarray, config: Config
) -> list[EtfFlow]:
    """
    Simulate the ETF order flow of one dislocation.

    Pressure flow opens, widens, and slowly creeps the dislocation; AP flow
    opposes it in the dislocated ETF and hedges in the other ETF.

    :param rng: Random generator.
    :param episode: The dislocation.
    :param ap_times_sec: AP trade times in the dislocated ETF.
    :param config: Configuration dictionary.
    :return: ETF trade batches of the episode.
    """
    open_times_sec = draw_poisson_times(
        rng, episode.start_sec, episode.open_end_sec, config_number(config, "sim_etf_pressure_rate_per_sec")
    )
    widen_times_sec = draw_poisson_times(
        rng, episode.open_end_sec, episode.widen_end_sec, config_number(config, "sim_etf_widen_rate_per_sec")
    )
    creep_times_sec = draw_poisson_times(
        rng, episode.widen_end_sec, episode.ap_start_sec, config_number(config, "sim_etf_creep_rate_per_sec")
    )
    pressure_times_sec = np.concatenate([open_times_sec, widen_times_sec, creep_times_sec])
    hedge_start_sec, hedge_end_sec = ap_flow_window(episode, config)
    hedge_times_sec = draw_poisson_times(
        rng, hedge_start_sec, hedge_end_sec, config_number(config, "sim_etf_hedge_rate_per_sec")
    )
    hedge_ticker = OTHER_TICKER[episode.leg]
    return [
        draw_etf_flow(rng, episode.leg, pressure_times_sec, episode.direction, "sim_etf_size_median_shares", config),
        draw_etf_flow(rng, episode.leg, ap_times_sec, -episode.direction, "sim_etf_ap_size_median_shares", config),
        draw_etf_flow(rng, hedge_ticker, hedge_times_sec, episode.direction, "sim_etf_ap_size_median_shares", config),
    ]


def simulate_ap_portfolio_prints(
    rng: np.random.Generator, episode: DislocationEpisode, ap_times_sec: np.ndarray, config: Config
) -> TracePrints:
    """
    Simulate the portfolio-trade TRACE prints cross-excited by AP ETF trades.

    The AP buys the basket of a rich ETF (to create shares) and sells the
    basket of a cheap ETF (after redeeming), so the bond side follows the
    direction of the dislocation. ETF A's basket is the PCF-core set and
    ETF B's basket is the peer set.

    :param rng: Random generator.
    :param episode: The dislocation.
    :param ap_times_sec: AP trade times in the dislocated ETF.
    :param config: Configuration dictionary.
    :return: Portfolio-trade prints of the episode.
    """
    print_counts = rng.poisson(config_number(config, "sim_ap_pt_prints_per_etf_trade"), ap_times_sec.size)
    n_prints = int(print_counts.sum())
    delays_sec = rng.exponential(config_number(config, "sim_ap_pt_delay_mean_sec"), n_prints)
    return draw_trace_prints(
        rng,
        execution_sec=np.repeat(ap_times_sec, print_counts) + delays_sec,
        is_pcf=np.full(n_prints, episode.leg == TICKER_A),
        side=np.full(n_prints, episode.direction),
        is_portfolio_trade=np.full(n_prints, True),
        is_d2c=np.full(n_prints, True),
        is_voice=np.full(n_prints, False),
        notional_prefix="sim_ap_pt_notional",
        config=config,
    )


def simulate_ap_voice_blocks(rng: np.random.Generator, episode: DislocationEpisode, config: Config) -> TracePrints:
    """
    Simulate the voice blocks with which a voice-style AP sources its bonds.

    The blocks execute when the AP starts working, well before prices collapse,
    but only reach the tape after the slow reporting lag.

    :param rng: Random generator.
    :param episode: The dislocation.
    :param config: Configuration dictionary.
    :return: Voice-block prints; empty for an electronic AP.
    """
    if episode.style == ApStyle.VOICE:
        n_blocks = config_int(config, "sim_ap_voice_block_count_base") + int(
            rng.poisson(config_number(config, "sim_ap_voice_block_count_extra_mean"))
        )
    else:
        n_blocks = 0
    window_sec = config_number(config, "sim_ap_voice_block_window_sec")
    return draw_trace_prints(
        rng,
        execution_sec=episode.ap_start_sec + window_sec * rng.uniform(size=n_blocks),
        is_pcf=np.full(n_blocks, episode.leg == TICKER_A),
        side=np.full(n_blocks, episode.direction),
        is_portfolio_trade=np.full(n_blocks, False),
        is_d2c=np.full(n_blocks, True),
        is_voice=np.full(n_blocks, True),
        notional_prefix="sim_trace_voice_notional",
        config=config,
    )


def to_timestamps(trading_date: pd.Timestamp, seconds_since_midnight: np.ndarray) -> pd.DatetimeIndex:
    """
    Convert seconds since midnight into millisecond-resolution timestamps.

    :param trading_date: Calendar date of the session.
    :param seconds_since_midnight: Times of day in seconds.
    :return: Timestamps on that date.
    """
    milliseconds = np.round(seconds_since_midnight * MILLISECONDS_PER_SECOND).astype(np.int64)
    return trading_date + pd.to_timedelta(milliseconds, unit="ms")


def build_etf_frame(
    flows: list[EtfFlow],
    paths: dict[str, TickerPath],
    clock: SessionClock,
    day_index: int,
    trading_date: pd.Timestamp,
) -> pd.DataFrame:
    """
    Stamp every ETF trade with the prevailing quote and NAVs.

    :param flows: ETF trade batches of the day.
    :param paths: Latent paths per ticker.
    :param clock: Session clock.
    :param day_index: Trading-day index.
    :param trading_date: Calendar date of the session.
    :return: ``etf_events`` rows of the day.
    """
    frames: list[pd.DataFrame] = []
    for flow in flows:
        in_session = (flow.time_sec >= clock.start_sec) & (flow.time_sec <= clock.end_sec)
        times_sec = flow.time_sec[in_session]
        second_index = np.floor((times_sec - clock.start_sec) / SIM_STEP_SEC).astype(np.int64)
        path = paths[flow.ticker]
        mid_price = np.exp(path.log_mid[second_index])
        half_spread = mid_price * path.half_spread_bps[second_index] / BPS_PER_UNIT
        frames.append(
            pd.DataFrame(
                {
                    "timestamp": to_timestamps(trading_date, times_sec),
                    "day": day_index,
                    "ticker": flow.ticker,
                    "side": flow.side[in_session].astype(np.int64),
                    "size": flow.size[in_session],
                    "mid_price": mid_price,
                    "bid": mid_price - half_spread,
                    "ask": mid_price + half_spread,
                    "live_nav": np.exp(path.log_live_nav[second_index]),
                    "stale_nav": np.exp(path.log_stale_nav[second_index]),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def draw_truncated_lognormal(
    rng: np.random.Generator, n_draws: int, knob_prefix: str, bounds: tuple[float, float], config: Config
) -> np.ndarray:
    """
    Draw from a lognormal distribution restricted to an interval.

    Uses the inverse CDF on the probability mass inside the interval, so no
    draw is rejected or clipped onto a bound.

    :param rng: Random generator.
    :param n_draws: Number of draws.
    :param knob_prefix: CONFIG prefix of the ``_median_sec`` / ``_sigma`` knobs.
    :param bounds: Lower and upper bound of the interval.
    :param config: Configuration dictionary.
    :return: Draws inside the interval.
    """
    log_median = np.log(config_number(config, f"{knob_prefix}_median_sec"))
    sigma = config_number(config, f"{knob_prefix}_sigma")
    lower_mass = ndtr((np.log(bounds[0]) - log_median) / sigma)
    upper_mass = ndtr((np.log(bounds[1]) - log_median) / sigma)
    quantiles = rng.uniform(lower_mass, upper_mass, n_draws)
    return np.exp(log_median + sigma * ndtri(quantiles))


def draw_reporting_lags(rng: np.random.Generator, is_voice: np.ndarray, config: Config) -> np.ndarray:
    """
    Draw the bimodal TRACE reporting lag.

    Each mode is a lognormal truncated to the range fixed in CONFIG: most
    reports arrive early in the range and a thinner right tail runs up to the
    limit, instead of every lag in the range being equally likely.

    :param rng: Random generator.
    :param is_voice: Whether each print is a voice block.
    :param config: Configuration dictionary.
    :return: Reporting lag in seconds; always positive.
    """
    fast_lags = draw_truncated_lognormal(
        rng, is_voice.size, "sim_trace_lag_fast", config_pair(config, "trace_lag_fast_sec"), config
    )
    slow_lags = draw_truncated_lognormal(
        rng, is_voice.size, "sim_trace_lag_slow", config_pair(config, "trace_lag_slow_sec"), config
    )
    return np.where(is_voice, slow_lags, fast_lags)


def build_trace_frame(
    rng: np.random.Generator,
    batches: list[TracePrints],
    universe: CusipUniverse,
    clock: SessionClock,
    day_index: int,
    trading_date: pd.Timestamp,
    config: Config,
) -> pd.DataFrame:
    """
    Assign bonds, reporting lags, and the dissemination cap to TRACE prints.

    :param rng: Random generator.
    :param batches: TRACE print batches of the day.
    :param universe: Synthetic bond universe.
    :param clock: Session clock.
    :param day_index: Trading-day index.
    :param trading_date: Calendar date of the session.
    :param config: Configuration dictionary.
    :return: ``trace_events`` rows of the day.
    """
    execution_sec = np.concatenate([batch.execution_sec for batch in batches])
    in_session = (execution_sec >= clock.start_sec) & (execution_sec <= clock.end_sec)
    execution_sec = execution_sec[in_session]
    is_pcf = np.concatenate([batch.is_pcf for batch in batches])[in_session]
    is_voice = np.concatenate([batch.is_voice for batch in batches])[in_session]
    raw_notional = np.concatenate([batch.notional for batch in batches])[in_session]
    n_prints = execution_sec.size
    pcf_index = rng.integers(0, universe.n_pcf, n_prints)
    peer_index = rng.integers(universe.n_pcf, universe.cusips.size, n_prints)
    cusip_index = np.where(is_pcf, pcf_index, peer_index)
    cap_notional = config_number(config, "sim_trace_cap_notional")
    lag_sec = draw_reporting_lags(rng, is_voice, config)
    return pd.DataFrame(
        {
            "execution_time": to_timestamps(trading_date, execution_sec),
            "dissemination_time": to_timestamps(trading_date, execution_sec + lag_sec),
            "day": day_index,
            "cusip": universe.cusips[cusip_index],
            "side": np.concatenate([batch.side for batch in batches])[in_session].astype(np.int64),
            "notional": np.minimum(raw_notional, cap_notional),
            "dv01": universe.dv01[cusip_index],
            "is_pcf": is_pcf,
            "is_d2c": np.concatenate([batch.is_d2c for batch in batches])[in_session],
            "is_portfolio_trade": np.concatenate([batch.is_portfolio_trade for batch in batches])[in_session],
            "is_capped": raw_notional > cap_notional,
        }
    )


def build_market_frame(
    market: DayMarketState, clock: SessionClock, regime: Regime, day_index: int, trading_date: pd.Timestamp
) -> pd.DataFrame:
    """
    Assemble the 1-minute ``market_state`` rows of the day.

    :param market: Market state paths.
    :param clock: Session clock.
    :param regime: Regime of the day.
    :param day_index: Trading-day index.
    :param trading_date: Calendar date of the session.
    :return: ``market_state`` rows of the day.
    """
    return pd.DataFrame(
        {
            "timestamp": to_timestamps(trading_date, clock.minute_axis),
            "day": day_index,
            "cdx_chg_bps": market.cdx_chg_bps,
            "vix": market.vix,
            "dispersion_bps": market.dispersion_bps,
            "regime": int(regime),
        }
    )


def draw_cusip_universe(rng: np.random.Generator, config: Config) -> CusipUniverse:
    """
    Draw the synthetic bond universe and each bond's DV01.

    ``dv01`` is the dollar value of one basis point per dollar of notional
    (duration x 1e-4), so ``notional * dv01`` is the dollar DV01 of a print.

    :param rng: Random generator.
    :param config: Configuration dictionary.
    :return: The bond universe.
    """
    n_pcf = config_int(config, "sim_n_pcf_cusips")
    n_total = n_pcf + config_int(config, "sim_n_peer_cusips")
    duration_low, duration_high = config_pair(config, "sim_cusip_duration_years")
    durations = rng.uniform(duration_low, duration_high, n_total)
    cusips = np.array([SYNTHETIC_CUSIP_TEMPLATE.format(index=index) for index in range(n_total)])
    return CusipUniverse(cusips=cusips, dv01=durations / BPS_PER_UNIT, n_pcf=n_pcf)


def simulate_day_paths(
    rng: np.random.Generator,
    regime: Regime,
    clock: SessionClock,
    opening_log_nav: dict[str, float],
    market: DayMarketState,
    schedule: DaySchedule,
    config: Config,
) -> dict[str, TickerPath]:
    """
    Simulate the latent price paths of both ETFs for one session.

    :param rng: Random generator.
    :param regime: Regime of the day.
    :param clock: Session clock.
    :param opening_log_nav: Log live NAV of each ETF at the open.
    :param market: Market state of the day.
    :param schedule: Schedule of the day.
    :param config: Configuration dictionary.
    :return: Latent paths per ticker.
    """
    common_premium_bps = simulate_ou_noise(
        rng,
        clock.second_axis.size,
        regime_value(config, "sim_common_premium_sigma_bps_by_regime", regime),
        config_number(config, "sim_common_premium_half_life_sec") / SIM_STEP_SEC,
    )
    paths: dict[str, TickerPath] = {}
    for ticker in (TICKER_A, TICKER_B):
        paths[ticker] = simulate_ticker_path(
            rng, regime, clock, ticker, opening_log_nav[ticker], market, schedule, common_premium_bps, config
        )
    return paths


def simulate_day_flows(
    rng: np.random.Generator, clock: SessionClock, schedule: DaySchedule, config: Config
) -> tuple[list[EtfFlow], list[TracePrints]]:
    """
    Simulate every ETF trade and TRACE print of one session.

    Stale-NAV traps add no flow of their own: the ETF price follows the live
    NAV through quote updates, so a trap has no order-flow footprint at all.

    :param rng: Random generator.
    :param clock: Session clock.
    :param schedule: Schedule of the day.
    :param config: Configuration dictionary.
    :return: Tuple of (ETF trade batches, TRACE print batches).
    """
    etf_flows = simulate_background_etf_flow(rng, clock, config)
    trace_batches = simulate_background_trace(rng, clock, config)
    for episode in schedule.dislocations:
        ap_times_sec = simulate_ap_trade_times(rng, episode, config)
        etf_flows.extend(simulate_dislocation_etf_flow(rng, episode, ap_times_sec, config))
        trace_batches.append(simulate_ap_portfolio_prints(rng, episode, ap_times_sec, config))
        trace_batches.append(simulate_ap_voice_blocks(rng, episode, config))
    return etf_flows, trace_batches


def simulate_day(
    rng: np.random.Generator,
    day_index: int,
    trading_date: pd.Timestamp,
    regime: Regime,
    opening_log_nav: dict[str, float],
    universe: CusipUniverse,
    config: Config,
) -> DaySimulation:
    """
    Simulate one trading session end to end.

    :param rng: Random generator.
    :param day_index: Trading-day index.
    :param trading_date: Calendar date of the session.
    :param regime: Regime of the day.
    :param opening_log_nav: Log live NAV of each ETF at the open.
    :param universe: Synthetic bond universe.
    :param config: Configuration dictionary.
    :return: The three event tables of the day plus bookkeeping.
    """
    clock = build_session_clock(config)
    market = simulate_day_market_state(rng, regime, clock, config)
    schedule = schedule_day_episodes(rng, regime, clock, market.dispersion_bps, config)
    paths = simulate_day_paths(rng, regime, clock, opening_log_nav, market, schedule, config)
    etf_flows, trace_batches = simulate_day_flows(rng, clock, schedule, config)
    return DaySimulation(
        etf_events=build_etf_frame(etf_flows, paths, clock, day_index, trading_date),
        trace_events=build_trace_frame(rng, trace_batches, universe, clock, day_index, trading_date, config),
        market_state=build_market_frame(market, clock, regime, day_index, trading_date),
        closing_log_nav={ticker: float(path.log_live_nav[-1]) for ticker, path in paths.items()},
        n_dislocations=len(schedule.dislocations),
        n_traps=len(schedule.traps),
    )


def simulate_market_ecosystem(config: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Simulate the coupled two-ETF plus corporate-bond TRACE ecosystem.

    :param config: Configuration dictionary.
    :return: Tuple of (``etf_events``, ``trace_events``, ``market_state``).
    """
    rng = np.random.default_rng(config_int(config, "seed"))
    n_days = config_int(config, "n_days")
    regimes = draw_day_regimes(rng, n_days, config_number(config, "prob_risk_off"))
    trading_dates = pd.bdate_range(config_text(config, "sim_start_date"), periods=n_days)
    universe = draw_cusip_universe(rng, config)
    log_nav = {ticker: float(np.log(config_number(config, key))) for ticker, key in NAV_START_KEY.items()}
    days: list[DaySimulation] = []
    for day_index in range(n_days):
        day = simulate_day(
            rng, day_index, trading_dates[day_index], Regime(int(regimes[day_index])), log_nav, universe, config
        )
        log_nav = day.closing_log_nav
        days.append(day)
    n_dislocations = sum(day.n_dislocations for day in days)
    n_traps = sum(day.n_traps for day in days)
    logger.info(
        "simulated %d genuine dislocations and %d stale-NAV traps (%.1f%% traps)",
        n_dislocations, n_traps, 100.0 * n_traps / (n_dislocations + n_traps),
    )
    etf = pd.concat([day.etf_events for day in days], ignore_index=True)
    trace = pd.concat([day.trace_events for day in days], ignore_index=True)
    market = pd.concat([day.market_state for day in days], ignore_index=True)
    return (
        etf.sort_values("timestamp", kind="stable").reset_index(drop=True)[list(ETF_EVENT_COLUMNS)],
        trace.sort_values("dissemination_time", kind="stable").reset_index(drop=True)[list(TRACE_EVENT_COLUMNS)],
        market[list(MARKET_STATE_COLUMNS)],
    )


def print_simulation_summary(etf: pd.DataFrame, trace: pd.DataFrame, market: pd.DataFrame) -> None:
    """
    Print the basic counts of the simulated data set.

    :param etf: ``etf_events`` table.
    :param trace: ``trace_events`` table.
    :param market: ``market_state`` table.
    :return: None.
    """
    regime_by_day = market.groupby("day")["regime"].first()
    risk_off_share = float((regime_by_day == int(Regime.RISK_OFF)).mean())
    print(f"Total ETF ticks:      {len(etf):,}")
    print(f"Total TRACE prints:   {len(trace):,}")
    print(f"Market-state rows:    {len(market):,}")
    print(f"Trading days:         {regime_by_day.size}")
    print(f"Risk-Off days:        {100.0 * risk_off_share:.1f}%")
