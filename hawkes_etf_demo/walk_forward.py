"""Functions extracted from the investigation notebook."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config, SECONDS_PER_HOUR, config_int, config_number

# Cell 7: purged walk-forward harness and uniqueness weights.
@dataclass(frozen=True)
class WalkForwardFold:
    """One fold: trading days and row positions of the train, validation, and test windows."""

    fold_id: int
    train_days: np.ndarray
    val_days: np.ndarray
    test_days: np.ndarray
    train_positions: np.ndarray
    val_positions: np.ndarray
    test_positions: np.ndarray


def purged_walk_forward_splits(
    df: pd.DataFrame, train_days: int, val_days: int, test_days: int, embargo_days: int
) -> Iterator[WalkForwardFold]:
    """
    Yield rolling train / validation / test folds separated by embargo gaps.

    Windows are whole trading days laid out as train, embargo, validation,
    embargo, test. The layout advances by ``test_days`` so test windows never
    overlap, and only folds with a full test window are produced. Because every
    label horizon ends inside its own session, day-level windows plus the
    embargo purge all label overlap between windows.

    :param df: Event samples with a ``day`` column.
    :param train_days: Trading days in the training window.
    :param val_days: Trading days in the validation window.
    :param test_days: Trading days in the test window.
    :param embargo_days: Trading days dropped between consecutive windows.
    :return: Iterator over folds.
    :raises ValueError: If the data are too short for a single fold.
    """
    unique_days = np.sort(df["day"].unique())
    fold_span = train_days + embargo_days + val_days + embargo_days + test_days
    if unique_days.size < fold_span:
        raise ValueError(f"need at least {fold_span} trading days for one fold, got {unique_days.size}")
    sample_days = df["day"].to_numpy()
    val_offset = train_days + embargo_days
    test_offset = val_offset + val_days + embargo_days
    for fold_id, start in enumerate(range(0, unique_days.size - fold_span + 1, test_days)):
        fold_train_days = unique_days[start:start + train_days]
        fold_val_days = unique_days[start + val_offset:start + val_offset + val_days]
        fold_test_days = unique_days[start + test_offset:start + test_offset + test_days]
        yield WalkForwardFold(
            fold_id=fold_id,
            train_days=fold_train_days,
            val_days=fold_val_days,
            test_days=fold_test_days,
            train_positions=np.flatnonzero(np.isin(sample_days, fold_train_days)),
            val_positions=np.flatnonzero(np.isin(sample_days, fold_val_days)),
            test_positions=np.flatnonzero(np.isin(sample_days, fold_test_days)),
        )


def compute_uniqueness_weights(samples: pd.DataFrame, config: Config) -> np.ndarray:
    """
    Compute concurrency-based sample weights w_i = 1 / c_i.

    c_i counts the label horizons that are active at t_i: the samples whose
    start lies in (t_i - horizon, t_i], the sample itself included.

    :param samples: Event samples sorted by time, with a ``clock_sec`` column.
    :param config: Configuration dictionary.
    :return: Weight of every sample.
    :raises ValueError: If the samples are not sorted by time.
    """
    clock_sec = samples["clock_sec"].to_numpy()
    if bool(np.any(np.diff(clock_sec) < 0.0)):
        raise ValueError("event samples must be sorted by time")
    horizon_sec = config_number(config, "horizon_sec")
    first_active = np.searchsorted(clock_sec, clock_sec - horizon_sec, side="right")
    concurrency = np.arange(clock_sec.size) - first_active + 1
    return 1.0 / concurrency


def window_gap_days(all_days: np.ndarray, earlier_days: np.ndarray, later_days: np.ndarray) -> int:
    """
    Count the trading days strictly between two windows.

    :param all_days: Sorted unique trading days of the data set.
    :param earlier_days: Days of the earlier window.
    :param later_days: Days of the later window.
    :return: Number of trading days in the gap; negative when the windows overlap.
    """
    last_earlier = int(np.searchsorted(all_days, earlier_days.max()))
    first_later = int(np.searchsorted(all_days, later_days.min()))
    return first_later - last_earlier - 1


def count_shared_positions(windows: tuple[np.ndarray, np.ndarray, np.ndarray]) -> int:
    """
    Count the samples that appear in more than one window of a fold.

    :param windows: Row positions of the train, validation, and test windows.
    :return: Number of shared samples across all window pairs.
    """
    train_positions, val_positions, test_positions = windows
    shared_train_val = np.intersect1d(train_positions, val_positions).size
    shared_train_test = np.intersect1d(train_positions, test_positions).size
    shared_val_test = np.intersect1d(val_positions, test_positions).size
    return int(shared_train_val + shared_train_test + shared_val_test)


def assert_fold_separation(samples: pd.DataFrame, folds: list[WalkForwardFold], config: Config) -> pd.DataFrame:
    """
    Verify that no fold lets information cross between its windows.

    Checks, per fold: the three windows share no sample; consecutive windows
    are at least ``embargo_days`` trading days apart; and every label of the
    earlier window has matured before the later window begins. Across folds,
    test windows must be disjoint.

    :param samples: Event samples.
    :param folds: Folds to verify.
    :param config: Configuration dictionary.
    :return: One row per fold with the measured gaps.
    :raises AssertionError: If any separation rule is violated.
    """
    embargo_days = config_int(config, "embargo_days")
    horizon_sec = config_number(config, "horizon_sec")
    all_days = np.sort(samples["day"].unique())
    clock_sec = samples["clock_sec"].to_numpy()
    rows: list[dict[str, float]] = []
    seen_test_positions: set[int] = set()
    for fold in folds:
        n_shared = count_shared_positions((fold.train_positions, fold.val_positions, fold.test_positions))
        assert n_shared == 0, f"fold {fold.fold_id}: windows share {n_shared} samples"
        assert seen_test_positions.isdisjoint(fold.test_positions), f"fold {fold.fold_id}: test window overlaps"
        seen_test_positions.update(int(position) for position in fold.test_positions)
        train_val_gap = window_gap_days(all_days, fold.train_days, fold.val_days)
        val_test_gap = window_gap_days(all_days, fold.val_days, fold.test_days)
        train_test_gap = window_gap_days(all_days, fold.train_days, fold.test_days)
        assert train_val_gap >= embargo_days, f"fold {fold.fold_id}: train/validation gap {train_val_gap} days"
        assert val_test_gap >= embargo_days, f"fold {fold.fold_id}: validation/test gap {val_test_gap} days"
        assert train_test_gap >= embargo_days, f"fold {fold.fold_id}: train/test gap {train_test_gap} days"
        train_label_end = clock_sec[fold.train_positions].max() + horizon_sec
        val_label_end = clock_sec[fold.val_positions].max() + horizon_sec
        assert train_label_end < clock_sec[fold.val_positions].min(), f"fold {fold.fold_id}: train labels overlap"
        assert val_label_end < clock_sec[fold.test_positions].min(), f"fold {fold.fold_id}: validation labels overlap"
        rows.append(
            {
                "fold": float(fold.fold_id),
                "train_samples": float(fold.train_positions.size),
                "val_samples": float(fold.val_positions.size),
                "test_samples": float(fold.test_positions.size),
                "train_val_gap_days": float(train_val_gap),
                "val_test_gap_days": float(val_test_gap),
                "train_test_gap_days": float(train_test_gap),
                "train_to_test_gap_hours": float(
                    (clock_sec[fold.test_positions].min() - train_label_end) / SECONDS_PER_HOUR
                ),
            }
        )
    return pd.DataFrame(rows).set_index("fold")
