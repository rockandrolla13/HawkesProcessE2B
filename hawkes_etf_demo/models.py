"""Functions extracted from the investigation notebook."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .config import Config, config_int, config_number
from .features import FeatureBlock, build_feature_set, select_event_samples
from .walk_forward import WalkForwardFold, assert_fold_separation, compute_uniqueness_weights, purged_walk_forward_splits
from .presentation import logger

# Cell 8: controlled ablation benchmark (Models 0-3).
LgbmParamValue = int | float | str | bool
PREDICTION_COLUMNS: tuple[str, ...] = ("sample_index", "fold_id", "model", "predicted_bps", "predicted_score")


class ModelId(str, Enum):
    """The four models of the ablation."""

    LINEAR_OU = "Model 0: Linear OU"
    NO_FLOW = "Model 1: Spread + Regime/Dispersion"
    SIMPLE_BARS = "Model 2: + Simple Bars"
    FULL_HAWKES = "Model 3: Full Hawkes"


NO_FLOW_BLOCKS: tuple[FeatureBlock, ...] = (
    FeatureBlock.VALUATION, FeatureBlock.MARKET_STATE, FeatureBlock.DISPERSION,
)
LIGHTGBM_MODEL_BLOCKS: dict[ModelId, tuple[FeatureBlock, ...]] = {
    ModelId.NO_FLOW: NO_FLOW_BLOCKS,
    ModelId.SIMPLE_BARS: NO_FLOW_BLOCKS + (FeatureBlock.SIMPLE_BARS, FeatureBlock.BAR_INTERACTION),
    ModelId.FULL_HAWKES: NO_FLOW_BLOCKS + (FeatureBlock.HAWKES, FeatureBlock.HAWKES_INTERACTION),
}


@dataclass(frozen=True)
class AblationResult:
    """Out-of-sample predictions of every model and the gain importances of the tree models."""

    predictions: pd.DataFrame
    importances: pd.DataFrame


@dataclass(frozen=True)
class PipelineResult:
    """Everything one end-to-end run produces from the three input tables."""

    samples: pd.DataFrame
    folds: list[WalkForwardFold]
    ablation: AblationResult


def model_feature_columns(model_id: ModelId, columns_by_block: dict[FeatureBlock, list[str]]) -> list[str]:
    """
    List the feature columns of one LightGBM model.

    :param model_id: Model identifier.
    :param columns_by_block: Column names per feature block.
    :return: Feature columns of the model.
    :raises KeyError: If the model is not a LightGBM model.
    """
    return [column for block in LIGHTGBM_MODEL_BLOCKS[model_id] for column in columns_by_block[block]]


def format_predictions(
    test: pd.DataFrame, fold_id: int, model_id: ModelId, predicted_bps: np.ndarray, predicted_score: np.ndarray
) -> pd.DataFrame:
    """
    Package the out-of-sample predictions of one model on one fold.

    :param test: Test samples of the fold.
    :param fold_id: Fold identifier.
    :param model_id: Model identifier.
    :param predicted_bps: Predicted gross return of the trade in bps.
    :param predicted_score: Ranking score for clearing the round-trip cost.
    :return: Prediction rows in the ``PREDICTION_COLUMNS`` layout.
    """
    return pd.DataFrame(
        {
            "sample_index": test.index.to_numpy(),
            "fold_id": fold_id,
            "model": model_id.value,
            "predicted_bps": predicted_bps,
            "predicted_score": predicted_score,
        }
    )


def fit_predict_linear_baseline(train: pd.DataFrame, test: pd.DataFrame, fold_id: int) -> pd.DataFrame:
    """
    Fit Model 0: linear mean reversion on the relative premium alone.

    An Ornstein-Uhlenbeck spread reverts in proportion to its level, so the
    sign-aligned target is regressed on |Delta P_AB|. The same fitted value
    serves as the ranking score because the model has no other input.

    :param train: Training samples.
    :param test: Test samples.
    :param fold_id: Fold identifier.
    :return: Out-of-sample predictions.
    """
    model = LinearRegression()
    model.fit(
        train[["rel_prem_bps"]].abs().to_numpy(),
        train["target_bps"].to_numpy(),
        sample_weight=train["uniqueness_weight"].to_numpy(),
    )
    predicted_bps = model.predict(test[["rel_prem_bps"]].abs().to_numpy())
    return format_predictions(test, fold_id, ModelId.LINEAR_OU, predicted_bps, predicted_bps)


class LgbmObjective(str, Enum):
    """LightGBM objectives used by the ablation."""

    REGRESSION = "regression"
    BINARY = "binary"


def lightgbm_params(objective: LgbmObjective, config: Config) -> dict[str, LgbmParamValue]:
    """
    Translate CONFIG into LightGBM training parameters.

    :param objective: Learning objective.
    :param config: Configuration dictionary.
    :return: Parameters for ``lgb.train``.
    """
    return {
        "objective": objective.value,
        "learning_rate": config_number(config, "lgbm_learning_rate"),
        "num_leaves": config_int(config, "lgbm_num_leaves"),
        "min_data_in_leaf": config_int(config, "lgbm_min_child_samples"),
        "bagging_fraction": config_number(config, "lgbm_subsample"),
        "bagging_freq": config_int(config, "lgbm_subsample_freq"),
        "feature_fraction": config_number(config, "lgbm_colsample_bytree"),
        "lambda_l2": config_number(config, "lgbm_reg_lambda"),
        "seed": config_int(config, "seed"),
        "num_threads": config_int(config, "lgbm_num_threads"),
        "deterministic": True,
        "force_row_wise": True,
        "verbosity": -1,
    }


def train_booster(
    objective: LgbmObjective, train: pd.DataFrame, val: pd.DataFrame, features: list[str], target: str, config: Config
) -> lgb.Booster:
    """
    Train a LightGBM booster with uniqueness weights and validation early stopping.

    :param objective: Learning objective.
    :param train: Training samples.
    :param val: Validation samples, used only to choose the number of trees.
    :param features: Feature columns.
    :param target: Target column.
    :param config: Configuration dictionary.
    :return: The trained booster, truncated at its best iteration.
    """
    train_set = lgb.Dataset(train[features], label=train[target], weight=train["uniqueness_weight"])
    val_set = lgb.Dataset(val[features], label=val[target], weight=val["uniqueness_weight"], reference=train_set)
    return lgb.train(
        lightgbm_params(objective, config),
        train_set,
        num_boost_round=config_int(config, "lgbm_n_estimators"),
        valid_sets=[val_set],
        callbacks=[lgb.early_stopping(config_int(config, "lgbm_early_stopping_rounds"), verbose=False)],
    )


def gain_importance(booster: lgb.Booster, features: list[str], fold_id: int, model_id: ModelId) -> pd.DataFrame:
    """
    Extract the split-gain importance of a trained booster.

    :param booster: Trained booster.
    :param features: Feature columns in training order.
    :param fold_id: Fold identifier.
    :param model_id: Model identifier.
    :return: One row per feature with its total gain.
    """
    gains = booster.feature_importance(importance_type="gain")
    return pd.DataFrame({"fold_id": fold_id, "model": model_id.value, "feature": features, "gain": gains})


def fit_predict_lightgbm(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    fold_id: int,
    model_id: ModelId,
    features: list[str],
    config: Config,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fit one LightGBM model (regressor plus classifier) and predict the test window.

    :param train: Training samples.
    :param val: Validation samples.
    :param test: Test samples.
    :param fold_id: Fold identifier.
    :param model_id: Model identifier.
    :param features: Feature columns of the model.
    :param config: Configuration dictionary.
    :return: Tuple of (out-of-sample predictions, regressor gain importances).
    :raises ValueError: If the training labels contain a single class.
    """
    if train["target_cls"].nunique() < 2:
        raise ValueError(f"fold {fold_id}: training labels contain a single class")
    regressor = train_booster(LgbmObjective.REGRESSION, train, val, features, "target_bps", config)
    classifier = train_booster(LgbmObjective.BINARY, train, val, features, "target_cls", config)
    predictions = format_predictions(
        test,
        fold_id,
        model_id,
        regressor.predict(test[features]),
        classifier.predict(test[features]),
    )
    return predictions, gain_importance(regressor, features, fold_id, model_id)


def run_fold(
    samples: pd.DataFrame, fold: WalkForwardFold, columns_by_block: dict[FeatureBlock, list[str]], config: Config
) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    """
    Fit and score all four models on one fold.

    :param samples: Event samples with uniqueness weights.
    :param fold: The fold.
    :param columns_by_block: Column names per feature block.
    :param config: Configuration dictionary.
    :return: Tuple of (prediction frames, importance frames).
    """
    train = samples.iloc[fold.train_positions]
    val = samples.iloc[fold.val_positions]
    test = samples.iloc[fold.test_positions]
    predictions = [fit_predict_linear_baseline(train, test, fold.fold_id)]
    importances: list[pd.DataFrame] = []
    for model_id in LIGHTGBM_MODEL_BLOCKS:
        features = model_feature_columns(model_id, columns_by_block)
        model_predictions, model_importances = fit_predict_lightgbm(
            train, val, test, fold.fold_id, model_id, features, config
        )
        predictions.append(model_predictions)
        importances.append(model_importances)
    return predictions, importances


def run_ablation(
    samples: pd.DataFrame,
    folds: list[WalkForwardFold],
    columns_by_block: dict[FeatureBlock, list[str]],
    config: Config,
) -> AblationResult:
    """
    Run Models 0-3 across identical purged walk-forward folds.

    :param samples: Event samples with uniqueness weights.
    :param folds: Walk-forward folds.
    :param columns_by_block: Column names per feature block.
    :param config: Configuration dictionary.
    :return: Out-of-sample predictions and importances of all folds.
    """
    predictions: list[pd.DataFrame] = []
    importances: list[pd.DataFrame] = []
    for fold in folds:
        fold_predictions, fold_importances = run_fold(samples, fold, columns_by_block, config)
        predictions.extend(fold_predictions)
        importances.extend(fold_importances)
        logger.info("fold %d scored on %d out-of-sample events", fold.fold_id, fold.test_positions.size)
    return AblationResult(
        predictions=pd.concat(predictions, ignore_index=True)[list(PREDICTION_COLUMNS)],
        importances=pd.concat(importances, ignore_index=True),
    )


def run_demo_pipeline(etf: pd.DataFrame, trace: pd.DataFrame, market: pd.DataFrame, config: Config) -> PipelineResult:
    """
    Run features, targets, folds, and the ablation from the three input tables.

    This single entry point is what lets the lookahead stress test rerun the
    whole study with a different event clock and nothing else changed.

    :param etf: ``etf_events`` table.
    :param trace: ``trace_events`` table.
    :param market: ``market_state`` table.
    :param config: Configuration dictionary.
    :return: Samples, folds, and ablation output of the run.
    """
    features = build_feature_set(etf, trace, market, config)
    samples = select_event_samples(features.frame, config)
    samples["uniqueness_weight"] = compute_uniqueness_weights(samples, config)
    folds = list(
        purged_walk_forward_splits(
            samples,
            train_days=config_int(config, "train_days"),
            val_days=config_int(config, "val_days"),
            test_days=config_int(config, "test_days"),
            embargo_days=config_int(config, "embargo_days"),
        )
    )
    assert_fold_separation(samples, folds, config)
    return PipelineResult(
        samples=samples, folds=folds, ablation=run_ablation(samples, folds, features.columns_by_block, config)
    )
