"""Functions extracted from the investigation notebook."""

from __future__ import annotations


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_auc_score

from .config import Config, Regime, config_number
from .presentation import FIGURE_SIZE
from .models import ModelId, run_demo_pipeline

# Cell 9.1: ablation summary table (out-of-sample).
METRIC_COLUMNS: tuple[str, ...] = (
    "OOS RMSE (bps)", "ROC-AUC", "Hit Rate", "Avg Net bps/trade", "Net-of-Spread Sharpe", "Trades", "OOS samples",
)
MIN_DAYS_FOR_SHARPE = 2


def score_predictions(samples: pd.DataFrame, predictions: pd.DataFrame, config: Config) -> pd.DataFrame:
    """
    Join predictions with realised outcomes and apply the trading rule.

    A trade is taken when the predicted gross return exceeds the round-trip
    cost; its net result is the realised return minus that cost.

    :param samples: Event samples.
    :param predictions: Out-of-sample predictions.
    :param config: Configuration dictionary.
    :return: One row per (sample, model) with outcome, trade flag, and net bps.
    """
    outcome_columns = ["day", "regime", "dispersion_bps", "rel_prem_bps", "target_bps", "target_cls"]
    scored = predictions.join(samples[outcome_columns], on="sample_index")
    cost_bps = config_number(config, "round_trip_cost_bps")
    scored["is_trade"] = scored["predicted_bps"] > cost_bps
    scored["net_bps"] = scored["target_bps"] - cost_bps
    return scored


def daily_net_pnl_bps(scored_model: pd.DataFrame, config: Config) -> pd.Series:
    """
    Aggregate the net result of taken trades into a daily return on capital.

    Each trade is held for one horizon, so at most horizon / grid-step trades
    are open at once; every trade is therefore sized at that fraction of
    capital. Days without a trade earn zero.

    :param scored_model: Scored rows of one model.
    :param config: Configuration dictionary.
    :return: Net bps on capital per day covered by the rows.
    """
    capital_fraction = config_number(config, "grid_freq_sec") / config_number(config, "horizon_sec")
    traded_net = scored_model["net_bps"].where(scored_model["is_trade"], 0.0)
    return traded_net.groupby(scored_model["day"]).sum() * capital_fraction


def annualized_sharpe(daily_pnl: pd.Series, config: Config) -> float:
    """
    Annualise the Sharpe ratio of a daily net return series.

    :param daily_pnl: Daily net return on capital.
    :param config: Configuration dictionary.
    :return: Annualised Sharpe ratio; NaN when it is undefined (too few days or no variation).
    """
    if daily_pnl.size < MIN_DAYS_FOR_SHARPE:
        return float("nan")
    daily_std = float(daily_pnl.std(ddof=1))
    if daily_std == 0.0:
        return float("nan")
    return float(daily_pnl.mean()) / daily_std * float(np.sqrt(config_number(config, "annualization_days")))


def summarize_model(scored_model: pd.DataFrame, config: Config) -> dict[str, float]:
    """
    Compute the out-of-sample metrics of one model on a set of scored rows.

    :param scored_model: Scored rows of one model.
    :param config: Configuration dictionary.
    :return: Metrics keyed by ``METRIC_COLUMNS``; trade metrics are NaN when no trade is taken.
    """
    trades = scored_model.loc[scored_model["is_trade"]]
    errors = scored_model["predicted_bps"] - scored_model["target_bps"]
    if len(trades) > 0:
        hit_rate = float((trades["net_bps"] > 0.0).mean())
        average_net_bps = float(trades["net_bps"].mean())
    else:
        hit_rate = float("nan")
        average_net_bps = float("nan")
    return {
        "OOS RMSE (bps)": float(np.sqrt((errors**2).mean())),
        "ROC-AUC": float(roc_auc_score(scored_model["target_cls"], scored_model["predicted_score"])),
        "Hit Rate": hit_rate,
        "Avg Net bps/trade": average_net_bps,
        "Net-of-Spread Sharpe": annualized_sharpe(daily_net_pnl_bps(scored_model, config), config),
        "Trades": float(len(trades)),
        "OOS samples": float(len(scored_model)),
    }


def build_metrics_table(scored: pd.DataFrame, config: Config) -> pd.DataFrame:
    """
    Build the metrics table with one row per model.

    :param scored: Output of ``score_predictions``.
    :param config: Configuration dictionary.
    :return: Metrics table indexed by model name, in ablation order.
    """
    rows = {
        model_id.value: summarize_model(scored.loc[scored["model"] == model_id.value], config)
        for model_id in ModelId
    }
    return pd.DataFrame.from_dict(rows, orient="index")[list(METRIC_COLUMNS)]


def build_daily_pnl_frame(scored: pd.DataFrame, config: Config) -> pd.DataFrame:
    """
    Collect the daily net return of every model in long form.

    :param scored: Output of ``score_predictions``.
    :param config: Configuration dictionary.
    :return: One row per (model, test day) with the daily and the cumulative net return in bps.
    """
    frames: list[pd.DataFrame] = []
    for model_id in ModelId:
        daily = daily_net_pnl_bps(scored.loc[scored["model"] == model_id.value], config).sort_index()
        frames.append(
            pd.DataFrame(
                {
                    "model": model_id.value,
                    "test_day": np.arange(1, daily.size + 1),
                    "daily_net_bps": daily.to_numpy(),
                    "cumulative_net_bps": daily.cumsum().to_numpy(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def plot_daily_pnl(daily_pnl: pd.DataFrame) -> None:
    """
    Plot the cumulative and the day-by-day net return of every model.

    :param daily_pnl: Output of ``build_daily_pnl_frame``.
    :return: None.
    """
    figure, (cumulative_axis, daily_axis) = plt.subplots(1, 2, figsize=(FIGURE_SIZE[0] + 3.0, FIGURE_SIZE[1]))
    sns.lineplot(
        data=daily_pnl, x="test_day", y="cumulative_net_bps", hue="model", marker="o", errorbar=None,
        ax=cumulative_axis,
    )
    cumulative_axis.set_xlabel("Out-of-sample test day")
    cumulative_axis.set_ylabel("Cumulative net return on capital (bps)")
    cumulative_axis.set_title("Cumulative net return over the test days")
    cumulative_axis.legend(fontsize=8, title=None)
    short_names = daily_pnl["model"].str.split(":").str[0]
    sns.barplot(x=short_names, y=daily_pnl["daily_net_bps"], hue=short_names, errorbar=None, alpha=0.6, ax=daily_axis)
    sns.swarmplot(x=short_names, y=daily_pnl["daily_net_bps"], color="black", size=4, ax=daily_axis)
    daily_axis.set_xlabel("")
    daily_axis.set_ylabel("Daily net return on capital (bps)")
    daily_axis.set_title("Daily net return: bar = mean, dots = individual test days")
    plt.tight_layout()
    plt.show()




# Cell 9.2: regime breakdown (Risk-On vs Risk-Off, High vs Low dispersion).
SLICE_BAR_WIDTH = 0.2


def regime_slices(scored: pd.DataFrame, config: Config) -> dict[str, pd.Series]:
    """
    Define the regime and dispersion slices of the out-of-sample rows.

    :param scored: Output of ``score_predictions``.
    :param config: Configuration dictionary.
    :return: Boolean row masks keyed by slice label.
    """
    dispersion_split = scored["dispersion_bps"].quantile(config_number(config, "dispersion_split_quantile"))
    return {
        "Risk-On": scored["regime"] == int(Regime.RISK_ON),
        "Risk-Off": scored["regime"] == int(Regime.RISK_OFF),
        "Low dispersion": scored["dispersion_bps"] <= dispersion_split,
        "High dispersion": scored["dispersion_bps"] > dispersion_split,
    }


def build_regime_table(scored: pd.DataFrame, config: Config) -> pd.DataFrame:
    """
    Compute net bps per trade and Sharpe of every model within every slice.

    :param scored: Output of ``score_predictions``.
    :param config: Configuration dictionary.
    :return: Long table with one row per (slice, model).
    """
    rows: list[dict[str, float | str]] = []
    for slice_label, mask in regime_slices(scored, config).items():
        for model_id in ModelId:
            slice_rows = scored.loc[mask & (scored["model"] == model_id.value)]
            trades = slice_rows.loc[slice_rows["is_trade"]]
            if len(trades) > 0:
                average_net_bps = float(trades["net_bps"].mean())
            else:
                average_net_bps = float("nan")
            rows.append(
                {
                    "slice": slice_label,
                    "model": model_id.value,
                    "Avg Net bps/trade": average_net_bps,
                    "Net-of-Spread Sharpe": annualized_sharpe(daily_net_pnl_bps(slice_rows, config), config),
                    "Trades": float(len(trades)),
                    "OOS samples": float(len(slice_rows)),
                    "Days": float(slice_rows["day"].nunique()),
                }
            )
    return pd.DataFrame(rows)


def plot_regime_breakdown(regime_table: pd.DataFrame) -> None:
    """
    Plot net bps per trade and Sharpe by slice, one bar per model.

    :param regime_table: Output of ``build_regime_table``.
    :return: None.
    """
    slice_labels = list(regime_table["slice"].unique())
    figure, axes = plt.subplots(1, 2, figsize=(FIGURE_SIZE[0] + 3.0, FIGURE_SIZE[1]))
    for axis, metric in zip(axes, ("Avg Net bps/trade", "Net-of-Spread Sharpe"), strict=True):
        pivot = regime_table.pivot(index="slice", columns="model", values=metric).loc[slice_labels]
        for position, model_id in enumerate(ModelId):
            offsets = np.arange(len(slice_labels)) + (position - (len(ModelId) - 1) / 2.0) * SLICE_BAR_WIDTH
            axis.bar(offsets, pivot[model_id.value].to_numpy(), width=SLICE_BAR_WIDTH, label=model_id.value)
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_xticks(np.arange(len(slice_labels)))
        axis.set_xticklabels(slice_labels)
        axis.set_title(f"{metric} by regime slice (out-of-sample)")
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.show()




# Cell 9.3: feature importance and the Delta P x dispersion interaction.
TOP_IMPORTANCE_COUNT = 15
PREMIUM_BIN_COUNT = 8
MIN_SAMPLES_PER_BIN = 5
DISPERSION_COLORS: dict[str, str] = {"Low dispersion": "tab:green", "High dispersion": "tab:red"}


def top_gain_importances(importances: pd.DataFrame, model_id: ModelId) -> pd.Series:
    """
    Rank the features of one model by their share of total split gain across folds.

    :param importances: Importance rows from ``run_ablation``.
    :param model_id: Model identifier.
    :return: Gain share of the top features, largest first.
    """
    model_gains = importances.loc[importances["model"] == model_id.value].groupby("feature")["gain"].sum()
    gain_share = model_gains / model_gains.sum()
    return gain_share.sort_values(ascending=False).head(TOP_IMPORTANCE_COUNT)


def binned_collapse_probability(scored_model: pd.DataFrame) -> pd.DataFrame:
    """
    Average the predicted collapse probability within bins of |Delta P_AB|.

    :param scored_model: Scored rows of one model within one dispersion bucket.
    :return: Mean |Delta P_AB| and mean predicted probability per sufficiently populated bin.
    """
    abs_premium = scored_model["rel_prem_bps"].abs()
    bins = pd.qcut(abs_premium, PREMIUM_BIN_COUNT, duplicates="drop")
    grouped = pd.DataFrame(
        {"abs_premium": abs_premium, "probability": scored_model["predicted_score"]}
    ).groupby(bins, observed=True)
    binned = grouped.mean()
    return binned.loc[grouped.size() >= MIN_SAMPLES_PER_BIN]


def plot_importance_and_interaction(top_gains: pd.Series, scored_model: pd.DataFrame, config: Config) -> None:
    """
    Plot the top gain importances next to predicted collapse probability by dispersion.

    :param top_gains: Output of ``top_gain_importances``.
    :param scored_model: Scored out-of-sample rows of the full Hawkes model.
    :param config: Configuration dictionary.
    :return: None.
    """
    dispersion_split = scored_model["dispersion_bps"].quantile(config_number(config, "dispersion_split_quantile"))
    buckets = {
        "Low dispersion": scored_model.loc[scored_model["dispersion_bps"] <= dispersion_split],
        "High dispersion": scored_model.loc[scored_model["dispersion_bps"] > dispersion_split],
    }
    figure, (importance_axis, scatter_axis) = plt.subplots(1, 2, figsize=(FIGURE_SIZE[0] + 3.0, FIGURE_SIZE[1] + 1.2))
    importance_axis.barh(top_gains.index[::-1], top_gains.to_numpy()[::-1], color="tab:blue")
    importance_axis.set_xlabel("Share of total split gain")
    importance_axis.set_title(f"Top {TOP_IMPORTANCE_COUNT} gain importances ({ModelId.FULL_HAWKES.value})")
    for label, bucket in buckets.items():
        color = DISPERSION_COLORS[label]
        scatter_axis.scatter(bucket["rel_prem_bps"].abs(), bucket["predicted_score"], s=6, alpha=0.25, color=color)
        binned = binned_collapse_probability(bucket)
        scatter_axis.plot(
            binned["abs_premium"], binned["probability"], color=color, linewidth=2.5, marker="o", label=label
        )
    scatter_axis.set_xlabel("|Delta P_AB(t)| (bps)")
    scatter_axis.set_ylabel("Predicted probability the trade clears costs")
    scatter_axis.set_title("Predicted collapse probability versus dislocation size")
    scatter_axis.legend()
    plt.tight_layout()
    plt.show()




# Cell 9.4: lookahead bias demo - the same study with a leaky versus a clean TRACE clock.
LEAK_RUN_LABELS: dict[bool, str] = {
    False: "Clean (dissemination_time)",
    True: "Leaky (execution_time)",
}
LEAK_DEMO_MODELS: tuple[ModelId, ...] = (ModelId.SIMPLE_BARS, ModelId.FULL_HAWKES)


def run_with_trace_clock(
    etf: pd.DataFrame, trace: pd.DataFrame, market: pd.DataFrame, config: Config, use_leaky_execution_time: bool
) -> pd.DataFrame:
    """
    Rerun the whole study with the TRACE event clock set explicitly.

    :param etf: ``etf_events`` table.
    :param trace: ``trace_events`` table.
    :param market: ``market_state`` table.
    :param config: Baseline configuration dictionary; it is copied, not modified.
    :param use_leaky_execution_time: True to key TRACE features on execution time.
    :return: Metrics table of the run.
    """
    run_config: Config = dict(config)
    run_config["use_leaky_execution_time"] = use_leaky_execution_time
    result = run_demo_pipeline(etf, trace, market, run_config)
    scored = score_predictions(result.samples, result.ablation.predictions, run_config)
    return build_metrics_table(scored, run_config)


def plot_lookahead_comparison(comparison: pd.DataFrame) -> None:
    """
    Plot the Sharpe ratio of the flow models under the clean and the leaky clock.

    :param comparison: Metrics indexed by (run label, model).
    :return: None.
    """
    sharpe = comparison["Net-of-Spread Sharpe"].unstack(level=0)[list(LEAK_RUN_LABELS.values())]
    figure, axis = plt.subplots()
    sharpe.plot.bar(ax=axis, color=["tab:blue", "tab:red"], rot=0)
    axis.set_xlabel("")
    axis.set_ylabel("Net-of-Spread Sharpe (annualised)")
    axis.set_title("Lookahead bias demo: Sharpe under the clean and the leaky TRACE clock")
    plt.show()
