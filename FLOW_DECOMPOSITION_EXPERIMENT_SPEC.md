# Addendum: clustered trade flow experiment

## 1. Purpose and scope

Test whether the *context* of ETF and constituent-bond trades improves prediction of a tradable closing of the gap between two corporate-bond ETFs. The context idea comes from Nicolas Petit, Mihai Cucuringu, and Álvaro Cartea, “Data-Driven Trade Flow Decomposition for Exchange-Traded Funds and their Constituents,” ICAIF 2025, DOI: 10.1145/3768292.3770434.

This addendum defines two linked experiments:

1. **Prediction:** Add cluster-specific flow to the existing ETF-pair model and test whether it improves out-of-sample, net-of-cost returns.
2. **Mechanism:** Test whether cluster-specific flow distinguishes ETF-price convergence from apparent gap closure caused by delayed bond valuation.

The separate [liquid-ETF anchor addendum](ANCHOR_ADJUSTED_PREMIUM_EXPERIMENT_SPEC.md) tests a premium adjustment as a baseline feature. Evaluate it separately before combining it with cluster-specific flow.

This is an adaptation of the paper, not a replication. The paper studies SPY, constituent equities, and daily factor portfolios. This repository studies bond ETFs, delayed TRACE reports, and ETF-pair trades at several holding horizons. The paper's Sharpe ratios are not target values for this experiment.

The existing production technical specification controls TRACE cleaning, public timestamps, live-NAV construction, duration hedging, execution, and the four baseline models. This addendum controls only the new trade-context experiment. Where the current synthetic demo differs from the production specification, record the difference and wire the real data before drawing an empirical conclusion.

## 2. Decisions to freeze before reading test outcomes

Record these in a versioned run manifest. Do not choose them from test performance:

| Item | Primary setting |
| --- | --- |
| ETF pair | One predeclared primary pair A/B; report other pairs separately and identify them as secondary |
| Decision grid | One minute, 09:45–15:45 US/Eastern |
| Candidate event | Absolute relative premium at least 8 basis points, with a complete outcome for the horizon being tested |
| Trade horizons | 15 minutes, 60 minutes, and the same-day 15:45 US/Eastern session end; equal-status tests |
| Cluster input | Eight **past-only** trade-context features; see Section 4 |
| Trade-context window | 60 seconds before each public event |
| Number of clusters | Two |
| History for percentile ranks | Prior 90 completed trading sessions, matched by time-of-day bucket |
| Cluster fitting history | Prior 14 completed trading sessions; refit before each session |
| Flow decay half-lives | Existing 30 seconds, 5 minutes, and 30 minutes |
| Validation geometry | Production specification: 120 train days, one-day embargo, 20 validation days, one-day embargo, 20 test days; advance 20 days |
| Main economic comparison | Model 4 minus Model 3 in paired mean daily net return on capital, measured separately at every horizon |

Reserve 90 earlier sessions to warm up the historical ranks before the first 120-day model-training window. Thus at least 252 completed trading sessions are needed for one full primary fold. Stop with an explicit insufficient-history result if this condition is not met. The demo's 40 synthetic days cannot run the primary real-data protocol.

The 15-minute horizon is the demo's current default, not the primary empirical horizon. For 15 minutes, the last eligible decision is 15:30. For 60 minutes, it is 14:45. For the session-end target, exit at the final executable quote at or before 15:45, no more than 60 seconds old; require at least 15 minutes between entry and that actual exit. Call this target **session-end** in reports. It is the liquid-session EOD proxy, not an assumed execution at the official 16:00 close. If an actual closing-auction execution model is available, test it separately and name its costs.

For each horizon, calculate its own duration-hedged pair-return label, live cost-clearing label, eligible decision set, overlapping-position weights, and same-day price/NAV decomposition. Fit a separate supervised model per horizon. Use identical candidates and execution rules across models **within** a horizon. Report each horizon separately; do not pool returns or choose the best horizon using test outcomes. Also show a common-sample view using only decisions eligible for all three horizons, so differences in entry times are visible. A one-day embargo remains sufficient because every target exits within its own session.

For the **whole repository**, the primary question is whether public decayed flow adds value beyond valuation and market state at any prespecified horizon. At each horizon `h`, define `delta_h` as Model 3 minus Model 1 in mean daily net return on the same held-out days. The joint null is `delta_h <= 0` for all three horizons; the alternative is `delta_h > 0` for at least one. Report every estimate and 95% interval, with Holm-adjusted one-sided p-values across the three horizons. Compare Model 3 with Model 2 separately to ask whether exponential decay improves on simple volume bars. The cluster-specific Model 4 versus Model 3 test in this addendum is a distinct, secondary family of three horizon tests.

Report 10-second and 300-second context windows, and three- and four-cluster fits, as named sensitivity analyses. Do not select the best of these on the test set.

## 3. Real-data contract and baseline gate

Build a read-only adapter from the user's data stores to the **five** canonical input tables in the production specification: `etf_taq`, `trace_prints`, `etf_pcf_nav`, `bond_ref_marks`, and `market_state`. The current `run_demo_pipeline(etf, trace, market, config)` takes **three prepared tables**; it is not a five-table production adapter. Do not silently feed raw tables into it.

The run manifest must contain the source paths or dataset identifiers, date range, ETF symbols, time zone, units, data revision or snapshot, pair selection, and mapping from source columns to canonical columns. Do not hard-code a location for the user's data in the experiment code. Preserve CUSIP, per-day ETF basket membership, and any available basket weights. For each date, derive separate `in_pcf_A` and `in_pcf_B` flags and their union. Use the prior published basket for any intraday feature; a later basket revision is unavailable until published.

If the user has a ready-made relative-premium series, add an explicit `premium_observations` adapter with `event_ts`, `available_ts`, pair, value in basis points, and calculation method. Only an observation whose `available_ts` is at or before the decision may be used as a feature. Set one source as the **decision premium** in the manifest; it controls candidate selection and the direction of the duration-hedged trade. Compare it with a reconstruction from ETF prices and live NAVs, but do not swap sources after seeing model results. A series with no defensible availability time is an audit input, not a live feature.

Before clustering, reproduce Models 0–3 on the real dataset at **each** horizon, with the same horizon-specific candidate times, target, folds, and execution assumptions used later by Model 4. Save these baseline results. A difference in candidate set or target between models within a horizon invalidates that paired comparison.

Data checks must reject impossible timestamps, negative TRACE reporting lags, nonpositive prices, crossed ETF quotes, missing pair identifiers, and unavailable basket membership. Apply the production TRACE cancellation/correction and capped-notional rules. Report the share of trades with usable aggressor direction, the share of bond prints available within 1, 5, and 15 minutes, and the number of candidate events per day **at each horizon**. Do not invent trade direction for records where it cannot be established; keep them in the baseline where permitted, but exclude them from sign-based clustering and report that exclusion.

## 4. Public-information trade-context labels

Define each event's **availability time** as its ETF exchange/SIP timestamp or its TRACE dissemination timestamp. TRACE execution time may be used after dissemination to audit reporting delay. It must not drive features, trade context, cluster assignment, or a decision. Only trades in the union of the two prior published ETF baskets enter the constituent side of clustering. Non-basket peer bonds retain their existing aggregate flow channel.

For each ETF or basket-bond trade at public time `t`, count other public trades in `(t - 60 seconds, t)`. Give each trade a stable event identifier from the source record ID or a deterministic combination of its source fields and duplicate-row number. Split the neighbours by:

- ETF versus basket bond;
- same versus opposite aggressor direction relative to the central trade; and
- trade count versus total traded notional.

These choices give **eight** features per central trade. Exclude the central trade itself. Use the full public event stream, including ETF A and ETF B, when constructing its context. Keep the central instrument, side, CUSIP, and ETF basket flags as identifiers; they are not clustering inputs. Record the exact neighbour boundaries and treatment of simultaneous timestamps.

The paper uses 16 features because it also counts trades *after* the central trade. Those eight future-side features are prohibited in the primary intraday signal. A separate delayed 16-feature analysis may classify a trade only at `t + window`, after all required public events have arrived. Its prediction target must start at that delayed decision time. It must not be compared with the past-only version at an earlier entry price.

Before each session, build a percentile-rank lookup for each context feature from the previous 90 completed sessions in the same 65-minute time-of-day bucket. Use that day's frozen lookup both to rank the prior 14 days of events for cluster fitting and to rank new events as they arrive. Use separate reference distributions for ETF A, ETF B, and basket bonds; pool bond CUSIPs because single bonds can trade too rarely for stable per-CUSIP ranks. Store the reference count for every rank. If a bucket has fewer than 100 historical central trades in its group, mark that event's ranks unavailable and omit the event from cluster-specific flow. Keep it in aggregate flow. Keep the decision minute in every model's candidate set and report the share of public signed flow that could not be classified.

Before each session, fit principal component analysis (PCA) and two-cluster `MiniBatchKMeans` on rank-normalized events from the previous 14 completed sessions. On the first fit of a walk-forward fold, choose the fewest principal components explaining at least 90% of historical variance; keep that component count fixed throughout the fold so daily cluster centers can be compared. Freeze that day's transform and cluster centers before the market opens. Align principal-component signs and cluster labels with the preceding day by maximum component similarity and minimum total centroid distance. Fix random seeds and record explained variance, cluster centers, population shares, and day-to-day label stability. Do not interpret cluster 1 or 2 as a specific trading behaviour until its observed composition is described.

Daily refitting may use earlier test-day **events**, since they were public before the next session. It may not use their outcome labels, future events, or any observation from the session being classified. The supervised prediction model remains frozen throughout each test fold.

## 5. Experiment A: incremental prediction

Preserve the existing marked flow calculation. Split only ETF A, ETF B, and PCF-core buy/sell channels by the two learned clusters. Keep non-PCF peer buy/sell channels unsplit. Apply the same existing trade weights and the same three exponential half-lives to every split channel. Retain the original aggregate flow states. This makes it possible to ask whether context adds information beyond total flow, rather than conflating a new cluster definition with a change in event weights or decay rates.

At every decision minute, derive cluster-specific buy/sell activity, normalized imbalance, ETF A-minus-B flow divergence, and interactions with the signed relative premium. Feed these through a new feature block. Build four comparisons on identical samples and walk-forward folds:

| Model | Inputs | Question |
| --- | --- | --- |
| Model 2 | Current fixed-window ETF/TRACE bars | Does any flow help? |
| Model 3 | Current aggregate decayed flow | Does decay help beyond bars? |
| Model 4 | Model 3 plus cluster-specific decayed flow | Does trade context add information? |
| Random-label control | Model 3 plus the same number of cluster columns, using event labels assigned by a fixed hash and pre-training cluster frequencies | Is a gain explained merely by more columns? |

Fit the cluster pipeline without return labels. Fit supervised models separately for each horizon on training days, use validation days for early stopping, and score each test day once per horizon. For the random-label control, assign each public event to one of the two labels at its arrival using a fixed hash of its immutable event identifier and a seed; use label frequencies estimated separately for each existing trade channel from the 14 completed sessions **before the first training day** of that fold. Freeze those frequencies for the fold. Apply the same rule in training, validation, and test, without reading later events. This control is a diagnostic, not a candidate to promote. Keep all trade thresholds, LightGBM settings, cost assumptions, and candidates fixed across models within a horizon. Each prediction target is the gross duration-hedged pair return to that horizon's exit; its classification target is whether that return exceeds live round-trip spread cost.

At each horizon, the main economic measure is the **paired daily net return on capital** for Model 4 minus Model 3. A decision with no trade contributes zero. Execute the pair at available bid/ask quotes. Allow at most one open pair position per strategy and horizon; ignore new entry signals until that position exits. Apply the same sizing and overlap rule to every model within a horizon. Report trade count, mean net basis points per trade, hit rate, turnover, and daily Sharpe as supporting measures. If executable quotes or borrow and other material costs are absent, report a midpoint-plus-cost proxy under that name and do not call it executable PnL.

Also report out-of-sample return error and classification calibration separately at every horizon. Compute a 95% interval for each paired mean daily-return difference by resampling five-day blocks of test days, with 2,000 fixed-seed bootstrap repetitions. Test the three Model 4 versus Model 3 horizons as one prespecified secondary family; report Holm-adjusted one-sided p-values for a positive difference. A positive point estimate alone is not evidence of an improvement. Report results for each predeclared ETF pair and market regime; do not pool pairs into one headline without a prespecified pooling rule.

## 6. Experiment B: price convergence versus valuation catch-up

Keep the same public-time cluster labels and each horizon's candidate events. Also calculate a distinct **audit premium** from ETF midpoint prices and published, stale NAVs: `10,000 × [log(price_A / stale_nav_A) - log(price_B / stale_nav_B)]`. Record whether its sign agrees with the decision premium. For each horizon, calculate price and NAV components from the decision time to that horizon's exit with the formulas in `decompose_gap_closure`, but orient them with the **decision** premium's sign:

- `etf_part_bps`: sign-aligned change in the **unhedged** ETF A-minus-B log price gap;
- `nav_part_bps`: sign-aligned change in the ETF A-minus-B log **stale-NAV** gap; and
- `target_bps`: the existing **duration-hedged** ETF-pair return.

Use future prices and NAVs only to make outcome labels. Do not put them in decision features. The price and stale-NAV parts add up to the change in the **audit** log gap, oriented by the decision premium. If the decision premium uses a live NAV estimate or a supplied series, this sum need not equal the change in that decision premium. Do not substitute `etf_part_bps` for `target_bps`: one is an unhedged gap-decomposition component and the other is the trade's hedged return.

First, report each cluster's pre-decision share of signed ETF and basket-bond flow. On test days, compare the later distributions of `etf_part_bps` and `nav_part_bps` across these pre-decision flow states. This is a descriptive mechanism check, not proof that a cluster represents authorized-participant activity.

Second, fit two auxiliary regressions on the same training and validation folds: one for `etf_part_bps` and one for `nav_part_bps`. Compare a base specification using valuation, market state, and aggregate flow with a specification adding cluster-specific flow. Report paired test-day prediction error and calibration for both outcomes.

As a prespecified trading check at **each horizon**, apply one gate to Model 4: enter only when its predicted hedged return exceeds live round-trip cost **and** the auxiliary forecasts show positive ETF-price convergence greater than predicted NAV catch-up. Compare gated and ungated Model 4 on the same test days, with abstentions worth zero. Report changes in daily net return, trade count, and the proportion of selected events whose realised closure came mainly from ETF prices. Treat this gate as a secondary result; do not tune its thresholds on test data.

## 7. Leakage tests and reporting

The implementation is complete only when these checks pass:

1. **Public-time replay:** Rebuild features at sampled decision times using only records whose availability time is at or before that decision. Results must match the full-run feature rows exactly.
2. **Future perturbation:** Change or delete ETF and TRACE records strictly after a cutoff. All feature rows and cluster assignments at or before the cutoff must remain unchanged.
3. **Publication delay:** Move a TRACE dissemination time later while keeping its execution time fixed. The print must disappear from every earlier context and flow state.
4. **Cluster-fit boundary:** Changing any event from today's future or a later day must not change today's pre-open PCA, cluster centers, or earlier labels.
5. **Fold separation:** No 15-minute, 60-minute, or session-end outcome crosses into a validation or test window; enforce the production one-day embargo at both boundaries. Calculate overlap weights from each horizon's actual entry-to-exit intervals.
6. **Decomposition check:** Verify the price and stale-NAV terms reconcile with the audit log-gap change to numerical tolerance, using the decision premium's sign. Keep the duration-hedged return and decision premium as separate quantities.
7. **Repeatability:** The same data snapshot, configuration, and seed produce the same cluster labels, candidate set, and test predictions.

Save the run manifest, data-quality report, per-fold candidate counts, fitted cluster descriptions, model predictions, paired daily-return series, bootstrap intervals, sensitivity results, and leakage-test results. State explicitly whether the finding concerns a tradable ETF-price move, valuation catch-up, or both. A negative or inconclusive result is a valid experiment outcome.

## 8. Suggested code boundaries

- Add a real-data adapter and availability-time checks before changing the modeling code. Keep the raw source mappings outside the synthetic generator.
- Put trade-context construction, historical ranks, PCA, cluster fitting, and label alignment in a new module, for example `hawkes_etf_demo/trade_context.py`.
- Extend `flow_mapper.py` with cluster-specific states while retaining its current aggregate states.
- Extend `features.py` with a named cluster-flow feature block and horizon-specific pair-return, price-component, and NAV-component labels. The current single `horizon_sec` setting covers fixed horizons only; session-end needs a variable exit time within each day.
- Extend `models.py` with Model 4 and the random-label control. Keep the original four models intact for comparison.
- Extend `evaluation.py` with paired daily results and the mechanism gate.
- Use the notebook for explanation and plots; make the repeatable experiment callable from Python and save machine-readable outputs.

Do not fit a new Hawkes process for this experiment. The repository's “Hawkes” states are fixed exponential filters. The new variable is **which public trades enter each filter**.
