# Addendum: liquid-ETF anchor for relative premiums

## Question and boundary

Test whether the most liquid comparable ETF provides a useful reference for shared premium or discount pressure across an ETF complex. The proposed adjustment projects each ETF's **premium** onto the anchor's premium, then takes the difference between the two residuals. It does not project raw price levels. Raw prices include movements in the underlying bond portfolios that the premium calculation is intended to remove.

This is a **signal and baseline experiment**. Keep the original A/B duration-hedged trade, trade direction, return labels, execution costs, and candidate times. Do not add the anchor as a traded third leg. A three-leg hedge would require return-based hedge ratios, another cost model, and new outcome labels. Bond ETF prices may also update ahead of bond NAV marks, so compare the ETF-price versus NAV-catch-up outcomes of trades selected by the raw and anchor-aware models. This audit concerns the **A/B trade outcome**; the adjusted gap is not itself a traded or directly decomposable A/B return. See the [BIS analysis of bond ETF arbitrage](https://www.bis.org/publications/anatomy-bond-etf-arbitrage) for this market-structure motivation.

This addendum uses the real-data contract and the three prespecified horizons in [FLOW_DECOMPOSITION_EXPERIMENT_SPEC.md](FLOW_DECOMPOSITION_EXPERIMENT_SPEC.md). The current notebook is a 15-minute synthetic demonstration. It does not yet fit anchor projections or run all three horizons.

## 1. Freeze the anchor and premium inputs

The run manifest must name the ETF pair A/B and a **predeclared comparable universe** of ETFs. Define comparability by credit segment, investment-grade versus high-yield status, and a duration range before inspecting strategy returns. Select the anchor `L` from that universe using only the 90 completed trading sessions before the first model-training day: highest median daily dollar trading volume, breaking a tie with the narrowest median quoted bid-ask spread. Freeze `L` for the full experiment. Report its volume, spread, duration, and relationship to A and B. If `L` is A or B, keep it; its own projection residual is zero by definition.

At each decision minute, require a point-in-time premium for **each of A, B, and L**. Use the same premium definition and NAV method for all three. The preferred real-data input is the production live-NAV premium. A ready-made premium series is usable only if it supplies the three individual ETF premiums with defensible publication times; an A-minus-B series alone cannot identify both ETF projections. Convert all three premiums to basis points with one sign convention, positive for price above NAV.

Align premiums to the one-minute decision grid using only observations available by that minute. Require ETF quotes no more than 60 seconds old. Do not carry a quote or NAV estimate across the session boundary. Record the share of ordinary Model 1 candidates for which all three premiums are available. Use that **same matched candidate set** for every raw-versus-anchor model comparison, and report excluded candidates separately.

## 2. Estimate the projection before each trading day

For each ETF `i` in `{A, B}`, fit this least-squares relation on matched minute observations from the previous **60 completed trading sessions**:

`premium_i(t) = alpha_i + loading_i × premium_L(t) + residual_i(t)`.

Use only data public by the end of the prior session. Give each trading day equal total weight so a day with more complete quotes does not dominate the fit. Require at least 40 distinct days, 5,000 matched minutes, and nonzero historical variance in `premium_L`. If the fit fails these fixed coverage rules, mark that day unavailable for the matched anchor comparison. Never fill an unavailable loading with a value chosen from future data. When `i = L`, set `alpha_i = 0`, `loading_i = 1`, and `residual_i = 0` rather than fitting a self-regression.

For today's decision time, use the **frozen pre-open** coefficients. Compute:

`adjusted_gap_AB(t) = residual_A(t) - residual_B(t)`

`= raw_premium_AB(t) - (alpha_A - alpha_B) - (loading_A - loading_B) × premium_L(t)`.

Here `raw_premium_AB = premium_A - premium_B`. This constructed gap may differ from a supplied **decision premium**. Keep the manifest's decision premium as the existing Model 1 input, candidate selector, and A/B trade-direction rule; report its disagreement with the constructed gap. If A and B have the same anchor loading, the live anchor term cancels. This is an informative result, not a failed implementation. Save the daily coefficients, fit sample counts, residual distributions, and fraction of times the adjusted and raw gaps disagree in sign.

The 60-session fit is the primary setting. Report 20- and 120-session fits as named sensitivity analyses if enough prior data exist. Do not choose a fitting window from held-out return results.

## 3. Compare model inputs without changing the trade

At each of the 15-minute, 60-minute, and session-end horizons, run these variants on identical matched candidates and identical forward-moving folds:

| Variant | Inputs beyond ordinary Model 1 | Question |
| --- | --- | --- |
| `M1_raw` | None | Existing valuation and market-state baseline |
| `M1_anchor` | Anchor premium `premium_L` | Does the shared ETF-complex state help? |
| `M1_projected` | `premium_L` and `adjusted_gap_AB` | Does the rolling projection provide a useful representation beyond the anchor level? |

Keep the original decision premium and its existing dynamics in all three variants. The adjusted gap is **an additional feature**, not a replacement for the rule that selects a wide gap or determines the A/B trade direction. Because `adjusted_gap_AB` is constructed from the individual premiums, anchor premium, and fitted daily coefficients, treat a gain from `M1_projected` as evidence for a useful **representation of historical relationships**, not a new independent price observation.

Next, give `premium_L` and `adjusted_gap_AB` to Models 2 and 3 as the **same** extra inputs. Compare the anchor-aware Model 3 with the anchor-aware Model 1. This tests whether public trade flow still adds value after the shared ETF-complex state is included. Keep the original raw Model 1 versus raw Model 3 comparison as the whole-repository primary test. Do not use the anchor adjustment to select a preferred horizon after observing test returns.

For every variant, fit a separate supervised model per horizon. Keep targets, cost assumptions, early stopping, embargoes, position sizing, and the one-open-pair-position rule from the flow-decomposition experiment spec. The anchor ETF is observed, not traded. Do not apply its bid-ask cost to the A/B pair or call `adjusted_gap_AB` a directly tradable return.

## 4. Evidence and acceptance checks

For each horizon, report the paired difference in mean daily net return between `M1_projected` and `M1_raw`. This is the prespecified anchor comparison. Also report `M1_projected` versus `M1_anchor` as a diagnostic of whether the fitted adjustment helps beyond the anchor premium itself. Report test-day return error, trade count, mean net basis points per trade, and price-versus-NAV closure. Use the same five-day block bootstrap and 2,000 fixed-seed repetitions as the flow-decomposition experiment. The three `M1_projected` versus `M1_raw` horizon tests form one **secondary** family; report Holm-adjusted one-sided p-values for them. Show all estimates even if none are positive.

The implementation must pass these point-in-time checks:

1. Changing any premium or quote after decision time `t` leaves the anchor-adjusted features at `t` unchanged.
2. Changing today's data leaves today's pre-open anchor choice and projection coefficients unchanged.
3. Moving an anchor quote's availability time later removes it from every earlier decision.
4. If both ETF loadings are equal, the live anchor term cancels from the adjusted A-minus-B gap to numerical tolerance.
5. If the anchor equals A or B, its self-residual is exactly zero and the other residual is calculated normally.
6. Raw and anchor-aware variants use the same matched candidates, horizon-specific targets, folds, and execution prices.

Save the anchor-selection audit, daily projection coefficients, feature-coverage report, model predictions, paired daily-return series, uncertainty intervals, price/NAV decomposition, and all failed-fit days. Keep this experiment separate from the cluster-specific trade-flow test until each has been evaluated on its own.

## 5. Code boundaries

- Add the individual anchor premium and its publication time to the real-data adapter. Keep the user's ready-made pair series as the decision premium only if its point-in-time meaning is established.
- Add an anchor-projection module that selects the frozen anchor, fits daily historical coefficients, and returns causal `premium_L` and `adjusted_gap_AB` features.
- Register these features and the three model variants in `features.py` and `models.py`. Reuse the same horizon-specific target builder for every variant.
- Add raw-versus-anchor paired reports in `evaluation.py`. Reuse the existing public-time perturbation checks.
