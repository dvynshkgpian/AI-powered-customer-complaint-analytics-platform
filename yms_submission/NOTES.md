# NOTES: will a Nifty-50 stock leave its ±2% band today?

## TL;DR
A **structural volatility model** with one decision threshold, not a black-box classifier. Options give
each stock's expected 1-day standard deviation. Four adjustments correct it, each with a market rationale,
and the reflection principle turns it into "probability the price path touches ±2%". Realised outcomes
are **rebuilt from the info files on every run**, so the regime terms keep learning through the test period.

| Run | Precision | Recall | Score |
|---|---|---|---|
| Random-day 5-fold CV on train (threshold picked inside each fold), 3 seeds | 0.708 | 0.289 | 0.721 |
| Blocked-time 5-fold CV on train (stress test) | 0.671 | 0.277 | 0.704 |
| Practice evaluator on train dates (30% of those files have VIX blanked, so recall looks low) | 0.722 | 0.211 | 0.671 |
| **Official test run (run once, after the model was frozen)** | **0.753** | **0.156** | **0.620**, PASS |

## What the data says (and why most first models fail here)
1. **About 20% of the label variance is a shared daily shock.** The share of stocks that move ranges from 8% to 94% of
   the 50 on a given day. Breadth is persistent (lag-1 corr 0.59). Errors within one day are correlated, so
   with 41 test days the precision estimate is much noisier than 2,050 rows suggest.
2. **The regime drifts strongly.** 67% of rows moved in March and 18% in August. A fixed probability threshold from a
   classifier trained on the volatile months is overconfident on calm days, which is why the template drops
   from 62.7% to 53.3% precision.
3. **AUC is the wrong yardstick.** The metric rewards only the top tail. LightGBM and "logistic with all 26 features"
   had better AUC than the structural model but worse precision at the 65–72% level out of sample.
   A one-parameter model that is right in the tail beats a rich model that is right on average.

## Model
```
sigma_eff = (vix / 100 / sqrt(252))                       option-implied 1-day sd
          * exp(0.75 * mkt_lr)                              market realised/implied log-ratio, EWMA (half-life 5 sessions)
          * exp(0.50 * stk_lr_dev)                          this stock's habitual realised/implied ratio (EWMA, hl 20) minus the day's median
          * sqrt(1 + 0.2 * (calendar_days_since_last_session - 1))   weekend/holiday news accumulates
          * exp(-0.10 * is_tuesday)                         weekly-expiry gamma pinning
p = 4 * Phi(-0.02 / sigma_eff)                              reflection principle, both band edges
flag  <=>  log(sigma_eff) > -3.651                          (sigma_eff > 2.60%), chosen for 72% train precision
```
`p` is monotone in `sigma_eff`, so the decision is a single threshold. `p` itself overstates probabilities:
at the threshold it reads 0.88, while the realised hit rate is about 0.72.

### The less obvious parts
* **Rebuilding labels online.** Day Z's info file holds day Z-1's high, low and close, and day Z-1's file holds its
  previous close. So `max_move(Z-1)` is known at Z's open. This matches the official labels on 98% of rows;
  the exceptions are two dates with a calendar gap in the source data. During grading every earlier date is visible,
  test dates included, so `mkt_lr` and `stk_lr` stay current as the test period runs. This is the same thing a live
  desk does: yesterday's outcome is public before today's open. The training labels are also embedded
  (`model_params.json`, used only for dates before D) to cover gaps.
* **Variance-risk-premium regime term.** Implied vol is a forecast, and the market's realised/implied ratio drifts:
  options were cheap in March (realised was 1.48× implied) and rich in August (0.89×). Learning this ratio online
  is what lets one absolute threshold survive the regime change.
* **Per-stock realisation habit.** Some names (SHRIRAMFIN, INDIGO, ETERNAL) consistently realise more than their
  options imply, others less. This uses the stock's ratio relative to the day's median, so it doesn't double-count the market term.
* **Weekend/holiday variance.** Implied vol is quoted per trading day, but news arrives every calendar day.
  After a 2-day gap 56.5% of stocks moved; after a 1-day gap, 39.7%.
* **Expiry pinning.** Nifty weekly options expire on Tuesdays (since Sep 2025). Dealers hedging their gamma pin prices
  near strikes. Tuesdays moved 36.9% vs 44.1% on other days, and monthly stock-expiry Tuesdays 33%. The term was
  tuned as a sigma multiplier and is flat between -0.05 and -0.15. A monthly-expiry term looked good but rests on about 7 days, so it was left out.
* **Choosing the threshold under a pass/fail bar.** score² is an F-beta with beta² = 1/3. Without the bar, the
  best threshold would accept precision near 0.55. With a hard 0.60 bar and day-clustered noise, the real goal is to
  maximise expected score × P(pass). A bootstrap that resamples whole days in 41-day draws showed that a
  70–72% training-precision target gives about a 91–94% pass chance (vs 82% at 66%) for nearly the same expected
  score. I picked 72% because blocked-time CV showed a larger train-to-holdout precision drop.

## How it was tuned (training dates only)
* Masked training files (previous day is a test day) were left out of fitting. Their test-derived values were never recovered.
* Structural parameters: grid search on training rows, keeping the centre of a flat plateau rather than the peak
  (`research/structgrid.py`).
* Model and threshold choice: random-day 5-fold CV, matching the README's "test dates drawn at random from the
  same period", over 3 seeds, plus blocked-time CV as a stress test. The threshold is picked inside each fold
  (`research/decide.py`).
* `research/finalize.py` sets the final threshold on all training rows. The official test command was run **once**,
  after the files were frozen. Nothing was changed after it.

## Tried and rejected (negative results)
| Idea | Result |
|---|---|
| Logistic regression with 26 features (term structure, IV jumps, turnover, close location, breadth…) | Better AUC (0.705–0.716), worse precision in the tail out of sample, so rejected |
| Structural model + 8 extra features in a logistic | P 0.677 / S 0.726 vs 0.691 / 0.732 for the structural model alone (same CV, 70% target) |
| LightGBM | Overfits the regime; tail precision collapses in CV |
| Regression on log(max move), then Phi | About the same as logistic; not adopted |
| Per-day cap on flags (diversify across days) | Lower expected score: the signal is concentrated on volatile days |
| Daily threshold controller that re-picks the threshold on recent outcomes | Noisier, no better |
| Yesterday's market range / implied vol as a clustering term | No gain once the regime EWMA is in |
| Day-level shock model (5 day features, leave-one-day-out) | R² < 0.10: the daily shock can't be predicted from these files |

## The honest test result, and what would move it
Precision held up (0.753 vs a 0.60 bar). Recall fell to 0.156, so the score is 0.620, below CV's ~0.72.
The test days are calmer, so fewer stock-days clear an absolute 2.6% sigma.
I did **not** re-tune after seeing it; the rules forbid that, and the precision margin on one 41-day draw is luck as much as signal.

The ceiling is the daily market shock. In `research/bounds.py`, knowing it exactly would lift the train score
from 0.73 to 0.82, and even a signal correlated 0.5 with it would give about 0.76. That signal exists before 09:15:
**GIFT Nifty at 09:00 vs Nifty's previous close, the US session return, and Asia's first hour.**
`prepare_user_historical_info.py --overnight file.csv` is the hook for it. It isn't used now because the build
environment could not reach a market-data source to validate it without look-ahead.

## Files
`predict.py` (entry point) · `features.py` (causal features, label rebuilding, structural sigma) ·
`model.py` (numpy logistic, research only) · `model_params.json` (calendar, structural params, threshold, train outcomes) ·
`prepare_user_historical_info.py` → `user_historical_info.csv` · `research/` (all experiments) · `requirements.txt`.
