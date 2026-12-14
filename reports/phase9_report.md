# Phase 9 Report — Presentation Charts

**Status:** ✅ Done · **Date:** 2026-11-29 · **Code:** `src/phase9_presentation_charts.py` · **Charts:** `results/fig1_…png` to `results/fig8_…png`

## Goal
Draw the most important charts for the presentation from saved outputs, with one consistent style. No model is trained in this phase. Exploratory charts (1–3) use the **train set only**; the test results (6–8) come from the Phase 7 predictions, so the test set is not used for anything new.

## The charts
| # | File | What it shows | Data |
|---|---|---|---|
| 1 | `fig1_delay_distribution.png` | Arrival delay is right-skewed: median −5 min, a long tail of large delays | Train |
| 2 | `fig2_correlation_matrix.png` | Pearson correlation of the numeric features (below) | Train |
| 3 | `fig3_late_by_month.png` | Share of flights more than 15 min late per month | Train |
| 4 | `fig4_regression_comparison.png` | Validation MAE of all regression models against the baseline, and test MAE | Phase 5, 6b, 7 reports |
| 5 | `fig5_feature_importance.png` | Share of gain per feature, version B models | Phase 6b models (trained on train) |
| 6 | `fig6_confusion_matrix.png` | Test confusion matrix of the final classifier, threshold 0.17 | Phase 7 predictions |
| 7 | `fig7_roc_curve.png` | Test ROC curves of B and A, with the 0.17 threshold marked | Phase 7 predictions |
| 8 | `fig8_risk_levels.png` | Mean predicted probability vs. real delay rate per risk level | Phase 7 predictions |

Style: one blue for the main data, orange for the baseline and reference lines, grey for models worse than the baseline, a blue–grey–red scale for correlations. Values are written on the bars, so the charts can be read without the axis.

## Correlation matrix (train, Pearson)
Correlation with `ARRIVAL_DELAY`:

| Feature | r |
|---|---|
| `DEP_MIN` (departure time) | **0.099** |
| `ARR_MIN` (arrival time) | 0.087 |
| `MONTH` | −0.043 |
| `SCHEDULED_TIME` | −0.033 |
| `DISTANCE` | −0.028 |
| `DAY_OF_WEEK` | −0.018 |
| `DAYS_TO_HOLIDAY` | −0.010 |
| `ORIGIN_HOUR_FLIGHTS` | 0.008 |
| `DEST_HOUR_FLIGHTS` | −0.002 |

Other notable pairs: `SCHEDULED_TIME`–`DISTANCE` **0.984**, `DEP_MIN`–`ARR_MIN` 0.705, `ORIGIN_HOUR_FLIGHTS`–`DEST_HOUR_FLIGHTS` −0.318, `MONTH`–`DAYS_TO_HOLIDAY` −0.279.

- **No numeric feature has a correlation above 0.10 with the delay.** The strongest is the departure time (later flights are later).
- **Scheduled time and distance carry almost the same information** (0.984), which explains why `DISTANCE` has a very small importance in the models.
- **Limit of this chart:** the most important inputs of the model (airline, airports, route) are categories and cannot be in a correlation matrix, and Pearson correlation only measures straight-line relationships. A weak correlation does not mean the feature is useless; it does mean that a large improvement from pre-departure information should not be expected.

## Delayed share by month (train)
| Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 21.5 | **23.8** | 20.0 | 16.7 | 16.5 | 22.3 | 19.7 | 16.9 | 12.8 | **12.6** | 14.5 | 21.0 |

Average 18.2%. Winter and early summer are the hardest months; September–October, the validation months of the first month-based split, are the easiest (Phase 3).

## Risk level check (test, final model B)
| Risk | Flights | Share | Mean predicted probability | Really delayed |
|---|---|---|---|---|
| Low (< 0.17) | 501,147 | 61.2% | 9.4% | 11.3% |
| Medium (0.17–0.30) | 205,809 | 25.1% | 22.5% | 21.6% |
| High (≥ 0.30) | 112,227 | 13.7% | 40.7% | 35.4% |

The same numbers as Phase 8 (`results/phase8_risk_levels.csv`), recomputed here for chart 8.

## Outputs
| File | Location |
|---|---|
| `src/phase9_presentation_charts.py` | GitHub |
| `results/fig1_delay_distribution.png` … `results/fig8_risk_levels.png` | GitHub |
| `results/phase9_correlation_matrix.csv`, `results/phase9_risk_levels_check.csv` | GitHub |
