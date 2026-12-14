# Phase 6c Report — CatBoost (validation only)

**Status:** ✅ Done · **Date:** 2026-11-29 · **Code:** `src/phase6c_catboost.py` · **Results:** [`results/phase6c_catboost_results.csv`](../results/phase6c_catboost_results.csv)

## Goal
Check whether **CatBoost**, a gradient boosting library with its own way of handling categorical columns, beats the final LightGBM models. This phase was added after the final test (Phase 7), so the test set was **not** used: the comparison is on validation only, with the same train / validation split and the same version B features (14 columns) as LightGBM.

## Decision rule, written before any result
> CatBoost replaces LightGBM as the final model only if, on validation, it is better than LightGBM version B by **at least 0.10 min MAE (≤ 17.777)** and **at least 0.005 ROC-AUC (≥ 0.6848)**. Otherwise LightGBM stays final and CatBoost is reported as a comparison.

The rule is written at the top of the notebook. Because the test set had already been used once, a new candidate must win clearly on validation; choosing it after looking at the test would turn the test into a selection tool.

## Why CatBoost is interesting here
- **Ordered target statistics:** CatBoost turns each category (route, airport, airline) into numbers using the target, but every flight is encoded only with flights that come **before** it in a random order. A flight's own delay never enters its own encoding. This is exactly the leak that made version C (target encoding) unfair in Phase 6b, so this phase is also the **fair test of target encoding**.
- It supports the same objectives as LightGBM: `MAE` (aims at the median) and `Logloss` (cross entropy).

## Setup
| | Value |
|---|---|
| Data | Train 4,040,848 flights, validation 853,977 flights (Phase 3 split) |
| Features | Version B, 14 columns; the 5 categorical columns as text |
| Settings | 1,000 trees, learning rate 0.1, depth 8 (symmetric trees, up to 256 leaves), seed 42 |
| Hardware | CPU (see below) |
| Validation during training | Only **watched** (`eval_set`), never used to stop training (`use_best_model=False`), so the comparison with LightGBM's fixed number of trees is fair |

**CPU, not GPU:** a 100-tree timing test took 152.9 s on CPU (validation MAE 18.228) and 17.8 s on GPU, but on GPU the MAE model learned much more slowly (validation MAE 18.649). The most likely reason is that CatBoost computes MAE leaf values exactly (as a median) on CPU but only with small gradient steps on GPU. All real runs were therefore made on CPU.

Only **one setting** was tried for each task; no larger search was made because of the training time (about 70 minutes per model).

## Results (validation)
| Task | Metric | LightGBM B (final) | CatBoost | Rule | Met? |
|---|---|---|---|---|---|
| Regression | MAE | **17.877** | 18.020 | ≤ 17.777 | ❌ (0.14 min worse) |
| Classification | ROC-AUC | **0.6798** | 0.6793 | ≥ 0.6848 | ❌ |
| Classification | Log loss | 0.4355 | **0.4348** | – | – |
| Classification | Best F1 (threshold) | 0.3730 (0.17) | **0.3739** (0.17) | – | – |
| Both | Training time | ≈ 1 min | **68 / 73 min** | – | – |

**Decision: LightGBM stays the final model.** Neither part of the rule is met.

### What the training curves show
| Trees | Regression: validation MAE | Classification: validation log loss |
|---|---|---|
| 100 | 18.134 | 0.4351 |
| 200 | 18.088 | 0.4337 |
| 400 | 18.056 | **0.4335** |
| 600 | 18.038 | 0.4339 |
| 1,000 | 18.020 | 0.4348 |

- **Regression:** the validation error almost stops improving after about 500 trees (18.04 → 18.02), while the training error keeps falling (17.91 → 17.67). More trees would not close the 0.14 min gap.
- **Classification:** validation log loss is lowest at 400 trees and then rises slightly while the training loss keeps falling: the model starts to overfit. At its best point (0.4335) it is still practically equal to LightGBM.
- The "best iteration" CatBoost prints is chosen by looking at validation and was **not** used: the reported numbers are those of the full 1,000-tree models.

## Conclusions
1. **CatBoost is practically equal to LightGBM for classification** (ROC-AUC −0.0005, log loss −0.0007, F1 +0.0009) and **worse for regression** (+0.14 min MAE), while taking about 70 times longer to train.
2. **Target encoding, tested fairly, does not help either.** CatBoost's leak-free encoding of route and airports does not beat LightGBM's direct use of the `ROUTE` category. This answers the open question of Phase 6b (version C was not tested fairly).
3. **Different model families reach the same limit.** Linear models, Random Forest, LightGBM and CatBoost all end around 18 minutes MAE and 0.67–0.68 ROC-AUC on validation. The limit comes from the **information available before departure**, not from the choice of model: most of the delay is caused by things unknown at that time (weather, delays carried over from earlier flights of the aircraft, operational problems).

## Outputs
| File | Location |
|---|---|
| `src/phase6c_catboost.py` | GitHub |
| `results/phase6c_catboost_results.csv` | GitHub |

The test set and Phases 7–8 are unchanged.
