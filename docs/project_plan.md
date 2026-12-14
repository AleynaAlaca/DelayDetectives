> **Note:** This is the original project plan, written before any code was run. The current roadmap (phases 0–9) is in the [README](../README.md). The section **"What changed and why"** right below explains where and why the project differs from this plan and from the proposal; the rest of the document is kept as it was written.

## What changed and why

### Why the project does not follow the proposal exactly
The proposal and this plan were written **before the data was examined**. The plan itself already listed risks that could change the design: the month-based split (S2), the MSE–MAE mismatch (S3) and the October airport codes (S1). Phase 1 confirmed these risks with real numbers. The goal of the project is the most reliable and best-measured result, not to repeat the first design, so the design was changed where the data showed a problem.

Three rules were kept in every change:
1. **No information known only after the flight** is used (the leakage ban of the proposal is unchanged).
2. **Every choice is made on validation**; the test set was used once, in Phase 7, after all choices were fixed.
3. **Every change is documented** in the report of the phase where it was made, with the numbers behind it.

### Summary of changes
| Topic | Proposal / plan | Project | Main reason | Details |
|---|---|---|---|---|
| Split | Months: train Jan–Aug, validation Sep–Oct, test Nov–Dec | **Days, stratified by month:** in every month 70% of days → train, 15% → validation, 15% → test | The month-based parts were very different; see below | [Phase 3](../reports/phase3_report.md) |
| Models | Linear Regression, Decision Tree, Random Forest | Linear and Ridge Regression, Random Forest, **LightGBM** (final model); CatBoost compared afterwards | Only LightGBM with an MAE objective clearly beat the median baseline; see below | [Phase 5](../reports/phase5_report.md) |
| Data size | 100K pilot sample, full data if possible | **Full data** for every model (4 million training flights) | The hardware was enough; a sample would make results less reliable | [Phase 5](../reports/phase5_report.md) |
| `MONTH` | Open question (S2) | Kept as a **cycle** (`MONTH_SIN`, `MONTH_COS`), compared with "no month" | With the day split every month is in train, so the month can be learned | [Phase 4](../reports/phase4_report.md), [Phase 5](../reports/phase5_report.md) |
| Task | Regression only | Regression **and classification** (> 15 min late) | The website shows a delay risk; probabilities need a classifier | [Phase 6](../reports/phase6_report.md) |
| Features | The 9 proposal features | 9 features + route, airport traffic per hour, days to the nearest holiday | All known before departure; tested on validation (MAE 17.98 → 17.88) | [Phase 6b](../reports/phase6b_report.md) |
| Final training | Open question | Train + validation for the test (Phase 7); all data for the website model (Phase 8) | Standard practice once the choices are fixed | [Phase 7](../reports/phase7_report.md), [Phase 8](../reports/phase8_report.md) |
| Extra phases | – | Model export for the website (Phase 8), presentation charts (Phase 9) | The model is used in a website | [README](../README.md) |

### Why days instead of months?
The month-based split of the proposal was tried first (Phase 3, first version). It produced parts that were very different from each other:
- **Different difficulty:** about **20%** of train flights (Jan–Aug) were more than 15 minutes late, but only about **12%** of validation flights (Sep–Oct, the calmest months of the year). Validation results were therefore too optimistic (baseline MAE 15.54, against 18.80 with the day split) and did not show how the models behave in difficult months.
- **The month could not be learned:** train only contained months 1–8, so the model never saw a September–December flight (risk S2). The test months (Nov–Dec, with the holiday season) were unlike anything in train.
- **October problem in validation:** half of the validation set was October, the month with numeric airport codes (S1).

With the day split, **every month is in all three parts**, and the parts are alike (more than 15 min late: train 18.2%, validation 17.4%, test 17.2%). **All flights of a day stay in the same part**: flights of the same day share the same weather and the same chains of delays, so splitting single flights at random would let the model "see" the test day during training.

*What this costs:* the split measures performance on **unseen days of 2015**, not on a later year. This limitation is written in the Phase 3 and Phase 7 reports.

### Why LightGBM?
- **The metric is MAE, but the proposal's models minimize squared error** (risk S3). Delays are very skewed (median −5 min, mean +4.4 min, maximum 1,971 min), so these models aim at the mean and **lose to the simple median baseline** (validation MAE: Linear 20.62, Random Forest 20.34, baseline 18.80).
- **LightGBM can minimize absolute error directly** (`objective="l1"`), which aims at the median. It was the only model that clearly beat the baseline: **18.17**, and 17.98 after tuning (17.73 on test with the final features).
- **Speed:** trained on 4 million flights in about 20 seconds (about 1 minute with the final settings), against about 25 minutes for a limited Random Forest (50 trees, 20% of the rows per tree). A Random Forest with absolute error (the plan's suggestion in S3) is far too slow on the full data.
- **Categories without one-hot encoding:** LightGBM uses airline, airports and route as pandas categories (no 670 one-hot columns), and an unseen category becomes "missing" safely.
- **Small and fast for the website:** about 12 MB per model, a prediction takes milliseconds.
- **Decision Tree:** a single tree is the simplest form of the tree models already compared (Random Forest is many trees, LightGBM is boosted trees), so it was not trained separately.

LightGBM was chosen **after** comparing all models on validation, not before. CatBoost was compared later on validation with a decision rule written in advance ([Phase 6c](../reports/phase6c_report.md)): equal for classification, worse for regression (18.02 vs 17.88), and about 70 times slower, so LightGBM stayed final.

# DelayDetectives — Phase-by-Phase Project Plan

**Course:** SE3513 Introduction to Machine Learning
**Project:** Comparing Models for Predicting Flight Arrival Delays
**Data:** 2015 Flight Delays and Cancellations (USDOT, Kaggle, CC0) — `flights.csv`, `airlines.csv`, `airports.csv`

> **Note (read first):** This document follows the proposal closely. It was written before any code was run on `flights.csv`. The "Data Issues" section is based on the figures in the proposal, the known structure of the dataset and general knowledge of BTS data. Every item is marked to be **verified with code in Phase 1** (✅ verify).

---

## 0. Proposal Summary (original scope — see "What changed and why" above)

| Topic | Decision |
|---|---|
| Problem | Regression: predict `ARRIVAL_DELAY` (minutes) |
| Models | Linear Regression, Decision Tree, Random Forest + **baseline**: predict the training median for every flight |
| Metric | **MAE** |
| Split | Train: January–August · Validation: September–October · Test: November–December |
| Features (9) | airline, origin, destination, month, day of week, scheduled departure, scheduled arrival, scheduled flight duration, distance |
| Excluded | cancelled and diverted flights |
| Kept | early arrivals (negative values) and large delays |
| Leakage ban | DEPARTURE_DELAY, actual times and delay causes are not used |
| Pipeline | All transformations are learned **from train only** |
| Outputs | Results table (MAE + training time), simple plots, discussion |
| Tools | Python, pandas, scikit-learn, notebook |

---

## 1. Data Issues and Risks (in order of priority)

### 🔴 Critical

**S1. October airport codes are numeric (BTS Airport ID)**
- According to the proposal, 486,165 October flights have numeric IDs (e.g. 10397 = ATL) in `ORIGIN_AIRPORT` / `DESTINATION_AIRPORT` instead of three-letter IATA codes. This is a known issue with the Kaggle dataset (numeric values show up in `value_counts` output).
- **The real trap:** `airports.csv` contains only IATA codes; it has **no BTS ID → IATA mapping**. So "fixing it by joining with airports.csv" is not possible. An external mapping table is required: the BTS TranStats lookup table (`L_AIRPORT_ID`). Alternative / cross-check: derive the mapping from the data itself (Phase 2).
- **Why critical:** October is **half of the validation set**. If not fixed, about half a million validation flights look like "new airports" never seen in training → model selection and hyperparameter tuning are distorted.
- Extra: these two columns have mixed types (string + number) → `pd.read_csv` raises a `DtypeWarning`. Read them with `dtype=str`.

**S2. Temporal distribution shift (November–December test)**
- The model is trained on January–August but tested on November–December: December includes holiday traffic and winter weather, which January–August does not have to the same degree (except January–February). A test MAE that differs from validation MAE is **expected**, not a bug — it must be explained in the report.
- The `MONTH` feature is problematic for this reason: training contains only months 1–8. Linear Regression **extrapolates** linearly to 11–12 (meaningless); trees treat 11–12 as "≥ September" and stick them to the last seen range.
- **Suggestion:** instead of keeping `MONTH` as a feature, (a) drop it or (b) run a "with month / without month" experiment. Since this deviates from the proposal's 9-feature list, the reason is written in the report. Also, "retraining on train+validation (January–October) after hyperparameter selection and then going to test" is standard and does not conflict with the proposal (the model is still selected **without seeing the test set**).

**S3. Metric–loss mismatch (MAE is measured but MSE is minimized)**
- `LinearRegression`, `DecisionTreeRegressor` and `RandomForestRegressor` minimize **squared error** by default (they move toward the mean). The target distribution is heavily right-skewed (delays of hundreds to thousands of minutes), so the mean is very different from the median. The optimal prediction for MAE is the **median**.
- Consequence: beating the median baseline may be **hard**; models pulled upward by the tail may only get close to the baseline in MAE or fail to beat it. This is a finding, not a bug — but it should be known in advance.
- **Suggestion:** a `criterion="absolute_error"` experiment for tree models (very slow for RF on full data → pilot/subsample), and/or extra report metrics: RMSE, median absolute error. For Linear Regression, a "winsorized target for training, raw target for evaluation" experiment to reduce the tail effect.

### 🟠 Important

**S4. Scale / memory:** ~5.7M rows × (airline ~14 + origin ~320 + dest ~320 categories). Dense one-hot ≈ 650+ columns × 4.5M rows = tens of GB. → `OneHotEncoder` must stay **sparse**, use `float32`/`int16` dtypes, and read only the needed columns with `usecols`. Random Forest is very slow and memory-hungry on full data: limit it with `max_depth`, `min_samples_leaf`, `max_samples`, `n_jobs=-1` and a small number of trees. The proposal already leaves room for "if our computers can handle it" and subsampling; **all models must use the same rows**.

**S5. Time features are in HHMM format:** `SCHEDULED_DEPARTURE` = 1435 means 14:35. Using it directly as a number is wrong (from 1359 to 1400 jumps 41 units). Convert to minutes (`h*60+m`). The value `2400` may appear → `% 1440`. Overnight flights: `SCHEDULED_ARRIVAL < SCHEDULED_DEPARTURE` is possible; converting arrival time to minutes is enough and no extra "day" feature is needed, but it should be checked. Since time of day is cyclical, a sin/cos or time-bin experiment can be added for the linear model.

**S6. Collinear / highly correlated features:** `DISTANCE` and `SCHEDULED_TIME` are almost linearly related. This is not a problem for Linear Regression predictions, but coefficient interpretation becomes unreliable. If coefficients are interpreted in the report, this must be stated.

**S7. Target distribution:** very large delays (up to thousands of minutes) and many negative values. The proposal decided to **keep** them (correct, so the test distribution is not distorted). However, they affect the training loss (S3). A log/clipped view can be used for plots, but **the metric is computed on raw data**.

### 🟡 Minor / to be checked

**S8. Missing values:** `ARRIVAL_DELAY` is empty for cancelled/diverted flights (already excluded). According to the proposal, `SCHEDULED_TIME` is empty in 6 rows → fill with the train median (`SimpleImputer` inside the Pipeline). ✅ Verify that the other 8 features have no missing values.

**S9. Usable row count check:** Proposal: 5,819,079 − cancelled − diverted = 5,714,008. This looks consistent with the known cancelled (89,884) and diverted (15,187) counts ✅ verify. Also check whether there are rows with empty `ARRIVAL_DELAY` that are not cancelled/diverted (if so, count them separately).

**S10. Constant / unnecessary columns:** `YEAR` is constant (2015) → not used. `FLIGHT_NUMBER` and `TAIL_NUMBER` are outside the proposal; `TAIL_NUMBER` would be powerful for an "aircraft delay chain" later but is not in the proposal → **will not be added** (scope creep).

**S11. Duplicate rows / inconsistencies:** ✅ verify duplicate records, `DISTANCE ≤ 0`, `SCHEDULED_TIME ≤ 0`, rows that cannot be converted to a date.

**S12. Small airports / rare categories:** some airports have very few flights; an airport may be absent in training (through August) but present in November (or vice versa) → use `handle_unknown="ignore"` (OneHot) / `min_frequency`. Also, some airports in `airports.csv` have missing latitude/longitude (a problem only if coordinates are used); the proposal does not use coordinates → not a problem for now.

### Leakage blacklist — columns that will not be used

`DEPARTURE_TIME`, `DEPARTURE_DELAY`, `TAXI_OUT`, `WHEELS_OFF`, `ELAPSED_TIME`, `AIR_TIME`, `WHEELS_ON`, `TAXI_IN`, `ARRIVAL_TIME`, `CANCELLED`, `CANCELLATION_REASON`, `DIVERTED`, `AIR_SYSTEM_DELAY`, `SECURITY_DELAY`, `AIRLINE_DELAY`, `LATE_AIRCRAFT_DELAY`, `WEATHER_DELAY`.
(`CANCELLED` / `DIVERTED` are used only for filtering, not as features.)

---

## 2. Phases

Each phase ends with an **output (deliverable)** and a **done criterion**. We do not move on until a phase is done.

### Phase 0 — Environment & Setup
**Goal:** a clean setup where everyone can reproduce the same results.
- [ ] Download the 3 CSVs from Kaggle; put them under `data/raw/` (do **not** add them to git, `.gitignore`).
- [ ] Python environment: `pandas`, `scikit-learn`, `numpy`, `matplotlib`, `pyarrow`, `joblib`. Pin versions in `requirements.txt`.
- [ ] Folder structure: `data/raw`, `data/interim`, `notebooks`, `src`, `results`.
- [ ] Fixed `RANDOM_STATE = 42`; all randomness comes from here.
- [ ] Convert `flights.csv` → **Parquet** (fast reads, low memory).

**Done criterion:** `flights.parquet` exists, 5,819,079 × 31 confirmed.

### Phase 1 — Data Audit ✅
**Goal:** confirm or refute every suspicion in this document **with evidence**.
Checklist (one cell + one line of result each):
- [ ] Shape, dtypes, memory usage
- [ ] Row count per month; number of numeric IDs in October (expected **486,165**)
- [ ] In which months is `ORIGIN_AIRPORT` numeric? (Only October?) Both origin and destination?
- [ ] `CANCELLED`, `DIVERTED` counts → is the remainder **5,714,008**?
- [ ] Any NaN `ARRIVAL_DELAY` in the remaining rows?
- [ ] Missing values in the 9 selected features (expected: `SCHEDULED_TIME` = 6)
- [ ] `ARRIVAL_DELAY`: min, max, median, mean, percentiles (1/5/25/50/75/95/99), share > 180 min
- [ ] **Baseline MAE estimate** (constant median) — sets our expectations
- [ ] Mean/median delay per month (visualize S2)
- [ ] Category counts: airline, origin, dest; number of **unseen** categories in each split
- [ ] `SCHEDULED_DEPARTURE` / `ARRIVAL` value range (is there 2400?)
- [ ] Duplicate rows, `DISTANCE`/`SCHEDULED_TIME` ≤ 0
- [ ] Test that the leakage-list columns really stay out

**Output:** `notebooks/01_audit.ipynb` + `results/audit_summary.md` (numbers compared with the proposal in a table).
**Done criterion:** every number in the proposal is marked "matches / does not match".

### Phase 2 — October Airport Code Fix
**Goal:** convert October's numeric IDs to IATA codes and **lose no rows**.
1. **Primary method:** download the BTS TranStats `Airport ID` lookup table (`L_AIRPORT_ID`) → `ID → "Airport name (IATA)"` mapping dictionary. (The IATA code may need to be extracted from the description in the lookup; check this.)
2. **Independent cross-check (derived from data):** from coded rows in September + November, build a route → `(origin, dest)` table keyed on `(AIRLINE, FLIGHT_NUMBER, DAY_OF_WEEK, SCHEDULED_DEPARTURE, SCHEDULED_TIME, DISTANCE)`; match October rows with the same key; produce an IATA code for each numeric ID by **majority vote**. Do the two methods give the same mapping?
3. Validation:
   - [ ] No numeric IDs **remain** in October after the fix
   - [ ] Row count unchanged (no loss)
   - [ ] Fixed IDs exist in the IATA set of `airports.csv`
   - [ ] The `DISTANCE` of fixed October routes **matches** the distance of the same route in other months (sanity test)
   - [ ] List of unmapped IDs (if any) and how they were handled is reported

**Output:** `data/interim/airport_id_map.csv`, `flights_fixed.parquet`, report section "Data Preparation: Airport code fix".
**Done criterion:** origin/dest are three-letter IATA codes in all 5,819,079 rows.

### Phase 3 — Cleaning, Filtering and Split
**Goal:** make the modeling dataset exact and reproducible.
- [ ] Remove cancelled and diverted rows → report counts
- [ ] Date: `YEAR, MONTH, DAY` → `date`; split **by date/month**
- [ ] `train`: months 1–8 · `val`: months 9–10 · `test`: months 11–12
- [ ] Keep only the 9 features + target + date columns (structurally prevents leakage)
- [ ] Split size table (row counts)
- [ ] **The test set is not touched after this phase until Phase 7.** (Save it as a separate file; do not load it in notebooks.)
- [ ] 100K development sample: **from training months only**, with `random_state=42`; save the row indices used

**Output:** `train.parquet`, `val.parquet`, `test.parquet`, `dev_sample_100k.parquet`.
**Done criterion:** the three parts do not overlap; month ranges are correct; test is locked.

### Phase 4 — Feature Engineering and Preprocessing Pipeline
**Goal:** a single `sklearn Pipeline`/`ColumnTransformer` without data leakage.
- [ ] `SCHEDULED_DEPARTURE`, `SCHEDULED_ARRIVAL` → minutes (0–1439)
- [ ] (Experiment) sin/cos or time-of-day bins
- [ ] `DAY_OF_WEEK`: treated as categorical (one-hot) (1–7 is not an ordinal quantity)
- [ ] `MONTH`: S2 decision — default: **drop**; "keep" as a comparison experiment
- [ ] Categoricals (airline, origin, dest): `OneHotEncoder(handle_unknown="ignore", sparse_output=True)`, optionally `min_frequency`
- [ ] Numericals: `SimpleImputer(strategy="median")` → `StandardScaler` for Linear Regression (not needed for trees but can be used for pipeline consistency)
- [ ] Everything is `fit` **on train only**; val/test only get `transform`
- [ ] Unit test: pipeline output shape/NaN check; fitted on train, it does not fail on val

**Output:** `src/preprocess.py` (build_preprocessor), short technical note.
**Done criterion:** the pipeline runs end to end on the 100K sample, no NaN.

### Phase 5 — Baseline and Pilot (100K sample)
**Goal:** prove the code is correct on small data; iterate quickly.
- [ ] **Baseline:** train median → val MAE (consistent with the Phase 1 estimate?)
- [ ] Linear Regression, Decision Tree (default), Random Forest (small) → val MAE + training time
- [ ] Sanity: training MAE < val MAE (overfitting check), prediction distribution makes sense
- [ ] Leakage test: if a leakage column is added, does MAE improve dramatically? (reverse check to show the pipeline is clean — then remove it)

**Output:** `results/pilot_results.csv`.
**Done criterion:** three models + baseline in one table; all run without errors.

### Phase 6 — Hyperparameter Tuning (Validation: September–October)
**Goal:** try "a few settings" for each model — the scope in the proposal.
- Tuning method: **manual/controlled grid**, fixed validation set (do **not** use random K-fold; it causes temporal leakage)
- Linear Regression: preprocessing variants (scaler, month on/off, time encoding); regularized Ridge as an optional extra (outside the proposal; state it in the report if added)
- Decision Tree: `max_depth` ∈ {5, 10, 20, None}, `min_samples_leaf` ∈ {1, 50, 500}; (S3) `criterion` squared vs absolute (on a subsample)
- Random Forest: `n_estimators` ∈ {50, 100}, `max_depth`, `min_samples_leaf`, `max_samples`, `max_features`
- [ ] Each trial: val MAE, training time, memory note → `results/tuning_log.csv`
- [ ] First a wide search on 100K, then confirm the best 2–3 settings on a larger sample (e.g. 1M)
- [ ] **Model selection is locked here** (which model + which settings). The decision date and rationale are logged — evidence that "we selected without seeing the test set".

**Output:** tuning log, selected configurations.
**Done criterion:** one final configuration per model.

### Phase 7 — Final Training and Test (November–December)
**Goal:** a single, unbiased test evaluation.
- [ ] Final training on full data (or, if hardware is insufficient, on **the same subset for all models**; report the size)
- [ ] Decision: train only, or retrain on train+val (January–October)? → decide **in advance** and write it in the report (suggestion: retrain on train+val; settings fixed)
- [ ] Test MAE (+ RMSE, median absolute error), training time, prediction time
- [ ] Segment analysis: MAE by month (November vs December), by airline, by delay range
- [ ] **No changing** the model/settings after looking at the test result. Even a bad result is reported as is.

**Output:** `results/final_results.csv`.
**Done criterion:** final table ready; test used only once.

### Phase 8 — Analysis, Plots and Report
**Goal:** an honest answer to "why did some models work better?"
- [ ] Results table: model × (val MAE, test MAE, training time, settings)
- [ ] Plots (simple): (1) model comparison bar chart, (2) error distribution / residual histogram, (3) actual vs predicted (sample), (4) MAE by month, (5) Random Forest feature importances
- [ ] Discussion topics: tail delays and the MAE–MSE mismatch (S3); distribution shift (S2); the limit of predicting with pre-departure information only (delay mostly comes from later events); real gain over the baseline
- [ ] Limitations: a single year of data; no weather or aircraft chain information; small sampling decisions
- [ ] Data preparation section: October fix, filtering counts, leakage precautions (promised in the proposal)
- [ ] Reproducibility: seed, versions, run instructions

**Output:** final report/presentation + clean notebook.

---

## 3. Expectations (honest framing)

- Predicting delay with 9 pre-departure features is **inherently hard**: most delay comes from weather, departure delay and the previous flight in the chain; none of these are in the features (nor should they be). The models' improvement over the baseline may be **small**; this is a valid, reportable finding.
- Because of the mismatch between MAE and MSE-based models, failing to beat the baseline is also possible (S3). In that case, the `criterion="absolute_error"` experiment and the discussion add value.
- Ranking guess (a hypothesis, not a spoiler): Random Forest ≥ Decision Tree ≥ Linear Regression ≈ baseline. **Not claimed until verified.**

## 4. Quick Risk Table

| Risk | Impact | Mitigation |
|---|---|---|
| Wrong October ID mapping | Validation is corrupted | Two independent methods + distance check (Phase 2) |
| Out of memory | Final training impossible | Parquet, sparse, smaller dtypes, subsampling (same for all models) |
| RF too slow | Time lost | `max_samples`, limited depth, tune on small data first |
| Tuning after looking at test | Methodology error | Lock and log the configuration at the end of Phase 6 |
| Month feature extrapolation | Linear Regression breaks | Drop / comparison experiment |
| Distribution shift | Test MAE ≠ val MAE | Explain in report, per-month analysis |

## 5. Suggested Task Split (4 people — adjustable)

| Person | Responsibility |
|---|---|
| Member 1 | Phase 0–1 (setup, audit) |
| Member 2 | Phase 2–3 (October fix, split) |
| Member 3 | Phase 4–6 (pipeline, models, tuning) |
| Member 4 | Phase 7–8 (final, plots, report) |
| Everyone | Phase close-out reviews, code review |

## 6. Starter Code for Phase 1

The starter code of the original plan was implemented in Phase 0 (`src/phase0_environment_setup.py`) and Phase 1 (`src/phase1_data_audit.py`).

## 7. Open Decisions (to be settled at the end of Phase 1)

1. `MONTH` feature: drop or keep? (Suggested: drop + comparison experiment)
2. Final training: train only, or train+val? (Suggested: train+val)
3. Will the `criterion="absolute_error"` and winsorize experiments be in scope? (They do not extend the proposal; they count as tuning experiments)
4. Full data or subsample? (Hardware test in Phase 5)
5. Deadlines and report format (not in the proposal — dates will be assigned to phases)

**How they were settled:**
1. `MONTH`: kept as a cycle (sin/cos) after the day split; compared with "no month" in Phase 5.
2. Final training: train + validation before the test (Phase 7).
3. Instead of `absolute_error` trees and winsorizing: LightGBM with the `l1` objective and a "median shift" experiment for Ridge and Random Forest (Phase 5).
4. Full data for every model (Phase 5).
5. Settled within the group.
