

# %% 6c.1 — Load train and validation, version B features (traffic tables from train only)
import os

# Where to read inputs and where to write outputs.
# Inputs: data/ (raw CSVs in data/raw, outputs of earlier phases in data/outputs) and src/.
# Outputs: data/outputs. Run from the project folder (or from src/, see the next lines).
import sys
if not os.path.exists("data") and os.path.exists("../data"):
    os.chdir("..")    # started inside src/ (for example a VS Code cell): go to the project folder
INPUT_DIRS = ["data", "src"]
OUTPUT_DIR = "data/outputs"
sys.path.append("src")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def walk_inputs():
    """Like os.walk, but over every input folder."""
    folders = []
    for root in INPUT_DIRS:
        folders = folders + list(os.walk(root))
    return folders

import sys
import time
import numpy as np
import pandas as pd
import catboost
from catboost import CatBoostRegressor, CatBoostClassifier

print("catboost version:", catboost.__version__)

data_dir = None
for folder, subfolders, files in walk_inputs():
    if "train.parquet" in files:
        data_dir = folder
    if "preprocess.py" in files or "features.py" in files:
        sys.path.append(folder)

assert data_dir is not None, "add Phase 3 notebook as Input"
import preprocess
import features

train = pd.read_parquet(data_dir + "/train.parquet")
val = pd.read_parquet(data_dir + "/val.parquet")
train = preprocess.add_features(train)
val = preprocess.add_features(val)

train_b = features.add_hour_and_route(train)
origin_traffic, dest_traffic = features.learn_traffic_tables(train_b)
train_b = features.add_new_features(train_b, origin_traffic, dest_traffic)
val_b = features.add_new_features(val, origin_traffic, dest_traffic)

print("train:", train_b.shape, "| val:", val_b.shape)

# %% 6c.2 — CatBoost table: same 14 columns as LightGBM B, categories as text
cat_cols = ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "DAY_OF_WEEK", "ROUTE"]

def make_catboost_table(data):
    table = data[features.model_cols].copy()
    for col in cat_cols:
        table[col] = table[col].astype(str)
    return table

X_train = make_catboost_table(train_b)
X_val = make_catboost_table(val_b)
y_train = train_b["ARRIVAL_DELAY"]
y_val = val_b["ARRIVAL_DELAY"]

print(X_train.shape, X_val.shape)
print(X_train.dtypes)

# %% 6c.3 — Timing test (100 trees). Run once on CPU and once on GPU (task_type="GPU"):
# CPU: 152.9 s, validation MAE 18.228 | GPU: 17.8 s, validation MAE 18.649 (MAE learns much more slowly on GPU)
# -> all real runs on CPU
model = CatBoostRegressor(loss_function="MAE", iterations=100, learning_rate=0.1, depth=8,
                          random_seed=42, verbose=25, thread_count=-1)
start = time.time()
model.fit(X_train, y_train, cat_features=cat_cols)
print("training time:", round(time.time() - start, 1), "s")
print("validation MAE:", round(np.abs(y_val - model.predict(X_val)).mean(), 3))

# %% 6c.4 — Regression, 1,000 trees (validation is only watched, never used to stop training)
results = []

reg = CatBoostRegressor(loss_function="MAE", iterations=1000, learning_rate=0.1, depth=8,
                        random_seed=42, thread_count=-1, verbose=100, use_best_model=False)

start = time.time()
reg.fit(X_train, y_train, cat_features=cat_cols, eval_set=(X_val, y_val))
seconds = time.time() - start

pred_reg = reg.predict(X_val)
mae = np.abs(y_val - pred_reg).mean()
results.append({"model": "CatBoost MAE", "iterations": 1000, "val_mae": mae, "train_seconds": seconds})

print("training time:", round(seconds / 60, 1), "min")
print("validation MAE:", round(mae, 3), "| LightGBM B: 17.877 | rule: <= 17.777 | baseline: 18.80")

# %% 6c.5 — Classification, 1,000 trees (cross entropy = Logloss), F1 threshold chosen on validation
from sklearn.metrics import roc_auc_score, log_loss, f1_score

y_train_clf = (y_train > 15).astype(int)
y_val_clf = (y_val > 15).astype(int)

clf = CatBoostClassifier(loss_function="Logloss", iterations=1000, learning_rate=0.1, depth=8,
                         random_seed=42, thread_count=-1, verbose=100, use_best_model=False,
                         custom_metric=["AUC"], metric_period=100)

start = time.time()
clf.fit(X_train, y_train_clf, cat_features=cat_cols, eval_set=(X_val, y_val_clf))
seconds = time.time() - start

proba = clf.predict_proba(X_val)[:, 1]
auc = roc_auc_score(y_val_clf, proba)
logloss = log_loss(y_val_clf, proba)

best_f1 = 0
best_threshold = 0
for threshold in np.arange(0.05, 0.60, 0.01):
    f1 = f1_score(y_val_clf, (proba >= threshold).astype(int))
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold

print("training time:", round(seconds / 60, 1), "min")
print("ROC-AUC:", round(auc, 4), "| LightGBM B: 0.6798 | rule: >= 0.6848")
print("log loss:", round(logloss, 4), "| LightGBM B: 0.4355")
print("best F1:", round(best_f1, 4), "at threshold", round(best_threshold, 2), "| LightGBM B: 0.3730 at 0.17")

# %% 6c.6 — Save the comparison table
results.append({"model": "CatBoost Logloss", "iterations": 1000, "val_roc_auc": auc, "val_log_loss": logloss,
                "best_f1": best_f1, "threshold": round(best_threshold, 2), "train_seconds": seconds})

os.makedirs(OUTPUT_DIR + "/results", exist_ok=True)
pd.DataFrame(results).round(4).to_csv(OUTPUT_DIR + "/results/phase6c_catboost_results.csv", index=False)
print(pd.DataFrame(results).round(4).to_string(index=False))
