

# %% 9.1 — Load train data and set one style for all charts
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
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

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
train = preprocess.add_features(train)
train = features.add_hour_and_route(train)
origin_traffic, dest_traffic = features.learn_traffic_tables(train)
train = features.add_new_features(train, origin_traffic, dest_traffic)

BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
DARK = "#191919"
GRAY = "#8a8a8a"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True,
    "axes.edgecolor": "#bbbbbb",
})

out = OUTPUT_DIR + "/results"
os.makedirs(out, exist_ok=True)
print("train:", train.shape)

# %% 9.2 — Chart 1: distribution of arrival delay (train)
delay = train["ARRIVAL_DELAY"]

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.hist(delay.clip(-60, 180), bins=np.arange(-60, 185, 5), color=BLUE, edgecolor="white", linewidth=0.5)
ax.axvline(delay.median(), color=DARK, linestyle="--", linewidth=1.5)
ax.axvline(15, color=ORANGE, linewidth=2)
ax.text(delay.median() - 2, ax.get_ylim()[1] * 0.92, "median " + str(int(delay.median())) + " min",
        ha="right", color=DARK)
ax.text(17, ax.get_ylim()[1] * 0.92, "15 min = 'delayed'", color=ORANGE)

ax.set_title("Distribution of arrival delay (train)")
ax.set_xlabel("Arrival delay in minutes (values below -60 and above 180 are shown at the edges)")
ax.set_ylabel("Number of flights (thousands)")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, position: int(value / 1000)))
fig.tight_layout()
fig.savefig(out + "/fig1_delay_distribution.png")
plt.show()

print("median:", delay.median(), "| mean:", round(delay.mean(), 2))
print("share delayed > 15 min:", round((delay > 15).mean() * 100, 1), "%")
print("share above 180 min:", round((delay > 180).mean() * 100, 2), "%")

# %% 9.3 — Chart 2: correlation matrix of numeric features (train)
corr_cols = ["ARRIVAL_DELAY", "DEP_MIN", "ARR_MIN", "SCHEDULED_TIME", "DISTANCE",
             "MONTH", "DAY_OF_WEEK", "DAYS_TO_HOLIDAY", "ORIGIN_HOUR_FLIGHTS", "DEST_HOUR_FLIGHTS"]
corr = train[corr_cols].corr()

blue_red = LinearSegmentedColormap.from_list("blue_red", ["#257de0", "#efefef", "#ec4647"])
fig, ax = plt.subplots(figsize=(9, 7.5))
image = ax.imshow(corr, cmap=blue_red, vmin=-1, vmax=1)
ax.set_xticks(range(len(corr_cols)))
ax.set_yticks(range(len(corr_cols)))
ax.set_xticklabels(corr_cols, rotation=45, ha="right")
ax.set_yticklabels(corr_cols)
ax.grid(False)
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        ax.text(j, i, round(corr.iloc[i, j], 2), ha="center", va="center", fontsize=9, color=DARK)
fig.colorbar(image, ax=ax, shrink=0.8, label="Pearson correlation")
ax.set_title("Correlation matrix of numeric features (train)")
fig.tight_layout()
fig.savefig(out + "/fig2_correlation_matrix.png")
plt.show()

corr.round(3).to_csv(out + "/phase9_correlation_matrix.csv")
print(corr["ARRIVAL_DELAY"].round(3))
print("DISTANCE vs SCHEDULED_TIME:", round(corr.loc["DISTANCE", "SCHEDULED_TIME"], 3))

# %% 9.4 — Chart 3: share of flights delayed more than 15 minutes, by month (train)
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
late_by_month = (train["ARRIVAL_DELAY"] > 15).groupby(train["MONTH"]).mean() * 100
average = (train["ARRIVAL_DELAY"] > 15).mean() * 100

fig, ax = plt.subplots(figsize=(9, 4.5))
bars = ax.bar(month_names, late_by_month.values, color=BLUE)
ax.bar_label(bars, labels=[str(round(v, 1)) for v in late_by_month.values], padding=2, fontsize=9)
ax.axhline(average, color=ORANGE, linewidth=2)
ax.text(11.4, average + 0.4, "average " + str(round(average, 1)) + "%", color=ORANGE, ha="right")
ax.set_title("Share of flights delayed more than 15 minutes, by month (train)")
ax.set_ylabel("Delayed flights (%)")
ax.grid(axis="x", visible=False)
fig.tight_layout()
fig.savefig(out + "/fig3_late_by_month.png")
plt.show()

print(late_by_month.round(1))

# %% 9.5 — Chart 4: regression models, validation MAE and test MAE
# Values from the Phase 5, 6b and 7 reports (results/phase5_regression_results.csv, phase7_test_regression.csv)
validation = pd.DataFrame({
    "model": ["Baseline (median)", "Linear Regression", "Ridge + median shift", "Random Forest + median shift",
              "LightGBM, squared error (l2)", "LightGBM, absolute error (l1)", "LightGBM l1, tuned",
              "LightGBM l1 + new features (B)"],
    "mae": [18.80, 20.64, 18.79, 18.75, 20.32, 18.17, 17.98, 17.88],
})
test = pd.DataFrame({"model": ["Baseline", "Old features\n(A)", "Final model\n(B)"],
                     "mae": [18.76, 17.79, 17.73]})

baseline_val = validation["mae"].iloc[0]
colors = []
for i in range(len(validation)):
    if i == 0:
        colors.append(ORANGE)
    elif validation["mae"].iloc[i] > baseline_val:
        colors.append(GRAY)
    else:
        colors.append(BLUE)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [2.2, 1]})
bars = ax1.barh(validation["model"], validation["mae"], color=colors)
ax1.invert_yaxis()
ax1.bar_label(bars, labels=[str(v) for v in validation["mae"]], padding=-55, color="white")
ax1.axvline(baseline_val, color=ORANGE, linestyle="--", linewidth=1.5)
ax1.set_title("Validation MAE (minutes, lower is better)")
ax1.grid(axis="y", visible=False)

bars = ax2.bar(test["model"], test["mae"], color=[ORANGE, GRAY, BLUE])
ax2.bar_label(bars, labels=[str(v) for v in test["mae"]], padding=2)
ax2.axhline(test["mae"].iloc[0], color=ORANGE, linestyle="--", linewidth=1.5)
ax2.set_ylim(0, 21)
ax2.set_title("Test MAE (minutes)")
ax2.grid(axis="x", visible=False)

fig.tight_layout()
fig.savefig(out + "/fig4_regression_comparison.png")
plt.show()

# %% 9.6 — Chart 5: feature importance of the version B models (Phase 6b, trained on train only)
import joblib

for folder, subfolders, files in walk_inputs():
    if "lgbm_regression_v2.joblib" in files:
        model_dir = folder
reg_model = joblib.load(model_dir + "/lgbm_regression_v2.joblib")
clf_model = joblib.load(model_dir + "/lgbm_classifier_v2.joblib")

def gain_share(model):
    gain = model.booster_.feature_importance(importance_type="gain")
    share = pd.Series(gain / gain.sum() * 100, index=model.booster_.feature_name())
    return share.sort_values()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, model, color, title in [(ax1, reg_model, BLUE, "Regression model (share of gain, %)"),
                                (ax2, clf_model, AQUA, "Classification model (share of gain, %)")]:
    share = gain_share(model)
    bars = ax.barh(share.index, share.values, color=color)
    ax.bar_label(bars, labels=[str(round(v, 1)) + "%" for v in share.values], padding=3, fontsize=9)
    ax.set_xlim(0, share.max() * 1.15)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)

fig.tight_layout()
fig.savefig(out + "/fig5_feature_importance.png")
plt.show()

# %% 9.7 — Load the Phase 7 test predictions (final model B and reference A)
for folder, subfolders, files in walk_inputs():
    if "phase7_test_predictions.parquet" in files:
        test_predictions = pd.read_parquet(folder + "/phase7_test_predictions.parquet")

y_test = test_predictions["actual_late"]
proba_b = test_predictions["probability_b"]
proba_a = test_predictions["probability_a"]
print("test flights:", len(test_predictions), "| delayed share:", round(y_test.mean(), 3))

# %% 9.8 — Chart 6: confusion matrix on test (threshold 0.17)
from sklearn.metrics import confusion_matrix

matrix = confusion_matrix(y_test, (proba_b >= 0.17).astype(int))
row_share = matrix / matrix.sum(axis=1, keepdims=True)

fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.imshow(row_share, cmap=LinearSegmentedColormap.from_list("blues", ["#eef4fc", BLUE]), vmin=0, vmax=1)
labels = ["Not delayed", "Delayed"]
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(labels)
ax.set_yticklabels(labels)
ax.set_xlabel("Predicted (threshold 0.17)")
ax.set_ylabel("Actual")
ax.grid(False)
for i in range(2):
    for j in range(2):
        text_color = "white" if row_share[i, j] > 0.5 else DARK
        ax.text(j, i, f"{matrix[i, j]:,}\n{row_share[i, j] * 100:.1f}% of row",
                ha="center", va="center", fontsize=12, color=text_color)
ax.set_title("Confusion matrix, test set")
fig.tight_layout()
fig.savefig(out + "/fig6_confusion_matrix.png")
plt.show()

print(matrix)

# %% 9.9 — Chart 7: ROC curve on test
from sklearn.metrics import roc_curve, roc_auc_score

fpr_b, tpr_b, thresholds_b = roc_curve(y_test, proba_b)
fpr_a, tpr_a, thresholds_a = roc_curve(y_test, proba_a)
auc_b = roc_auc_score(y_test, proba_b)
auc_a = roc_auc_score(y_test, proba_a)

point = np.argmin(np.abs(thresholds_b - 0.17))

fig, ax = plt.subplots(figsize=(6.5, 6))
ax.plot(fpr_b, tpr_b, color=BLUE, linewidth=2.5, label="Final model (B), AUC = " + str(round(auc_b, 3)))
ax.plot(fpr_a, tpr_a, color=GRAY, linestyle="--", linewidth=1.5, label="Old features (A), AUC = " + str(round(auc_a, 3)))
ax.plot([0, 1], [0, 1], color=ORANGE, linewidth=1.5, label="Baseline (no skill), AUC = 0.5")
ax.scatter(fpr_b[point], tpr_b[point], color=DARK, zorder=3)
ax.annotate("threshold 0.17\n" + str(round(tpr_b[point] * 100)) + "% of delays caught,\n"
            + str(round(fpr_b[point] * 100)) + "% false alarms",
            xy=(fpr_b[point], tpr_b[point]), xytext=(0.47, 0.38),
            arrowprops={"arrowstyle": "-", "color": DARK}, fontsize=10)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("False positive rate (not delayed flights flagged as delayed)")
ax.set_ylabel("True positive rate (delayed flights caught)")
ax.set_title("ROC curve, test set")
ax.legend(loc="lower right", frameon=False)
fig.tight_layout()
fig.savefig(out + "/fig7_roc_curve.png")
plt.show()

# %% 9.10 — Chart 8: risk levels, predicted probability vs. real delay rate (test)
test_predictions["risk"] = pd.cut(proba_b, bins=[0, 0.17, 0.30, 1],
                                  labels=["Low", "Medium", "High"], right=False)

risk_table = test_predictions.groupby("risk", observed=True).agg(
    flights=("actual_late", "size"),
    predicted=("probability_b", "mean"),
    really_delayed=("actual_late", "mean"),
)
risk_table["share"] = risk_table["flights"] / len(test_predictions)
risk_table.round(4).to_csv(out + "/phase9_risk_levels_check.csv")
print(risk_table.round(4))

x = np.arange(len(risk_table))
fig, ax = plt.subplots(figsize=(9, 5))
bars1 = ax.bar(x - 0.19, risk_table["predicted"] * 100, width=0.38, color=BLUE, label="Mean predicted probability")
bars2 = ax.bar(x + 0.19, risk_table["really_delayed"] * 100, width=0.38, color=AQUA, label="Really delayed (> 15 min)")
ax.bar_label(bars1, labels=[str(round(v * 100, 1)) + "%" for v in risk_table["predicted"]], padding=2)
ax.bar_label(bars2, labels=[str(round(v * 100, 1)) + "%" for v in risk_table["really_delayed"]], padding=2)
ax.axhline(y_test.mean() * 100, color=ORANGE, linestyle="--", linewidth=1.5)
ax.text(-0.45, y_test.mean() * 100 + 0.8, "all flights " + str(round(y_test.mean() * 100, 1)) + "%", color=ORANGE)

tick_labels = []
for level, share in zip(risk_table.index, risk_table["share"]):
    tick_labels.append(level + " risk\n" + str(round(share * 100)) + "% of flights")
ax.set_xticks(x)
ax.set_xticklabels(tick_labels)
ax.set_ylabel("Percent")
ax.set_title("Risk levels: predicted probability vs. real delay rate (test)")
ax.legend(loc="upper left", frameon=False)
ax.grid(axis="x", visible=False)
fig.tight_layout()
fig.savefig(out + "/fig8_risk_levels.png")
plt.show()

print(sorted(os.listdir(out)))
