# ============================================================
# Smart Parking Availability Prediction  (Birmingham dataset)
# Run:  python parking_project.py      (or paste cell by cell in Colab)
# Output: parking_artifacts.pkl  -> used by app.py (Streamlit)
# ============================================================

# ============================================================
# 1) IMPORT LIBRARIES
# ============================================================
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

try:
    import tensorflow as tf  # noqa: F401
    from keras_net import KerasNet   # keras_net.py must be in the same folder
    HAS_TF = True
except ImportError:
    HAS_TF = False
    print("WARNING: tensorflow not installed -> deep learning models will be skipped")

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

DATA_PATH = "dataset.csv"      # change to your csv path
LOW_T, MED_T = 0.20, 0.50      # free-space thresholds (write them in the report!)
SEED = 42

# ============================================================
# 2) LOAD + CLEAN DATA
# ============================================================
df = pd.read_csv(DATA_PATH)
required = {"SystemCodeNumber", "Capacity", "Occupancy", "LastUpdated"}
if required - set(df.columns):
    raise ValueError(f"Missing columns: {required - set(df.columns)}. Found: {list(df.columns)}")

print("Raw shape:", df.shape)
n0 = len(df)
df["LastUpdated"] = pd.to_datetime(df["LastUpdated"], errors="coerce")
df = df.dropna(subset=list(required)).drop_duplicates()
df = df[(df.Capacity > 0) & (df.Occupancy >= 0) & (df.Occupancy <= df.Capacity)]
df["SystemCodeNumber"] = df["SystemCodeNumber"].astype(str)
print(f"Removed {n0 - len(df)} invalid/duplicate rows -> clean shape: {df.shape}")


# ============================================================
# 3) FEATURE ENGINEERING + LABELS
# ============================================================
def add_time_features(d):
    d = d.copy()
    d["hour_float"] = d["LastUpdated"].dt.hour + d["LastUpdated"].dt.minute / 60
    d["hour_sin"] = np.sin(2 * np.pi * d["hour_float"] / 24)
    d["hour_cos"] = np.cos(2 * np.pi * d["hour_float"] / 24)
    d["dow"] = d["LastUpdated"].dt.dayofweek
    d["is_weekend"] = (d["dow"] >= 5).astype(int)
    return d


df = add_time_features(df)
df["occupancy_rate"] = df["Occupancy"] / df["Capacity"]
df["available"] = df["Capacity"] - df["Occupancy"]
df["free_ratio"] = df["available"] / df["Capacity"]
df["Availability"] = pd.cut(df["free_ratio"], bins=[-np.inf, LOW_T, MED_T, np.inf],
                            labels=["Low", "Medium", "High"]).astype(str)

CAT_COLS = ["SystemCodeNumber", "dow"]
NUM_COLS = ["Capacity", "hour_float", "hour_sin", "hour_cos", "is_weekend"]
FEATURES = CAT_COLS + NUM_COLS      # Occupancy / free_ratio are NOT features (leakage)

# ============================================================
# 4) EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================
print("\nTime range:", df.LastUpdated.min(), "->", df.LastUpdated.max())
print("Number of car parks:", df.SystemCodeNumber.nunique())
print(df[["Capacity", "Occupancy", "occupancy_rate"]].describe())

# 4.1 class distribution
plt.figure(figsize=(5, 4))
sns.countplot(data=df, x="Availability", order=["Low", "Medium", "High"])
plt.title("Availability class distribution")
plt.show()

# 4.2 occupancy by hour
plt.figure(figsize=(8, 4))
df.groupby(df["LastUpdated"].dt.hour)["occupancy_rate"].mean().plot(marker="o")
plt.title("Average occupancy rate by hour of day")
plt.xlabel("Hour"); plt.ylabel("Occupancy rate")
plt.show()

# 4.3 heatmap day x hour
pivot = df.pivot_table(index="dow", columns=df["LastUpdated"].dt.hour,
                       values="occupancy_rate", aggfunc="mean")
plt.figure(figsize=(10, 4))
sns.heatmap(pivot, cmap="YlOrRd")
plt.title("Occupancy rate: day of week (0=Mon) x hour")
plt.show()

# 4.4 occupancy per car park
plt.figure(figsize=(12, 4))
sns.boxplot(data=df, x="SystemCodeNumber", y="occupancy_rate")
plt.xticks(rotation=90); plt.title("Occupancy rate per car park")
plt.tight_layout(); plt.show()

# 4.5 correlation
plt.figure(figsize=(6, 4))
sns.heatmap(df[NUM_COLS + ["dow", "occupancy_rate"]].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation heatmap")
plt.show()

# 4.6 insights
print("\n=== Insights from EDA ===")
by_hour = df.groupby(df["LastUpdated"].dt.hour)["occupancy_rate"].mean()
by_dow = df.groupby("dow")["occupancy_rate"].mean()
print(f"Busiest hour: {by_hour.idxmax()}:00  (avg occupancy {by_hour.max():.0%})")
print(f"Quietest hour: {by_hour.idxmin()}:00  (avg occupancy {by_hour.min():.0%})")
print(f"Busiest weekday index: {by_dow.idxmax()}  | quietest: {by_dow.idxmin()}")
print("Class balance:\n", df["Availability"].value_counts(normalize=True).round(3))

# ============================================================
# 5) CHRONOLOGICAL TRAIN / TEST SPLIT (no future leakage)
# ============================================================
df = df.sort_values("LastUpdated").reset_index(drop=True)
split_idx = int(len(df) * 0.8)
train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]

le = LabelEncoder().fit(df["Availability"])          # High=0, Low=1, Medium=2
X_train, y_train = train_df[FEATURES], le.transform(train_df["Availability"])
X_test, y_test = test_df[FEATURES], le.transform(test_df["Availability"])
print(f"\nTrain: {len(X_train)} rows | Test: {len(X_test)} rows")

# ============================================================
# 6) PREPROCESSING PIPELINE
# ============================================================
def make_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
        ],
        sparse_threshold=0,        # always dense (needed by the neural networks)
    )


# ============================================================
# 7) DEFINE MODELS (5 models: 3 classical ML + 2 deep learning)
# ============================================================
models = {
    "DecisionTree": DecisionTreeClassifier(max_depth=10, random_state=SEED),
    "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=15,
                                           n_jobs=-1, random_state=SEED),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                             eval_metric="mlogloss", random_state=SEED, n_jobs=-1),
}
if HAS_TF:
    models["DL_MLP"] = KerasNet(hidden=(128, 64), dropout=0.3)
    models["DL_DeepNet"] = KerasNet(hidden=(256, 128, 64, 32), dropout=0.3, batchnorm=True)

# ============================================================
# 8) TRAIN + EVALUATE
# ============================================================
def make_pipeline(model):
    return Pipeline([("pre", make_preprocessor()), ("model", model)])


results, fitted, preds_all = [], {}, {}
for name, model in models.items():
    pipe = make_pipeline(clone(model))

    t0 = time.time()
    pipe.fit(X_train, y_train)
    train_time = time.time() - t0

    t0 = time.time()
    pred = pipe.predict(X_test)
    infer_ms_per_1000 = (time.time() - t0) / len(X_test) * 1000 * 1000

    p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="weighted", zero_division=0)
    results.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, pred), 4),
        "Precision": round(p, 4), "Recall": round(r, 4), "F1": round(f1, 4),
        "Train_Time_sec": round(train_time, 2),
        "Infer_ms_per_1000": round(infer_ms_per_1000, 2),
    })
    fitted[name], preds_all[name] = pipe, pred
    print(f"\n====== {name} ======")
    print(results[-1])

# ============================================================
# 9) PERFORMANCE COMPARISON
# ============================================================
results_df = pd.DataFrame(results).sort_values("F1", ascending=False).reset_index(drop=True)
print("\n=== Performance Comparison ===")
print(results_df.to_string(index=False))
results_df.to_csv("model_comparison.csv", index=False)

results_df.set_index("Model")[["Accuracy", "F1"]].plot.bar(figsize=(8, 4), ylim=(0, 1))
plt.title("Model comparison"); plt.xticks(rotation=20); plt.tight_layout(); plt.show()

# training curves of the deep models
for name in [n for n in fitted if n.startswith("DL_")]:
    h = fitted[name].named_steps["model"].history_
    plt.figure(figsize=(6, 3.5))
    plt.plot(h["loss"], label="train loss"); plt.plot(h["val_loss"], label="val loss")
    plt.title(f"{name} - loss curve"); plt.legend(); plt.show()

# ============================================================
# 10) BEST MODEL: report, confusion matrix, feature importance
# ============================================================
best_name = results_df.loc[0, "Model"]
print(f"\nBest model (by weighted F1): {best_name}")
print(classification_report(y_test, preds_all[best_name], target_names=le.classes_))

cm = confusion_matrix(y_test, preds_all[best_name])
order = [list(le.classes_).index(c) for c in ["Low", "Medium", "High"]]
cm = cm[np.ix_(order, order)]
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Low", "Medium", "High"], yticklabels=["Low", "Medium", "High"])
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"{best_name} - Confusion Matrix")
plt.show()

rf_pipe = fitted["RandomForest"]
imp = pd.Series(rf_pipe.named_steps["model"].feature_importances_,
                index=rf_pipe.named_steps["pre"].get_feature_names_out()).sort_values().tail(15)
imp.plot.barh(figsize=(7, 5)); plt.title("Random Forest - top feature importances")
plt.tight_layout(); plt.show()

# ============================================================
# 11) RETRAINING ON NEW DATA + GENERALIZATION
# ============================================================
def f1_of(pipe, Xtr, ytr, Xte, yte):
    pipe.fit(Xtr, ytr)
    return precision_recall_fscore_support(yte, pipe.predict(Xte), average="weighted",
                                           zero_division=0)[2]


best_model = models[best_name]

# 12.1 retraining: old data only  vs  old + newer data
cut_old = int(len(train_df) * 0.6)
old, new = train_df.iloc[:cut_old], train_df.iloc[cut_old:]
f1_old = f1_of(make_pipeline(clone(best_model)), old[FEATURES],
               le.transform(old["Availability"]), X_test, y_test)
f1_all = f1_of(make_pipeline(clone(best_model)), X_train, y_train, X_test, y_test)
print(f"\n[Retraining] F1 trained on first 60% of train: {f1_old:.4f}  ->  "
      f"after retraining with newer data: {f1_all:.4f}")

# 12.2 generalization to car parks never seen in training
rng = np.random.RandomState(SEED)
all_lots = df["SystemCodeNumber"].unique()
held_out = rng.choice(all_lots, size=max(2, len(all_lots) // 6), replace=False)
tr_g = train_df[~train_df["SystemCodeNumber"].isin(held_out)]
te_g = test_df[test_df["SystemCodeNumber"].isin(held_out)]
f1_unseen = f1_of(make_pipeline(clone(best_model)), tr_g[FEATURES],
                  le.transform(tr_g["Availability"]), te_g[FEATURES],
                  le.transform(te_g["Availability"]))
print(f"[Generalization] F1 on {len(held_out)} UNSEEN car parks: {f1_unseen:.4f}")

# ============================================================
# 12) SAVE BEST MODEL FOR THE APP
# ============================================================
artifacts = {
    "pipeline": fitted[best_name],
    "label_encoder": le,
    "best_name": best_name,
    "lot_capacity": df.groupby("SystemCodeNumber")["Capacity"].max().to_dict(),
    "results": results_df,
    "thresholds": (LOW_T, MED_T),
}
joblib.dump(artifacts, "parking_artifacts.pkl")
print("\nSaved -> parking_artifacts.pkl  (now run:  streamlit run app.py)")
