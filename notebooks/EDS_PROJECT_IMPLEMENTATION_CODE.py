
# %% Cell 1
from pathlib import Path

for path in Path("/content").iterdir():
    if path.is_file():
        print(path.name)

# %% Cell 2
import numpy as np
import pandas as pd

npz_path = "/content/bodmas.npz"
csv_path = "/content/bodmas_metadata.csv"

with np.load(npz_path, allow_pickle=False) as data:
    X = data["X"]
    y = data["y"]

metadata = pd.read_csv(csv_path)

print("Both files loaded successfully!")

# %% Cell 3
npz_path = "/content/bodmas.npz"

# %% Cell 4
print("Feature matrix shape:", X.shape)
print("Label array shape:", y.shape)
print("Metadata shape:", metadata.shape)

labels, counts = np.unique(y, return_counts=True)
print("\nLabel counts:")
for label, count in zip(labels, counts):
    print(f"Label {label}: {count:,}")

rows_match = len(X) == len(y) == len(metadata)
print("\nRows match:", rows_match)

if rows_match:
    family_labels = metadata["family"].notna().astype(int).to_numpy()
    print("Labels match family entries:",
          np.array_equal(y, family_labels))

print("\nFirst five metadata rows:")
display(metadata.head())

# %% Cell 5
nan_count = 0
inf_count = 0

for start in range(0, len(X), 5000):
    batch = X[start:start + 5000]
    nan_count += int(np.isnan(batch).sum())
    inf_count += int(np.isinf(batch).sum())

timestamps = pd.to_datetime(
    metadata["timestamp"],
    format="mixed",
    errors="coerce",
    utc=True
)

print("Missing feature values:", nan_count)
print("Infinite feature values:", inf_count)
print("Duplicate hashes:", metadata["sha"].duplicated().sum())
print("Invalid timestamps:", timestamps.isna().sum())
print("Chronologically sorted:", timestamps.is_monotonic_increasing)

summary = pd.DataFrame({
    "timestamp": timestamps,
    "label": y
})

print("\nDate coverage by class:")
display(
    summary.groupby("label")["timestamp"].agg(
        samples="size",
        earliest="min",
        latest="max"
    )
)

print("\nMonthly sample counts: 0 = benign, 1 = malware")
display(
    pd.crosstab(
        summary["timestamp"].dt.strftime("%Y-%m"),
        summary["label"]
    ).tail(15)
)

# %% Cell 6
assert len(X) == len(y) == len(metadata)
assert timestamps.notna().all()

train_mask = (timestamps < "2020-05-01").to_numpy()

val_mask = (
    (timestamps >= "2020-05-01") &
    (timestamps < "2020-07-01")
).to_numpy()

test_mask = (timestamps >= "2020-07-01").to_numpy()

assert np.all(
    train_mask.astype(int)
    + val_mask.astype(int)
    + test_mask.astype(int)
    == 1
)

train_idx = np.flatnonzero(train_mask)
val_idx = np.flatnonzero(val_mask)
test_idx = np.flatnonzero(test_mask)

rows = []

for name, idx in [
    ("Training", train_idx),
    ("Validation", val_idx),
    ("Test", test_idx)
]:
    assert set(np.unique(y[idx])) == {0, 1}

    rows.append({
        "Set": name,
        "Total": len(idx),
        "Benign": int((y[idx] == 0).sum()),
        "Malware": int((y[idx] == 1).sum()),
        "Earliest": timestamps.iloc[idx].min(),
        "Latest": timestamps.iloc[idx].max()
    })

split_summary = pd.DataFrame(rows)
display(split_summary)

# %% Cell 7
%pip -q install lightgbm

# %% Cell 8
import time
from lightgbm import LGBMClassifier

baseline = LGBMClassifier(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=31,
    importance_type="gain",
    random_state=42,
    n_jobs=2,
    verbosity=-1
)

X_train = X[train_idx]
y_train = y[train_idx]

start = time.perf_counter()
baseline.fit(X_train, y_train)
training_seconds = time.perf_counter() - start

del X_train

val_prob = baseline.predict_proba(X[val_idx])[:, 1]
y_val = y[val_idx]

print(f"Training time: {training_seconds:.2f} seconds")
print("Features used:", baseline.n_features_in_)

# %% Cell 9
from sklearn.metrics import (
    roc_curve, confusion_matrix, recall_score,
    precision_score, f1_score, roc_auc_score,
    average_precision_score
)

fpr, tpr, thresholds = roc_curve(
    y_val, val_prob, drop_intermediate=False
)

eligible = np.flatnonzero(fpr <= 0.01)
best = eligible[np.argmax(tpr[eligible])]
baseline_threshold = thresholds[best]

val_pred = (val_prob >= baseline_threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_val, val_pred, labels=[0, 1]
).ravel()

print(f"Chosen threshold: {baseline_threshold:.6f}")
print(f"Validation recall: {recall_score(y_val, val_pred):.4%}")
print(f"Validation FPR: {fp / (fp + tn):.4%}")
print(f"Validation precision: {precision_score(y_val, val_pred, zero_division=0):.4%}")
print(f"Validation F1: {f1_score(y_val, val_pred, zero_division=0):.4f}")
print(f"Validation ROC-AUC: {roc_auc_score(y_val, val_prob):.4f}")
print(f"Validation average precision: {average_precision_score(y_val, val_prob):.4f}")
print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

# %% Cell 10
feature_ranking = np.argsort(
    -baseline.feature_importances_, kind="stable"
)

validation_results = [{
    "Features": X.shape[1],
    "Threshold": baseline_threshold,
    "Recall (%)": recall_score(y_val, val_pred) * 100,
    "FPR (%)": fp / (fp + tn) * 100,
    "FP": int(fp),
    "FN": int(fn),
    "Training seconds": training_seconds
}]

reduced_models = {}
selected_features = {}

for k in [50, 100, 250]:
    print(f"Training with {k} features...", flush=True)

    cols = feature_ranking[:k]
    selected_features[k] = cols

    model = LGBMClassifier(**baseline.get_params())

    X_fit = X[np.ix_(train_idx, cols)]

    start = time.perf_counter()
    model.fit(X_fit, y[train_idx])
    fit_seconds = time.perf_counter() - start
    del X_fit

    probabilities = model.predict_proba(
        X[np.ix_(val_idx, cols)]
    )[:, 1]

    rates_fp, rates_tp, cutoffs = roc_curve(
        y_val, probabilities, drop_intermediate=False
    )

    eligible = np.flatnonzero(rates_fp <= 0.01)
    best = eligible[np.argmax(rates_tp[eligible])]
    threshold = cutoffs[best]

    predictions = (probabilities >= threshold).astype(int)
    tn_k, fp_k, fn_k, tp_k = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    reduced_models[k] = {
        "model": model,
        "threshold": threshold
    }

    validation_results.append({
        "Features": k,
        "Threshold": threshold,
        "Recall (%)": recall_score(y_val, predictions) * 100,
        "FPR (%)": fp_k / (fp_k + tn_k) * 100,
        "FP": int(fp_k),
        "FN": int(fn_k),
        "Training seconds": fit_seconds
    })

comparison = pd.DataFrame(validation_results)
display(comparison.round(6))

# %% Cell 11
import joblib
from google.colab import files

checkpoint = {
    "baseline": baseline,
    "baseline_threshold": baseline_threshold,
    "baseline_training_seconds": training_seconds,
    "feature_ranking": feature_ranking,
    "reduced_models": reduced_models,
    "selected_features": selected_features,
    "validation_results": validation_results,
    "train_idx": train_idx,
    "val_idx": val_idx,
    "test_idx": test_idx
}

joblib.dump(
    checkpoint,
    "/content/eds_lightgbm_checkpoint.joblib",
    compress=3
)

comparison.to_csv(
    "/content/lightgbm_validation_results.csv",
    index=False
)

files.download("/content/eds_lightgbm_checkpoint.joblib")
files.download("/content/lightgbm_validation_results.csv")

# %% Cell 12
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
import time

if len(train_idx) > 10000:
    mi_sample_idx, _ = train_test_split(
        train_idx,
        train_size=10000,
        stratify=y[train_idx],
        random_state=42
    )
else:
    mi_sample_idx = train_idx.copy()

mi_scores = np.zeros(X.shape[1], dtype=float)

start = time.perf_counter()

for first in range(0, X.shape[1], 100):
    last = min(first + 100, X.shape[1])
    cols = np.arange(first, last)

    block = X[np.ix_(mi_sample_idx, cols)]
    varying = np.any(block != block[0], axis=0)

    if varying.any():
        mi_scores[cols[varying]] = mutual_info_classif(
            block[:, varying],
            y[mi_sample_idx],
            discrete_features=False,
            n_neighbors=3,
            random_state=42
        )

    print(
        f"Processed {last}/{X.shape[1]} features",
        flush=True
    )

mi_selection_seconds = time.perf_counter() - start
mi_ranking = np.argsort(-mi_scores, kind="stable")

print("\nMI ranking completed!")
print("Training rows used:", len(mi_sample_idx))
print(f"Selection time: {mi_selection_seconds:.2f} seconds")
print("Top 10 feature indices:", mi_ranking[:10])

# %% Cell 13
mi_models = {}
mi_selected_features = {}
mi_validation_results = []

for k in [50, 100, 250]:
    print(f"Training MI model with {k} features...", flush=True)

    cols = mi_ranking[:k]
    mi_selected_features[k] = cols

    model = LGBMClassifier(**baseline.get_params())

    X_fit = X[np.ix_(train_idx, cols)]

    start = time.perf_counter()
    model.fit(X_fit, y[train_idx])
    fit_seconds = time.perf_counter() - start
    del X_fit

    probabilities = model.booster_.predict(
        X[np.ix_(val_idx, cols)],
        num_threads=2
    )

    rates_fp, rates_tp, cutoffs = roc_curve(
        y_val, probabilities, drop_intermediate=False
    )

    eligible = np.flatnonzero(rates_fp <= 0.01)
    best = eligible[np.argmax(rates_tp[eligible])]
    threshold = cutoffs[best]

    predictions = (probabilities >= threshold).astype(int)

    tn_k, fp_k, fn_k, tp_k = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    mi_models[k] = {
        "model": model,
        "threshold": threshold
    }

    mi_validation_results.append({
        "Selector": "Mutual information",
        "Features": k,
        "Threshold": threshold,
        "Recall (%)": recall_score(y_val, predictions) * 100,
        "FPR (%)": fp_k / (fp_k + tn_k) * 100,
        "FP": int(fp_k),
        "FN": int(fn_k),
        "Training seconds": fit_seconds
    })

gain_comparison = pd.DataFrame(validation_results).copy()
gain_comparison["Selector"] = [
    "All features" if k == X.shape[1] else "Gain importance"
    for k in gain_comparison["Features"]
]

mi_comparison = pd.DataFrame(mi_validation_results)

all_validation_comparison = pd.concat(
    [gain_comparison, mi_comparison],
    ignore_index=True
)

display(
    all_validation_comparison[
        ["Selector", "Features", "Recall (%)", "FPR (%)",
         "FP", "FN", "Training seconds", "Threshold"]
    ].round(6)
)

print(f"\nMI selection overhead: {mi_selection_seconds:.2f} seconds")

# %% Cell 14
from sklearn.ensemble import RandomForestClassifier

rf_baseline = RandomForestClassifier(
    n_estimators=200,
    max_features="sqrt",
    min_samples_leaf=1,
    random_state=42,
    n_jobs=2
)

print("Training full-feature Random Forest...", flush=True)

X_fit = X[train_idx]

start = time.perf_counter()
rf_baseline.fit(X_fit, y[train_idx])
rf_training_seconds = time.perf_counter() - start
del X_fit

rf_val_prob = rf_baseline.predict_proba(X[val_idx])[:, 1]

fpr_rf, tpr_rf, thresholds_rf = roc_curve(
    y_val, rf_val_prob, drop_intermediate=False
)

eligible = np.flatnonzero(fpr_rf <= 0.01)
best = eligible[np.argmax(tpr_rf[eligible])]
rf_threshold = thresholds_rf[best]

rf_val_pred = (rf_val_prob >= rf_threshold).astype(int)

tn_rf, fp_rf, fn_rf, tp_rf = confusion_matrix(
    y_val, rf_val_pred, labels=[0, 1]
).ravel()

rf_validation_results = [{
    "Selector": "All features",
    "Features": X.shape[1],
    "Threshold": rf_threshold,
    "Recall (%)": recall_score(y_val, rf_val_pred) * 100,
    "FPR (%)": fp_rf / (fp_rf + tn_rf) * 100,
    "FP": int(fp_rf),
    "FN": int(fn_rf),
    "Training seconds": rf_training_seconds
}]

display(pd.DataFrame(rf_validation_results).round(6))

# %% Cell 15
rf_reduced_models = {}
rf_selected_features = {}
rf_reduced_results = []

rankings = {
    "LightGBM gain": feature_ranking,
    "Mutual information": mi_ranking
}

for selector, ranking in rankings.items():
    for k in [50, 100, 250]:
        print(f"Training RF: {selector}, {k} features...", flush=True)

        cols = ranking[:k]
        model = RandomForestClassifier(**rf_baseline.get_params())

        X_fit = X[np.ix_(train_idx, cols)]

        start = time.perf_counter()
        model.fit(X_fit, y[train_idx])
        fit_seconds = time.perf_counter() - start
        del X_fit

        probabilities = model.predict_proba(
            X[np.ix_(val_idx, cols)]
        )[:, 1]

        rates_fp, rates_tp, cutoffs = roc_curve(
            y_val, probabilities, drop_intermediate=False
        )

        eligible = np.flatnonzero(rates_fp <= 0.01)
        best = eligible[np.argmax(rates_tp[eligible])]
        threshold = cutoffs[best]

        predictions = (probabilities >= threshold).astype(int)
        tn_k, fp_k, fn_k, tp_k = confusion_matrix(
            y_val, predictions, labels=[0, 1]
        ).ravel()

        key = (selector, k)
        rf_reduced_models[key] = {
            "model": model,
            "threshold": threshold
        }
        rf_selected_features[key] = cols.copy()

        rf_reduced_results.append({
            "Selector": selector,
            "Features": k,
            "Threshold": threshold,
            "Recall (%)": recall_score(y_val, predictions) * 100,
            "FPR (%)": fp_k / (fp_k + tn_k) * 100,
            "FP": int(fp_k),
            "FN": int(fn_k),
            "Training seconds": fit_seconds
        })

rf_comparison = pd.concat(
    [
        pd.DataFrame(rf_validation_results),
        pd.DataFrame(rf_reduced_results)
    ],
    ignore_index=True
)

display(rf_comparison.round(6))

# %% Cell 16
import joblib
import sklearn
import lightgbm
from google.colab import files

experiment_checkpoint = {
    "baseline": baseline,
    "baseline_threshold": baseline_threshold,
    "baseline_training_seconds": training_seconds,
    "feature_ranking": feature_ranking,
    "reduced_models": reduced_models,
    "selected_features": selected_features,
    "validation_results": validation_results,

    "mi_ranking": mi_ranking,
    "mi_scores": mi_scores,
    "mi_sample_idx": mi_sample_idx,
    "mi_selection_seconds": mi_selection_seconds,
    "mi_models": mi_models,
    "mi_selected_features": mi_selected_features,
    "mi_validation_results": mi_validation_results,

    "rf_baseline": rf_baseline,
    "rf_threshold": rf_threshold,
    "rf_training_seconds": rf_training_seconds,
    "rf_validation_results": rf_validation_results,
    "rf_reduced_models": rf_reduced_models,
    "rf_selected_features": rf_selected_features,
    "rf_reduced_results": rf_reduced_results,

    "train_idx": train_idx,
    "val_idx": val_idx,
    "test_idx": test_idx,
    "versions": {
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "lightgbm": lightgbm.__version__
    }
}

lgb_table = all_validation_comparison.copy()
lgb_table["Model"] = "LightGBM"

rf_table = rf_comparison.copy()
rf_table["Model"] = "Random Forest"

combined_validation = pd.concat(
    [lgb_table, rf_table], ignore_index=True
)

joblib.dump(
    experiment_checkpoint,
    "/content/eds_all_models_checkpoint.joblib",
    compress=3
)

combined_validation.to_csv(
    "/content/eds_all_validation_results.csv",
    index=False
)

files.download("/content/eds_all_models_checkpoint.joblib")
files.download("/content/eds_all_validation_results.csv")

# %% Cell 17
required = [
    "X", "y", "train_idx", "val_idx", "test_idx",
    "baseline", "reduced_models", "mi_models",
    "rf_baseline", "rf_reduced_models"
]

missing = [name for name in required if name not in globals()]

if missing:
    print("Need to restore:", missing)
else:
    print("Everything is available. Ready for duplicate checking.")

# %% Cell 18
import hashlib
import numpy as np
import pandas as pd

feature_hashes = []

for start in range(0, len(X), 5000):
    block = np.array(
        X[start:start + 5000], copy=True, order="C"
    )

    block[block == 0] = 0

    feature_hashes.extend(
        hashlib.sha256(row.tobytes()).hexdigest()
        for row in block
    )

    print(
        f"Checked {min(start + 5000, len(X))}/{len(X)} rows",
        flush=True
    )

feature_hashes = np.asarray(feature_hashes)

train_hashes = set(feature_hashes[train_idx])
val_hashes = set(feature_hashes[val_idx])
test_hashes = set(feature_hashes[test_idx])

duplicate_summary = pd.DataFrame([
    {
        "Check": "Repeated rows within training",
        "Rows": len(train_idx) - len(train_hashes)
    },
    {
        "Check": "Repeated rows within validation",
        "Rows": len(val_idx) - len(val_hashes)
    },
    {
        "Check": "Repeated rows within test",
        "Rows": len(test_idx) - len(test_hashes)
    },
    {
        "Check": "Validation rows matching training",
        "Rows": sum(
            h in train_hashes for h in feature_hashes[val_idx]
        )
    },
    {
        "Check": "Test rows matching training",
        "Rows": sum(
            h in train_hashes for h in feature_hashes[test_idx]
        )
    },
    {
        "Check": "Test rows matching validation",
        "Rows": sum(
            h in val_hashes for h in feature_hashes[test_idx]
        )
    }
])

display(duplicate_summary)

# %% Cell 19
duplicate_details = pd.DataFrame({
    "feature_hash": feature_hashes,
    "label": y
})

split_names = np.full(len(X), "", dtype=object)
split_names[train_idx] = "Training"
split_names[val_idx] = "Validation"
split_names[test_idx] = "Test"

duplicate_details["Split"] = split_names

repeated = duplicate_details[
    duplicate_details.duplicated("feature_hash", keep=False)
]

duplicate_groups = (
    repeated.groupby(["Split", "feature_hash"])
    .agg(
        Rows=("label", "size"),
        Distinct_labels=("label", "nunique"),
        Benign=("label", lambda s: int((s == 0).sum())),
        Malware=("label", lambda s: int((s == 1).sum()))
    )
    .reset_index()
)

display(
    duplicate_groups[
        ["Split", "Rows", "Distinct_labels", "Benign", "Malware"]
    ]
)

print(
    "Groups with conflicting labels:",
    int((duplicate_groups["Distinct_labels"] > 1).sum())
)

# %% Cell 20
import pickle
import time
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
benchmark_idx = rng.choice(
    val_idx, size=min(5000, len(val_idx)), replace=False
)

models_to_measure = [
    ("LightGBM", "All features", baseline, np.arange(X.shape[1])),
    ("Random Forest", "All features", rf_baseline,
     np.arange(X.shape[1]))
]

for k in [50, 100, 250]:
    models_to_measure.append((
        "LightGBM", "LightGBM gain",
        reduced_models[k]["model"], selected_features[k]
    ))
    models_to_measure.append((
        "LightGBM", "Mutual information",
        mi_models[k]["model"], mi_selected_features[k]
    ))

for key, entry in rf_reduced_models.items():
    selector, k = key
    models_to_measure.append((
        "Random Forest", selector,
        entry["model"], rf_selected_features[key]
    ))

efficiency_rows = []

for model_name, selector, model, cols in models_to_measure:
    batch = X[np.ix_(benchmark_idx, cols)]

    if model_name == "LightGBM":
        def predict_batch():
            return model.booster_.predict(batch, num_threads=2)
    else:
        def predict_batch():
            return model.predict_proba(batch)[:, 1]

    predict_batch()

    durations = []
    for _ in range(5):
        start = time.perf_counter()
        predict_batch()
        durations.append(time.perf_counter() - start)

    median_seconds = float(np.median(durations))

    serialized = pickle.dumps(
        model, protocol=pickle.HIGHEST_PROTOCOL
    )
    size_mib = len(serialized) / (1024 ** 2)
    del serialized

    efficiency_rows.append({
        "Model": model_name,
        "Selector": selector,
        "Features": len(cols),
        "Batch size": len(batch),
        "Median batch time (ms)": median_seconds * 1000,
        "Batch-averaged time (us/sample)":
            median_seconds * 1_000_000 / len(batch),
        "Serialized model (MiB)": size_mib
    })

    del batch
    print(f"Measured {model_name}: {selector}, {len(cols)} features",
          flush=True)

efficiency_table = pd.DataFrame(efficiency_rows)
display(efficiency_table.round(4))

# %% Cell 21
efficiency_table.to_csv("/content/eds_efficiency_results.csv", index=False)
files.download("/content/eds_efficiency_results.csv")

# %% Cell 22
required = [
    "X", "y", "train_idx", "val_idx", "test_idx",
    "baseline", "reduced_models"
]

missing = [name for name in required if name not in globals()]
print("Missing variables:", missing)

# %% Cell 23
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import sklearn
import lightgbm

candidates = list(
    Path("/content").glob("eds_all_models_checkpoint*.joblib")
)

if len(candidates) != 1:
    raise ValueError(
        f"Expected one all-model checkpoint. Found: {candidates}"
    )

checkpoint_path = candidates[0]
print("Loading:", checkpoint_path.name)

with np.load("/content/bodmas.npz", allow_pickle=False) as data:
    X = data["X"]
    y = data["y"]

metadata = pd.read_csv("/content/bodmas_metadata.csv")

restored = joblib.load(checkpoint_path)

print("Saved versions:", restored.get("versions"))
print("Current versions:", {
    "numpy": np.__version__,
    "sklearn": sklearn.__version__,
    "lightgbm": lightgbm.__version__
})

for name, value in restored.items():
    if name != "versions":
        globals()[name] = value

training_seconds = restored["baseline_training_seconds"]
y_val = y[val_idx]

assert len(X) == len(y) == len(metadata)
assert baseline.n_features_in_ == X.shape[1]

print("\nRestored successfully!")
print("Dataset:", X.shape)
print("LightGBM models:", 1 + len(reduced_models) + len(mi_models))
print("Random Forest models:", 1 + len(rf_reduced_models))
print("Split sizes:", len(train_idx), len(val_idx), len(test_idx))

# %% Cell 24
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, confusion_matrix
from lightgbm import LGBMClassifier

stability_rows = []
stability_feature_sets = {}

def evaluate_validation(model, cols):
    probabilities = model.booster_.predict(
        X[np.ix_(val_idx, cols)],
        num_threads=2
    )

    fpr, tpr, thresholds = roc_curve(
        y[val_idx], probabilities,
        drop_intermediate=False
    )

    eligible = np.flatnonzero(fpr <= 0.01)
    best = eligible[np.argmax(tpr[eligible])]
    threshold = thresholds[best]

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y[val_idx], predictions, labels=[0, 1]
    ).ravel()

    return {
        "Recall": 100 * tp / (tp + fn),
        "FPR": 100 * fp / (fp + tn)
    }

for seed in [11, 22, 33, 44, 55]:
    subset_idx, _ = train_test_split(
        train_idx,
        train_size=0.8,
        stratify=y[train_idx],
        random_state=seed
    )

    params = baseline.get_params()
    params["random_state"] = seed

    print(f"Seed {seed}: training full model...", flush=True)

    full_model = LGBMClassifier(**params)
    fit_data = X[subset_idx]
    full_model.fit(fit_data, y[subset_idx])
    del fit_data

    cols = np.argsort(
        -full_model.feature_importances_,
        kind="stable"
    )[:50]

    stability_feature_sets[seed] = cols.copy()

    full_result = evaluate_validation(
        full_model, np.arange(X.shape[1])
    )

    print(f"Seed {seed}: training 50-feature model...", flush=True)

    small_model = LGBMClassifier(**params)
    fit_data = X[np.ix_(subset_idx, cols)]
    small_model.fit(fit_data, y[subset_idx])
    del fit_data

    small_result = evaluate_validation(small_model, cols)

    stability_rows.append({
        "Seed": seed,
        "Training rows": len(subset_idx),
        "Full recall (%)": full_result["Recall"],
        "50-feature recall (%)": small_result["Recall"],
        "Recall loss (percentage points)":
            full_result["Recall"] - small_result["Recall"],
        "Full FPR (%)": full_result["FPR"],
        "50-feature FPR (%)": small_result["FPR"]
    })

    pd.DataFrame(stability_rows).to_csv(
        "/content/eds_stability_results.csv",
        index=False
    )

    np.savez(
        "/content/eds_stability_features.npz",
        **{
            str(s): features
            for s, features in stability_feature_sets.items()
        }
    )

    del full_model, small_model
    print(f"Seed {seed} completed and saved.", flush=True)

stability_table = pd.DataFrame(stability_rows)
display(stability_table.round(6))

# %% Cell 25
from itertools import combinations

overlap_rows = []

for seed_a, seed_b in combinations(stability_feature_sets, 2):
    features_a = set(stability_feature_sets[seed_a])
    features_b = set(stability_feature_sets[seed_b])

    shared = len(features_a & features_b)
    union = len(features_a | features_b)

    overlap_rows.append({
        "Seed A": seed_a,
        "Seed B": seed_b,
        "Shared features": shared,
        "Overlap (%)": shared / 50 * 100,
        "Jaccard similarity": shared / union
    })

feature_stability_table = pd.DataFrame(overlap_rows)

display(feature_stability_table.round(4))

print(
    "Mean shared features:",
    feature_stability_table["Shared features"].mean()
)
print(
    "Mean Jaccard similarity:",
    round(feature_stability_table["Jaccard similarity"].mean(), 4)
)

feature_stability_table.to_csv(
    "/content/eds_feature_stability.csv", index=False
)

from google.colab import files

files.download("/content/eds_stability_results.csv")
files.download("/content/eds_stability_features.npz")
files.download("/content/eds_feature_stability.csv")

# %% Cell 26
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score
)

final_models = {
    "LightGBM — all features": {
        "model": baseline,
        "cols": np.arange(X.shape[1]),
        "threshold": baseline_threshold
    },
    "LightGBM — gain 50": {
        "model": reduced_models[50]["model"],
        "cols": selected_features[50].copy(),
        "threshold": reduced_models[50]["threshold"]
    }
}

test_results = []
test_probabilities = {}
test_predictions = {}
y_test = y[test_idx]

for name, entry in final_models.items():
    probabilities = entry["model"].booster_.predict(
        X[np.ix_(test_idx, entry["cols"])],
        num_threads=2
    )

    predictions = (
        probabilities >= entry["threshold"]
    ).astype(int)

    test_probabilities[name] = probabilities
    test_predictions[name] = predictions

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    test_results.append({
        "Model": name,
        "Features": len(entry["cols"]),
        "Threshold": entry["threshold"],
        "Recall (%)": recall_score(y_test, predictions) * 100,
        "FPR (%)": fp / (fp + tn) * 100,
        "Precision (%)": precision_score(
            y_test, predictions, zero_division=0
        ) * 100,
        "F1": f1_score(y_test, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "Average precision": average_precision_score(
            y_test, probabilities
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    })

test_results_table = pd.DataFrame(test_results)
display(test_results_table.round(6))

test_results_table.to_csv(
    "/content/eds_final_test_results.csv", index=False
)

np.savez_compressed(
    "/content/eds_final_test_predictions.npz",
    row_indices=test_idx,
    labels=y_test,
    full_probabilities=test_probabilities[
        "LightGBM — all features"
    ],
    compact_probabilities=test_probabilities[
        "LightGBM — gain 50"
    ],
    full_predictions=test_predictions[
        "LightGBM — all features"
    ],
    compact_predictions=test_predictions[
        "LightGBM — gain 50"
    ]
)

from google.colab import files
files.download("/content/eds_final_test_results.csv")
files.download("/content/eds_final_test_predictions.npz")

# %% Cell 27
import numpy as np
import pandas as pd

def wilson_interval(successes, total, z=1.959963984540054):
    p = successes / total
    denominator = 1 + z**2 / total

    centre = (p + z**2 / (2 * total)) / denominator
    half_width = (
        z * np.sqrt(
            p * (1 - p) / total
            + z**2 / (4 * total**2)
        ) / denominator
    )

    return 100 * (centre - half_width), 100 * (centre + half_width)

interval_rows = []

for row in test_results:
    recall_low, recall_high = wilson_interval(
        row["TP"], row["TP"] + row["FN"]
    )
    fpr_low, fpr_high = wilson_interval(
        row["FP"], row["FP"] + row["TN"]
    )

    interval_rows.append({
        "Model": row["Model"],
        "Recall (%)": row["Recall (%)"],
        "Recall 95% lower": recall_low,
        "Recall 95% upper": recall_high,
        "FPR (%)": row["FPR (%)"],
        "FPR 95% lower": fpr_low,
        "FPR 95% upper": fpr_high
    })

confidence_table = pd.DataFrame(interval_rows)
display(confidence_table.round(6))

malware_mask = (y_test == 1)

full_correct = test_predictions[
    "LightGBM — all features"
][malware_mask].astype(int)

compact_correct = test_predictions[
    "LightGBM — gain 50"
][malware_mask].astype(int)

differences = full_correct - compact_correct

counts = np.array([
    (differences == -1).sum(),
    (differences == 0).sum(),
    (differences == 1).sum()
])

rng = np.random.default_rng(42)
draws = rng.multinomial(
    len(differences),
    counts / len(differences),
    size=20000
)

bootstrap_losses = (
    (draws[:, 2] - draws[:, 0]) / len(differences) * 100
)

loss_low, loss_high = np.quantile(
    bootstrap_losses, [0.025, 0.975]
)

recall_loss = differences.mean() * 100

print(f"Recall loss: {recall_loss:.6f} percentage points")
print(
    f"Paired bootstrap 95% interval: "
    f"[{loss_low:.6f}, {loss_high:.6f}] percentage points"
)
print("Malware detected only by full model:", counts[2])
print("Malware detected only by compact model:", counts[0])

confidence_table.to_csv(
    "/content/eds_test_confidence_intervals.csv",
    index=False
)

paired_recall_summary = pd.DataFrame([{
    "Recall loss (percentage points)": recall_loss,
    "95% lower": loss_low,
    "95% upper": loss_high,
    "Full-only detections": counts[2],
    "Compact-only detections": counts[0]
}])

paired_recall_summary.to_csv(
    "/content/eds_paired_recall_interval.csv",
    index=False
)

# %% Cell 28
from sklearn.metrics import confusion_matrix

timestamps = pd.to_datetime(
    metadata["timestamp"],
    format="mixed",
    errors="coerce",
    utc=True
)

assert timestamps.notna().all()

test_months = (
    timestamps.iloc[test_idx]
    .dt.strftime("%Y-%m")
    .to_numpy()
)

monthly_rows = []

for name, predictions in test_predictions.items():
    for month in sorted(np.unique(test_months)):
        mask = (test_months == month)

        actual = y_test[mask]
        predicted = predictions[mask]

        tn, fp, fn, tp = confusion_matrix(
            actual, predicted, labels=[0, 1]
        ).ravel()

        benign_count = int(tn + fp)
        malware_count = int(tp + fn)

        monthly_rows.append({
            "Month": month,
            "Model": name,
            "Benign": benign_count,
            "Malware": malware_count,
            "Recall (%)": (
                100 * tp / malware_count
                if malware_count else np.nan
            ),
            "FPR (%)": (
                100 * fp / benign_count
                if benign_count else np.nan
            ),
            "FP": int(fp),
            "FN": int(fn)
        })

monthly_test_table = pd.DataFrame(monthly_rows)

display(
    monthly_test_table.sort_values(
        ["Month", "Model"]
    ).round(6)
)

monthly_test_table.to_csv(
    "/content/eds_monthly_test_results.csv",
    index=False
)

# %% Cell 29
import hashlib
from sklearn.metrics import confusion_matrix

test_feature_hashes = []

for start in range(0, len(test_idx), 5000):
    rows = test_idx[start:start + 5000]
    block = np.array(X[rows], copy=True, order="C")

    block[block == 0] = 0

    test_feature_hashes.extend(
        hashlib.sha256(row.tobytes()).hexdigest()
        for row in block
    )

unique_test_mask = ~pd.Series(
    test_feature_hashes
).duplicated().to_numpy()

print("Original test rows:", len(test_idx))
print("Distinct test feature vectors:", unique_test_mask.sum())
print("Extra repeated rows excluded:", (~unique_test_mask).sum())

sensitivity_rows = []

for name, predictions in test_predictions.items():
    for setting, mask in [
        ("All test rows", np.ones(len(y_test), dtype=bool)),
        ("Distinct feature vectors", unique_test_mask)
    ]:
        actual = y_test[mask]
        predicted = predictions[mask]

        tn, fp, fn, tp = confusion_matrix(
            actual, predicted, labels=[0, 1]
        ).ravel()

        sensitivity_rows.append({
            "Model": name,
            "Evaluation": setting,
            "Samples": int(mask.sum()),
            "Recall (%)": 100 * tp / (tp + fn),
            "FPR (%)": 100 * fp / (fp + tn),
            "FP": int(fp),
            "FN": int(fn)
        })

duplicate_sensitivity_table = pd.DataFrame(sensitivity_rows)
display(duplicate_sensitivity_table.round(6))

duplicate_sensitivity_table.to_csv(
    "/content/eds_test_duplicate_sensitivity.csv",
    index=False
)

# %% Cell 30
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

figure_folder = Path("/content/eds_figures")
figure_folder.mkdir(exist_ok=True)

model_names = [
    "LightGBM — all features",
    "LightGBM — gain 50"
]

short_names = ["All 2,381 features", "Gain-selected 50 features"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

for ax, name, title in zip(axes, model_names, short_names):
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        test_predictions[name],
        labels=[0, 1],
        display_labels=["Benign", "Malware"],
        values_format="d",
        cmap="Blues",
        colorbar=False,
        ax=ax
    )
    ax.set_title(title)

fig.suptitle("Frozen LightGBM models: July–September 2020 test set")
fig.tight_layout()

fig.savefig(
    figure_folder / "01_test_confusion_matrices.png",
    dpi=300, bbox_inches="tight"
)
fig.savefig(
    figure_folder / "01_test_confusion_matrices.pdf",
    bbox_inches="tight"
)
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

for name, label in zip(model_names, short_names):
    subset = monthly_test_table[
        monthly_test_table["Model"] == name
    ].sort_values("Month")

    axes[0].plot(
        subset["Month"], subset["Recall (%)"],
        marker="o", label=label
    )
    axes[1].plot(
        subset["Month"], subset["FPR (%)"],
        marker="o", label=label
    )

axes[0].set_title("Monthly malware recall")
axes[0].set_ylabel("Recall (%)")
axes[0].set_ylim(99.5, 100)
axes[0].text(
    0.02, 0.03, "Recall axis starts at 99.5%",
    transform=axes[0].transAxes, fontsize=9
)

axes[1].set_title("Monthly false-positive rate")
axes[1].set_ylabel("FPR (%)")
axes[1].set_ylim(0, 1.2)
axes[1].axhline(
    1, color="red", linestyle="--",
    label="Validation target: 1%"
)

for ax in axes:
    ax.set_xlabel("Test month")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

fig.suptitle("Monthly test performance with unchanged validation thresholds")
fig.tight_layout()

fig.savefig(
    figure_folder / "02_monthly_test_performance.png",
    dpi=300, bbox_inches="tight"
)
fig.savefig(
    figure_folder / "02_monthly_test_performance.pdf",
    bbox_inches="tight"
)
plt.show()

print("Figures saved in:", figure_folder)

# %% Cell 31
import matplotlib.pyplot as plt
from pathlib import Path

figure_folder = Path("/content/eds_figures")
figure_folder.mkdir(exist_ok=True)

lgb_gain = pd.DataFrame(validation_results)
lgb_mi = pd.DataFrame(mi_validation_results)

rf_full = pd.DataFrame(rf_validation_results)
rf_reduced = pd.DataFrame(rf_reduced_results)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)

plot_settings = [
    (
        axes[0],
        "LightGBM",
        lgb_gain[lgb_gain["Features"] != X.shape[1]],
        lgb_mi,
        lgb_gain[lgb_gain["Features"] == X.shape[1]]
    ),
    (
        axes[1],
        "Random Forest",
        rf_reduced[
            rf_reduced["Selector"] == "LightGBM gain"
        ],
        rf_reduced[
            rf_reduced["Selector"] == "Mutual information"
        ],
        rf_full
    )
]

for ax, title, gain_data, mi_data, full_data in plot_settings:
    for table, label in [
        (gain_data, "LightGBM gain selection"),
        (mi_data, "Mutual information selection")
    ]:
        table = table.sort_values("Features")
        ax.plot(
            table["Features"],
            table["Recall (%)"],
            marker="o",
            label=label
        )

    full_recall = float(full_data["Recall (%)"].iloc[0])

    ax.axhline(
        full_recall,
        linestyle="--",
        color="black",
        label="All 2,381 features"
    )

    ax.set_title(title)
    ax.set_xlabel("Selected feature count")
    ax.set_xticks([50, 100, 250])
    ax.set_ylim(99.2, 100.05)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

axes[0].set_ylabel("Validation malware recall (%)")

fig.suptitle(
    "Feature-count comparison at validation-selected thresholds\n"
    "Observed validation FPR ≤ 1%; recall axis starts at 99.2%"
)
fig.tight_layout()

for extension in ["png", "pdf"]:
    fig.savefig(
        figure_folder / f"03_feature_count_validation.{extension}",
        dpi=300,
        bbox_inches="tight"
    )

plt.show()

# %% Cell 32
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

seed_labels = stability_table["Seed"].astype(str)

axes[0].plot(
    seed_labels,
    stability_table["Full recall (%)"],
    marker="o",
    label="All 2,381 features"
)
axes[0].plot(
    seed_labels,
    stability_table["50-feature recall (%)"],
    marker="o",
    label="Gain-selected 50 features"
)
axes[0].set_title("Validation recall across training subsets")
axes[0].set_xlabel("Subset seed")
axes[0].set_ylabel("Recall (%)")
axes[0].set_ylim(99.5, 100)
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.25)

axes[1].bar(
    seed_labels,
    stability_table["Recall loss (percentage points)"],
    color="steelblue"
)
axes[1].axhline(
    0.5, color="red", linestyle="--",
    label="Planned tolerance: 0.5 percentage points"
)
axes[1].set_title("Full-model recall minus compact-model recall")
axes[1].set_xlabel("Subset seed")
axes[1].set_ylabel("Recall loss (percentage points)")
axes[1].set_ylim(0, 0.55)
axes[1].legend(fontsize=8)
axes[1].grid(axis="y", alpha=0.25)

fig.suptitle(
    "Training-subset sensitivity: five overlapping 80% subsets\n"
    "Validation thresholds selected separately; left axis starts at 99.5%"
)
fig.tight_layout()

for extension in ["png", "pdf"]:
    fig.savefig(
        figure_folder / f"04_training_subset_stability.{extension}",
        dpi=300,
        bbox_inches="tight"
    )

plt.show()

# %% Cell 33
from pathlib import Path
import zipfile
from google.colab import files

root = Path("/content")
archive_path = root / "eds_results_and_figures.zip"

output_paths = set(root.glob("eds_*.csv"))
output_paths.update(root.glob("eds_stability_*.npz"))
output_paths.update(root.glob("eds_final_test_predictions.npz"))
output_paths.update((root / "eds_figures").glob("*.png"))
output_paths.update((root / "eds_figures").glob("*.pdf"))

with zipfile.ZipFile(
    archive_path, "w", compression=zipfile.ZIP_DEFLATED
) as archive:
    for path in sorted(output_paths):
        archive.write(
            path,
            arcname=str(path.relative_to(root))
        )

print("Files included:")
for path in sorted(output_paths):
    print(path.name)

files.download(str(archive_path))

# %% Cell 34
lgb_gain = pd.DataFrame(validation_results).copy()
lgb_gain["Selector"] = np.where(
    lgb_gain["Features"] == X.shape[1],
    "All features",
    "LightGBM gain"
)

lgb_mi = pd.DataFrame(mi_validation_results).copy()

lgb_table = pd.concat(
    [lgb_gain, lgb_mi], ignore_index=True
)
lgb_table["Model"] = "LightGBM"

rf_table = pd.concat(
    [
        pd.DataFrame(rf_validation_results),
        pd.DataFrame(rf_reduced_results)
    ],
    ignore_index=True
)
rf_table["Model"] = "Random Forest"

combined_validation = pd.concat(
    [lgb_table, rf_table], ignore_index=True
)

combined_validation.to_csv(
    "/content/eds_all_validation_results.csv",
    index=False
)

print("Validation configurations saved:", len(combined_validation))

from pathlib import Path

efficiency_path = Path("/content/eds_efficiency_results.csv")

if efficiency_path.exists():
    print("Efficiency CSV is available.")
elif "efficiency_table" in globals():
    efficiency_table.to_csv(efficiency_path, index=False)
    print("Efficiency CSV saved from memory.")
else:
    print("Efficiency CSV needs restoring from your Downloads folder.")

# %% Cell 35

