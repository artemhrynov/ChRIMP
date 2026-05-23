import pandas as pd
import numpy as np

# Change this to your file name
CSV_FILE = "/home/artemhrynov/projects/ChRIMP/test_predictions_chrimp.csv"

TARGET_COL = "target"
PREDICTION_COL = "prediction"

results = pd.read_csv(CSV_FILE)

def normalize_text(s):
    if pd.isna(s):
        return ""
    return str(s).strip()

def has_TH(s):
    if pd.isna(s):
        return False
    return "TH(" in str(s)

# Recompute basic columns
results["target_norm"] = results[TARGET_COL].apply(normalize_text)
results["prediction_norm"] = results[PREDICTION_COL].apply(normalize_text)

results["exact_match"] = results["target_norm"] == results["prediction_norm"]

results["target_has_TH"] = results[TARGET_COL].apply(has_TH)
results["prediction_has_TH"] = results[PREDICTION_COL].apply(has_TH)

# =========================
# 1. Global match accuracy
# =========================

global_summary = pd.DataFrame([{
    "total_examples": len(results),
    "n_correct": int(results["exact_match"].sum()),
    "n_wrong": int((~results["exact_match"]).sum()),
    "exact_match_accuracy": results["exact_match"].mean(),
    "exact_match_accuracy_percent": results["exact_match"].mean() * 100,
}])

# =========================
# 2. TH() metrics
# =========================

targets_with_TH = results["target_has_TH"].sum()
predictions_with_TH = results["prediction_has_TH"].sum()

true_positive_TH = (
    results["target_has_TH"] &
    results["prediction_has_TH"]
).sum()

missing_TH = (
    results["target_has_TH"] &
    ~results["prediction_has_TH"]
).sum()

extra_TH = (
    ~results["target_has_TH"] &
    results["prediction_has_TH"]
).sum()

th_recall = true_positive_TH / targets_with_TH if targets_with_TH > 0 else np.nan
th_precision = true_positive_TH / predictions_with_TH if predictions_with_TH > 0 else np.nan

th_f1 = (
    2 * th_precision * th_recall / (th_precision + th_recall)
    if th_precision + th_recall > 0
    else np.nan
)

th_summary = pd.DataFrame([{
    "targets_with_TH": int(targets_with_TH),
    "predictions_with_TH": int(predictions_with_TH),
    "true_positive_TH": int(true_positive_TH),
    "missing_TH_errors": int(missing_TH),
    "extra_TH_errors": int(extra_TH),
    "TH_recall": th_recall,
    "TH_recall_percent": th_recall * 100,
    "TH_precision": th_precision,
    "TH_precision_percent": th_precision * 100,
    "TH_F1": th_f1,
    "TH_F1_percent": th_f1 * 100,
}])

# =========================
# 3. Chiral vs non-chiral accuracy
# =========================

chiral = results[results["target_has_TH"]]
non_chiral = results[~results["target_has_TH"]]

chiral_summary = pd.DataFrame([
    {
        "category": "chiral_target_has_TH",
        "n_examples": len(chiral),
        "n_correct": int(chiral["exact_match"].sum()),
        "n_wrong": int((~chiral["exact_match"]).sum()),
        "exact_match_accuracy": chiral["exact_match"].mean() if len(chiral) > 0 else np.nan,
        "exact_match_accuracy_percent": chiral["exact_match"].mean() * 100 if len(chiral) > 0 else np.nan,
    },
    {
        "category": "non_chiral_target_no_TH",
        "n_examples": len(non_chiral),
        "n_correct": int(non_chiral["exact_match"].sum()),
        "n_wrong": int((~non_chiral["exact_match"]).sum()),
        "exact_match_accuracy": non_chiral["exact_match"].mean() if len(non_chiral) > 0 else np.nan,
        "exact_match_accuracy_percent": non_chiral["exact_match"].mean() * 100 if len(non_chiral) > 0 else np.nan,
    },
])

# =========================
# 4. Accuracy by TH status
# =========================

if "th_status" in results.columns:
    status_summary = (
        results
        .groupby("th_status", dropna=False)
        .agg(
            n_examples=("exact_match", "size"),
            n_correct=("exact_match", "sum"),
            exact_match_accuracy=("exact_match", "mean"),
            target_has_TH_rate=("target_has_TH", "mean"),
            prediction_has_TH_rate=("prediction_has_TH", "mean"),
        )
        .reset_index()
        .sort_values("n_examples", ascending=False)
    )

    status_summary["exact_match_accuracy_percent"] = (
        status_summary["exact_match_accuracy"] * 100
    )
else:
    status_summary = pd.DataFrame([{
        "message": "No th_status column found in the CSV."
    }])

# =========================
# 5. Accuracy by TH event types
# =========================

if "th_event_types" in results.columns:
    event_summary = (
        results
        .groupby("th_event_types", dropna=False)
        .agg(
            n_examples=("exact_match", "size"),
            n_correct=("exact_match", "sum"),
            exact_match_accuracy=("exact_match", "mean"),
            target_has_TH_rate=("target_has_TH", "mean"),
            prediction_has_TH_rate=("prediction_has_TH", "mean"),
        )
        .reset_index()
        .sort_values("n_examples", ascending=False)
    )

    event_summary["exact_match_accuracy_percent"] = (
        event_summary["exact_match_accuracy"] * 100
    )
else:
    event_summary = pd.DataFrame([{
        "message": "No th_event_types column found in the CSV."
    }])

# =========================
# Save only one CSV output file
# =========================

OUTPUT_FILE = "analysis_summary.csv"

# Add section labels
global_summary.insert(0, "section", "global_accuracy")
th_summary.insert(0, "section", "TH_metrics")
chiral_summary.insert(0, "section", "chiral_vs_non_chiral")
status_summary.insert(0, "section", "by_th_status")
event_summary.insert(0, "section", "by_th_event_types")

# Combine all summaries into one CSV-friendly table
combined_summary = pd.concat(
    [
        global_summary,
        th_summary,
        chiral_summary,
        status_summary,
        event_summary,
    ],
    ignore_index=True,
    sort=False
)

combined_summary.to_csv(OUTPUT_FILE, index=False)

print(f"Saved only this file: {OUTPUT_FILE}")

# =========================
# Save a separate inspection file
# =========================

INSPECTION_FILE = "inspection_examples.csv"

inspection_rows = []

def add_inspection_rows(df, category):
    temp = df.copy()
    temp.insert(0, "error_category", category)
    inspection_rows.append(temp)

# 1. All wrong predictions
wrong_predictions = results[~results["exact_match"]].copy()

# 2. Target has TH(), prediction does not
missing_TH_errors = results[
    (results["target_has_TH"]) &
    (~results["prediction_has_TH"])
].copy()

# 3. Prediction has TH(), target does not
extra_TH_errors = results[
    (~results["target_has_TH"]) &
    (results["prediction_has_TH"])
].copy()

# 4. Both have TH(), but full string is still wrong
wrong_with_TH_both = results[
    (results["target_has_TH"]) &
    (results["prediction_has_TH"]) &
    (~results["exact_match"])
].copy()

add_inspection_rows(wrong_predictions, "wrong_prediction")
add_inspection_rows(missing_TH_errors, "missing_TH")
add_inspection_rows(extra_TH_errors, "extra_TH")
add_inspection_rows(wrong_with_TH_both, "wrong_with_TH_in_both")

inspection_df = pd.concat(inspection_rows, ignore_index=True, sort=False)

# Keep only useful columns if they exist
useful_cols = [
    "error_category",
    "input",
    "target",
    "prediction",
    "exact_match",
    "target_has_TH",
    "prediction_has_TH",
    "th_status",
    "th_event_types",
    "th_error",
]

useful_cols = [col for col in useful_cols if col in inspection_df.columns]

inspection_df = inspection_df[useful_cols]

inspection_df.to_csv(INSPECTION_FILE, index=False)

print(f"Saved inspection file: {INSPECTION_FILE}")