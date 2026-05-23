import ast
import pandas as pd
import numpy as np
from datasets import load_dataset


DATASET_ID = "ClemGregArLu/mech_uspto_31k_th"
SPLIT = "train"

TARGET_COL = "mech_smi_min_th"

OUTPUT_FILE = "train_stereochemistry_counts.csv"


def has_TH(s):
    if pd.isna(s):
        return False
    return "TH(" in str(s)


def count_TH(s):
    if pd.isna(s):
        return 0
    return str(s).count("TH(")


def clean_value(x):
    if x is None:
        return "None"
    if isinstance(x, float) and np.isnan(x):
        return "None"
    if str(x).strip() == "":
        return "None"
    return str(x)


def parse_event_types(x):
    """
    Handles event types stored as:
    - list
    - stringified list: "['a', 'b']"
    - simple string: "a"
    - None / NaN
    """
    if x is None:
        return ["None"]

    if isinstance(x, float) and np.isnan(x):
        return ["None"]

    if isinstance(x, list):
        return [str(v) for v in x] if len(x) > 0 else ["None"]

    x_str = str(x).strip()

    if x_str == "" or x_str.lower() == "nan":
        return ["None"]

    try:
        parsed = ast.literal_eval(x_str)
        if isinstance(parsed, list):
            return [str(v) for v in parsed] if len(parsed) > 0 else ["None"]
        return [str(parsed)]
    except Exception:
        return [x_str]


def make_count_table(df, column, section_name):
    counts = (
        df[column]
        .fillna("None")
        .astype(str)
        .value_counts(dropna=False)
        .reset_index()
    )

    counts.columns = ["type", "count"]
    counts["percentage"] = counts["count"] / len(df) * 100
    counts.insert(0, "section", section_name)

    return counts


def main():
    print("Loading dataset...")
    dataset = load_dataset(DATASET_ID, split=SPLIT)

    df = dataset.to_pandas()

    print("Dataset loaded.")
    print("Number of training examples:", len(df))
    print("Columns:")
    print(df.columns.tolist())

    if TARGET_COL not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COL}' not found. "
            f"Available columns: {df.columns.tolist()}"
        )

    # Basic TH information
    df["target_has_TH"] = df[TARGET_COL].apply(has_TH)
    df["n_TH_markers"] = df[TARGET_COL].apply(count_TH)

    summary_tables = []

    # =========================
    # 1. Global TH presence
    # =========================

    th_presence = (
        df["target_has_TH"]
        .value_counts(dropna=False)
        .reset_index()
    )

    th_presence.columns = ["type", "count"]
    th_presence["type"] = th_presence["type"].map({
        True: "target_has_TH",
        False: "target_no_TH"
    })
    th_presence["percentage"] = th_presence["count"] / len(df) * 100
    th_presence.insert(0, "section", "TH_presence")

    summary_tables.append(th_presence)

    # =========================
    # 2. Number of TH markers
    # =========================

    th_marker_counts = (
        df["n_TH_markers"]
        .value_counts(dropna=False)
        .sort_index()
        .reset_index()
    )

    th_marker_counts.columns = ["type", "count"]
    th_marker_counts["type"] = th_marker_counts["type"].apply(
        lambda x: f"{x}_TH_markers"
    )
    th_marker_counts["percentage"] = th_marker_counts["count"] / len(df) * 100
    th_marker_counts.insert(0, "section", "number_of_TH_markers")

    summary_tables.append(th_marker_counts)

    # =========================
    # 3. th_status counts
    # =========================

    if "th_status" in df.columns:
        df["th_status_clean"] = df["th_status"].apply(clean_value)
        th_status_counts = make_count_table(
            df,
            "th_status_clean",
            "th_status"
        )
        summary_tables.append(th_status_counts)
    else:
        print("No th_status column found.")

    # =========================
    # 4. th_event_types as full category
    # =========================

    if "th_event_types" in df.columns:
        df["th_event_types_clean"] = df["th_event_types"].apply(clean_value)

        event_type_full_counts = make_count_table(
            df,
            "th_event_types_clean",
            "th_event_types_full"
        )

        summary_tables.append(event_type_full_counts)

        # =========================
        # 5. Exploded individual event types
        # =========================

        exploded_rows = []

        for _, row in df.iterrows():
            event_types = parse_event_types(row["th_event_types"])
            for event_type in event_types:
                exploded_rows.append(event_type)

        exploded_df = pd.DataFrame({"event_type": exploded_rows})

        event_type_individual_counts = (
            exploded_df["event_type"]
            .value_counts(dropna=False)
            .reset_index()
        )

        event_type_individual_counts.columns = ["type", "count"]
        event_type_individual_counts["percentage"] = (
            event_type_individual_counts["count"] / len(df) * 100
        )
        event_type_individual_counts.insert(
            0,
            "section",
            "th_event_types_individual"
        )

        summary_tables.append(event_type_individual_counts)

    else:
        print("No th_event_types column found.")

    # =========================
    # 6. th_error counts
    # =========================

    if "th_error" in df.columns:
        df["th_error_clean"] = df["th_error"].apply(clean_value)

        th_error_counts = make_count_table(
            df,
            "th_error_clean",
            "th_error"
        )

        summary_tables.append(th_error_counts)
    else:
        print("No th_error column found.")

    # =========================
    # 7. Cross table: th_status vs TH presence
    # =========================

    if "th_status_clean" in df.columns:
        cross_status_TH = (
            df
            .groupby(["th_status_clean", "target_has_TH"], dropna=False)
            .size()
            .reset_index(name="count")
        )

        cross_status_TH["type"] = (
            cross_status_TH["th_status_clean"].astype(str)
            + " | target_has_TH="
            + cross_status_TH["target_has_TH"].astype(str)
        )

        cross_status_TH["percentage"] = (
            cross_status_TH["count"] / len(df) * 100
        )

        cross_status_TH = cross_status_TH[["type", "count", "percentage"]]
        cross_status_TH.insert(0, "section", "th_status_vs_TH_presence")

        summary_tables.append(cross_status_TH)

    # =========================
    # Save final CSV
    # =========================

    final_summary = pd.concat(
        summary_tables,
        ignore_index=True,
        sort=False
    )

    final_summary.to_csv(OUTPUT_FILE, index=False)

    print(f"\nSaved stereochemistry analysis to: {OUTPUT_FILE}")

    print("\nPreview:")
    print(final_summary.head(30))


if __name__ == "__main__":
    main()