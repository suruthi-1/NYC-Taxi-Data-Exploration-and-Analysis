"""
nyc_taxi_analysis.py  -  NYC Taxi Data Exploration and Analysis (ONE FILE, Python 3.13)

All seven project stages are in this single file, one function per stage:
  1  Load, inspect and combine the three monthly Parquet files
  2  Clean the data (12 documented rules) and write outputs/cleaning_log.csv
  3  Feature engineering and taxi-zone join
  4  Exploratory data analysis: 10 charts in outputs/charts
  5  Three hypothesis tests with effect sizes
  6  Baseline fare-prediction model (cross-validation, RMSE vs naive baselines)
  7  One-page PDF report (outputs/summary_report.pdf), README results, LinkedIn text
  8  Animated taxi SIMULATION window (uses your real data from stage 3)

HOW TO RUN (Command Prompt, from the project folder):
  python nyc_taxi_analysis.py          runs ALL stages, then opens the simulation window
  python nyc_taxi_analysis.py 4        runs only stage 4
  python nyc_taxi_analysis.py 4 5 6    runs stages 4, 5 and 6
  python nyc_taxi_analysis.py 8        opens only the simulation (needs stage 3 done first)
  python nyc_taxi_analysis.py 8 --save saves the simulation as outputs\taxi_simulation.gif

SIMULATION CONTROLS (stage 8 window)
  Hour slider / Taxis slider, Space = pause, A = run through the day, R = reset counters

FOLDERS: keep this file in the project folder (NYC_Taxi_Data_Exploration).
It reads the data from the 'dataset' folder and writes to the 'outputs' folder.
Required files in 'dataset': yellow_tripdata_2025-01/02/03.parquet and taxi_zone_lookup.csv
"""

import csv
import json
import pickle
import sys
import textwrap
import time
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
from matplotlib.widgets import Button, Slider
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

INTERACTIVE_BACKEND = matplotlib.get_backend()   # remembered for the simulation window (stage 8)

# ---------------------------------------------------------------
# Folders (the file may sit in the project folder or in a 'scripts' sub-folder)
# ---------------------------------------------------------------
PROJECT = Path(__file__).resolve().parent
if PROJECT.name.lower() == "scripts":
    PROJECT = PROJECT.parent
DATA_DIR = PROJECT / "dataset"
OUT_DIR = PROJECT / "outputs"
OUT_DIR.mkdir(exist_ok=True)
(OUT_DIR / "charts").mkdir(exist_ok=True)


def save_results(section, data):
    """Store results in outputs/results.json so later stages can reuse them."""
    path = OUT_DIR / "results.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    results[section] = data
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")


def log_runtime(script_name, seconds):
    """Record how long each stage took in outputs/runtime_log.csv."""
    path = OUT_DIR / "runtime_log.csv"
    rows = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows[row["script"]] = row["seconds"]
    rows[script_name] = f"{seconds:.1f}"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["script", "seconds"])
        for name in sorted(rows):
            writer.writerow([name, rows[name]])


# ====================================================================
# STAGE 1: Load the three monthly Parquet files, inspect them and combine them
# ====================================================================
def stage_1():
    """Load the three monthly Parquet files, inspect them and combine them."""
    START_TIME = time.time()

    # ---------------------------------------------------------------
    # Folder paths (work no matter where you run the script from)
    # ---------------------------------------------------------------

    MONTH_FILES = [
        DATA_DIR / "yellow_tripdata_2025-01.parquet",
        DATA_DIR / "yellow_tripdata_2025-02.parquet",
        DATA_DIR / "yellow_tripdata_2025-03.parquet",
    ]
    ZONE_FILE = DATA_DIR / "taxi_zone_lookup.csv"
    COMBINED_FILE = OUT_DIR / "combined_raw_taxi_q1_2025.parquet"

    # Only the columns needed for this project (saves a lot of memory)
    COLUMNS_TO_KEEP = [
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "passenger_count",
        "trip_distance",
        "RatecodeID",
        "PULocationID",
        "DOLocationID",
        "payment_type",
        "fare_amount",
        "tip_amount",
        "tolls_amount",
        "total_amount",
    ]


    # ---------------------------------------------------------------
    # Small helper functions (same in every script)
    # ---------------------------------------------------------------
    def shrink_types(df):
        """Use smaller data types. Same information, much less memory."""
        for col in ["PULocationID", "DOLocationID", "payment_type"]:
            df[col] = pd.to_numeric(df[col], downcast="integer")
        for col in ["passenger_count", "RatecodeID", "trip_distance", "fare_amount",
                    "tip_amount", "tolls_amount", "total_amount"]:
            df[col] = df[col].astype("float32")
        return df


    def mb(df):
        return df.memory_usage(deep=True).sum() / 1024 ** 2


    # ---------------------------------------------------------------
    # 1. Check that the files exist
    # ---------------------------------------------------------------
    print("=" * 70)
    print("STEP 1: Checking dataset files")
    print("=" * 70)
    missing_files = [p.name for p in MONTH_FILES + [ZONE_FILE] if not p.exists()]
    if missing_files:
        print("ERROR: these files are missing from the 'dataset' folder:")
        for name in missing_files:
            print("   -", name)
        print("Download them first (see README.md, Step 3) and run this script again.")
        sys.exit(1)
    print("All 4 dataset files found.")

    # ---------------------------------------------------------------
    # 2. Load each month
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 2: Loading monthly files (only needed columns, smaller types)")
    print("=" * 70)
    frames = []
    rows_per_month = {}
    for path in MONTH_FILES:
        try:
            month_df = pd.read_parquet(path, columns=COLUMNS_TO_KEEP)
        except Exception as error:
            print(f"ERROR reading {path.name}: {error}")
            print("Check that the file downloaded completely and has the standard TLC columns.")
            sys.exit(1)
        before = mb(month_df)
        month_df = shrink_types(month_df)
        after = mb(month_df)
        rows_per_month[path.name] = int(len(month_df))
        print(f"{path.name}: {len(month_df):>10,} rows | memory {before:7.1f} MB -> {after:7.1f} MB")
        frames.append(month_df)

    # ---------------------------------------------------------------
    # 3. Combine
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 3: Combining the three months")
    print("=" * 70)
    df = pd.concat(frames, ignore_index=True)
    del frames  # free memory
    total_rows = len(df)
    print(f"Combined dataset: {total_rows:,} rows x {df.shape[1]} columns")
    print(f"Memory used: {mb(df):,.1f} MB")
    if total_rows < 1_000_000:
        print("WARNING: fewer than one million rows. Check that all three files are the full monthly files.")

    # ---------------------------------------------------------------
    # 4. Inspect
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 4: Inspecting the data")
    print("=" * 70)
    print("\nColumn names and data types:")
    print(df.dtypes.to_string())

    duplicates = int(df.duplicated().sum())
    print(f"\nExact duplicate rows: {duplicates:,}")

    profile = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(3),
        "unique_values": df.nunique(),
    })
    profile.index.name = "column"
    profile.to_csv(OUT_DIR / "data_profile_raw.csv", encoding="utf-8")
    print("\nMissing values and unique values per column:")
    print(profile.to_string())

    print("\nDescriptive statistics (numeric columns):")
    print(df.select_dtypes("number").describe().T.round(2).to_string())

    print("\nPayment type counts (1=Credit card, 2=Cash, 3=No charge, 4=Dispute, 0=Flex fare):")
    print(df["payment_type"].value_counts().to_string())
    print("\nPassenger count (top values):")
    print(df["passenger_count"].value_counts(dropna=False).head(8).to_string())
    print("\nTimestamp range in raw data:")
    print("  earliest pickup:", df["tpep_pickup_datetime"].min())
    print("  latest pickup  :", df["tpep_pickup_datetime"].max())

    # ---------------------------------------------------------------
    # 5. Save combined file
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 5: Saving combined Parquet file")
    print("=" * 70)
    df.to_parquet(COMBINED_FILE, index=False)
    print("Saved:", COMBINED_FILE)

    zones = pd.read_csv(ZONE_FILE)
    print(f"\nTaxi zone lookup: {len(zones)} zones, columns = {list(zones.columns)}")

    save_results("load", {
        "rows_per_month": rows_per_month,
        "total_rows": int(total_rows),
        "columns_kept": COLUMNS_TO_KEEP,
        "memory_mb": round(float(mb(df)), 1),
        "duplicate_rows_raw": duplicates,
    })

    elapsed = time.time() - START_TIME
    log_runtime("01_load_data", elapsed)
    print(f"\nScript finished in {elapsed:.1f} seconds.")


# ====================================================================
# STAGE 2: Apply the 12 cleaning rules and write outputs/cleaning_log.csv
# ====================================================================
def stage_2():
    """Apply the 12 cleaning rules and write outputs/cleaning_log.csv."""
    START_TIME = time.time()

    RAW_FILE = OUT_DIR / "combined_raw_taxi_q1_2025.parquet"
    CLEAN_FILE = OUT_DIR / "cleaned_taxi_q1_2025.parquet"
    REMOVED_FILE = OUT_DIR / "removed_records_taxi_q1_2025.parquet"
    LOG_FILE = OUT_DIR / "cleaning_log.csv"

    # ---------------------------------------------------------------
    # Cleaning settings (change them here if you want different limits)
    # ---------------------------------------------------------------
    DATA_START = pd.Timestamp("2025-01-01")        # first valid pickup time
    DATA_END = pd.Timestamp("2025-04-01")          # pickups must be BEFORE this
    MAX_DURATION_MIN = 24 * 60                     # a trip cannot last more than 24 hours
    MAX_SPEED_MPH = 80                             # faster than this is not realistic in NYC
    OUTLIER_QUANTILE = 0.999                       # extreme-outlier cut-off (99.9th percentile)

    REQUIRED_FIELDS = ["trip_distance", "fare_amount", "tip_amount",
                       "PULocationID", "DOLocationID", "payment_type"]


    # ---------------------------------------------------------------
    # 1. Load the combined raw data
    # ---------------------------------------------------------------
    print("=" * 70)
    print("STEP 1: Loading combined raw data")
    print("=" * 70)
    if not RAW_FILE.exists():
        print("ERROR: run stage 1 first (python nyc_taxi_analysis.py 1).")
        sys.exit(1)

    df = pd.read_parquet(RAW_FILE)
    ORIGINAL_COLUMNS = list(df.columns)
    original_rows = len(df)
    print(f"Rows loaded: {original_rows:,}")

    # Helper columns used by the rules (trip length in minutes and average speed)
    duration_min = (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds() / 60
    hours = duration_min / 60
    df["trip_duration_min"] = duration_min.astype("float32")
    df["speed_mph"] = (df["trip_distance"] / hours.where(hours > 0)).astype("float32")
    del duration_min, hours

    stats_columns = ["trip_distance", "fare_amount", "tip_amount", "trip_duration_min"]
    before_stats = df[stats_columns].describe(percentiles=[0.01, 0.5, 0.99]).T
    before_stats.insert(0, "stage", "before_cleaning")


    # ---------------------------------------------------------------
    # 2. Define the cleaning rules
    #    Each rule returns: (True/False for every row, short note)
    # ---------------------------------------------------------------
    def rule_missing_fields(d, kept):
        return d[REQUIRED_FIELDS].isna().any(axis=1), "Required: " + ", ".join(REQUIRED_FIELDS)


    def rule_invalid_timestamps(d, kept):
        pickup = d["tpep_pickup_datetime"]
        dropoff = d["tpep_dropoff_datetime"]
        bad = pickup.isna() | dropoff.isna() | (pickup < DATA_START) | (pickup >= DATA_END)
        return bad, "Valid pickup window: 2025-01-01 to 2025-03-31"


    def rule_duplicates(d, kept):
        return d.duplicated(subset=ORIGINAL_COLUMNS, keep="first"), "First copy is kept"


    def rule_bad_fare(d, kept):
        return d["fare_amount"] <= 0, "fare_amount <= 0"


    def rule_bad_distance(d, kept):
        return d["trip_distance"] <= 0, "trip_distance <= 0"


    def rule_bad_duration(d, kept):
        dur = d["trip_duration_min"]
        return (dur <= 0) | (dur > MAX_DURATION_MIN), f"Valid duration: >0 and <= {MAX_DURATION_MIN} min"


    def rule_zero_passengers(d, kept):
        return d["passenger_count"] == 0, "Missing passenger_count is kept (not used in the analysis)"


    def rule_bad_speed(d, kept):
        return d["speed_mph"] > MAX_SPEED_MPH, f"Average speed > {MAX_SPEED_MPH} mph"


    def rule_bad_tip(d, kept):
        negative = d["tip_amount"] < 0
        cash_tip = (d["payment_type"] == 2) & (d["tip_amount"] > 0)
        return negative | cash_tip, "tip < 0, or cash trip with a recorded tip (cash tips are not recorded by TLC)"


    def make_outlier_rule(column, label):
        def rule(d, kept):
            limit = float(d.loc[kept, column].quantile(OUTLIER_QUANTILE))
            return d[column] > limit, f"{label} > {limit:,.2f} (99.9th percentile of remaining rows)"
        return rule


    RULES = [
        ("R01_missing_required_fields", "Invalid",
         "Rows missing a key value cannot be analysed or modelled.", rule_missing_fields),
        ("R02_invalid_timestamps", "Invalid",
         "Trips with missing times or pickup dates outside Jan-Mar 2025 are data errors.", rule_invalid_timestamps),
        ("R03_duplicate_records", "Invalid",
         "Exact duplicate rows would be counted twice in demand and fare statistics.", rule_duplicates),
        ("R04_zero_or_negative_fare", "Invalid",
         "A taxi fare must be positive; zero/negative values are voids, refunds or errors.", rule_bad_fare),
        ("R05_zero_or_negative_distance", "Invalid",
         "A completed paid trip must have travelled some distance.", rule_bad_distance),
        ("R06_invalid_duration", "Invalid",
         "Drop-off before/at pickup, or more than 24 hours, is physically impossible/unreliable.", rule_bad_duration),
        ("R07_zero_passengers", "Invalid",
         "A paid trip with zero passengers is a data-entry error.", rule_zero_passengers),
        ("R08_unrealistic_speed", "Invalid",
         "Average speeds above the limit cannot happen in city taxis.", rule_bad_speed),
        ("R09_invalid_tip", "Invalid",
         "Negative tips, or tips on cash trips, are recording errors.", rule_bad_tip),
        ("R10_fare_outlier", "Outlier (unusual, maybe real)",
         "Extremely high fares distort averages and model training.", make_outlier_rule("fare_amount", "fare")),
        ("R11_distance_outlier", "Outlier (unusual, maybe real)",
         "Extremely long distances distort averages and model training.", make_outlier_rule("trip_distance", "distance")),
        ("R12_duration_outlier", "Outlier (unusual, maybe real)",
         "Extremely long durations distort averages and model training.", make_outlier_rule("trip_duration_min", "duration")),
    ]

    # ---------------------------------------------------------------
    # 3. Apply the rules one by one (first rule to catch a row wins)
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 2: Applying cleaning rules")
    print("=" * 70)

    removed_by = np.zeros(len(df), dtype=np.int8)   # 0 = kept, otherwise the rule number
    log_rows = []
    rows_remaining = original_rows

    for number, (name, rule_type, why, function) in enumerate(RULES, start=1):
        still_kept = removed_by == 0
        flagged, note = function(df, still_kept)
        flagged = np.asarray(flagged, dtype=bool)
        new_removed = flagged & still_kept
        removed_by[new_removed] = number

        rows_before = rows_remaining
        rows_removed = int(new_removed.sum())
        rows_remaining = rows_before - rows_removed

        log_rows.append({
            "step": number,
            "rule": name,
            "type": rule_type,
            "why_needed": why,
            "rule_detail": note,
            "rows_flagged_total": int(flagged.sum()),
            "rows_removed_unique": rows_removed,
            "rows_before": rows_before,
            "rows_after": rows_remaining,
            "pct_of_original_removed": round(rows_removed / original_rows * 100, 4),
        })
        print(f"{name:<32} flagged {int(flagged.sum()):>10,} | newly removed {rows_removed:>10,} | remaining {rows_remaining:>11,}")

    # ---------------------------------------------------------------
    # 4. Save removed rows and cleaned data
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 3: Saving cleaned data and removed records")
    print("=" * 70)
    rule_names = np.array(["kept"] + [r[0] for r in RULES])
    is_removed = removed_by > 0

    removed_df = df.loc[is_removed].copy()
    removed_df["reject_rule"] = rule_names[removed_by[is_removed]]
    removed_df.to_parquet(REMOVED_FILE, index=False)
    print(f"Removed records saved: {len(removed_df):,} rows -> {REMOVED_FILE.name}")
    del removed_df

    df = df.loc[~is_removed].reset_index(drop=True)
    cleaned_rows = len(df)
    removed_total = original_rows - cleaned_rows
    assert removed_total == int((removed_by > 0).sum()), "Row counts do not add up!"
    assert sum(r["rows_removed_unique"] for r in log_rows) == removed_total, "Log does not add up!"

    # ---------------------------------------------------------------
    # 5. Watch-list: unusual rows that are KEPT (not removed)
    # ---------------------------------------------------------------
    watch_items = [
        ("W1_very_slow_trips_kept", "Average speed under 1 mph (heavy traffic or waiting) - plausible, kept.",
         int((df["speed_mph"] < 1).sum())),
        ("W2_tip_larger_than_fare_kept", "Credit-card tip bigger than the fare - unusual but possible, kept.",
         int(((df["payment_type"] == 1) & (df["tip_amount"] > df["fare_amount"])).sum())),
        ("W3_missing_passenger_count_kept", "passenger_count is empty - not used in analysis, kept.",
         int(df["passenger_count"].isna().sum())),
    ]
    for name, note, count in watch_items:
        log_rows.append({
            "step": "", "rule": name, "type": "Flagged only (kept)", "why_needed": note,
            "rule_detail": "", "rows_flagged_total": count, "rows_removed_unique": 0,
            "rows_before": cleaned_rows, "rows_after": cleaned_rows, "pct_of_original_removed": 0,
        })

    log_rows.append({
        "step": "", "rule": "TOTAL", "type": "Summary", "why_needed": "All rules combined",
        "rule_detail": "", "rows_flagged_total": "", "rows_removed_unique": removed_total,
        "rows_before": original_rows, "rows_after": cleaned_rows,
        "pct_of_original_removed": round(removed_total / original_rows * 100, 4),
    })
    pd.DataFrame(log_rows).to_csv(LOG_FILE, index=False, encoding="utf-8")
    print("Cleaning log saved:", LOG_FILE)

    df.to_parquet(CLEAN_FILE, index=False)
    print("Cleaned data saved:", CLEAN_FILE.name)

    # Before / after descriptive statistics
    after_stats = df[stats_columns].describe(percentiles=[0.01, 0.5, 0.99]).T
    after_stats.insert(0, "stage", "after_cleaning")
    pd.concat([before_stats, after_stats]).round(3).to_csv(
        OUT_DIR / "descriptive_stats_before_after.csv", index_label="column", encoding="utf-8")

    # ---------------------------------------------------------------
    # 6. Summary
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print("CLEANING SUMMARY")
    print("=" * 70)
    print(f"Original rows : {original_rows:,}")
    print(f"Removed rows  : {removed_total:,} ({removed_total / original_rows * 100:.2f}%)")
    print(f"Cleaned rows  : {cleaned_rows:,}")
    print("\nAssumptions and limitations:")
    print(" - Limits (80 mph, 24 hours, 99.9th percentile) are judgement calls, documented above.")
    print(" - Outlier rules may remove some real trips (for example very long airport journeys).")
    print(" - Rules are applied in order; a row removed by an early rule is not counted again later.")

    save_results("cleaning", {
        "original_rows": int(original_rows),
        "cleaned_rows": int(cleaned_rows),
        "removed_rows": int(removed_total),
        "removed_pct": round(removed_total / original_rows * 100, 3),
        "rules": [{"rule": r["rule"], "removed": r["rows_removed_unique"]} for r in log_rows if r["step"] != ""],
    })

    elapsed = time.time() - START_TIME
    log_runtime("02_data_cleaning", elapsed)
    print(f"\nScript finished in {elapsed:.1f} seconds.")


# ====================================================================
# STAGE 3: Create analytical features and join the taxi zone lookup
# ====================================================================
def stage_3():
    """Create analytical features and join the taxi zone lookup."""
    START_TIME = time.time()

    CLEAN_FILE = OUT_DIR / "cleaned_taxi_q1_2025.parquet"
    ZONE_FILE = PROJECT / "dataset" / "taxi_zone_lookup.csv"
    FEATURE_FILE = OUT_DIR / "feature_engineered_taxi_q1_2025.parquet"


    def lookup_category(ids, id_to_label):
        """Turn location IDs into a memory-efficient text column (category type)."""
        labels = sorted(set(id_to_label.values()) | {"Unknown"})
        code_of = {label: i for i, label in enumerate(labels)}
        table_size = int(max(max(id_to_label), int(ids.max()))) + 1
        table = np.full(table_size, code_of["Unknown"], dtype=np.int16)
        for location_id, label in id_to_label.items():
            table[location_id] = code_of[label]
        return pd.Categorical.from_codes(table[ids], categories=labels)


    # ---------------------------------------------------------------
    # 1. Load
    # ---------------------------------------------------------------
    print("=" * 70)
    print("STEP 1: Loading cleaned data and zone lookup")
    print("=" * 70)
    if not CLEAN_FILE.exists():
        print("ERROR: run stage 2 first (python nyc_taxi_analysis.py 2).")
        sys.exit(1)
    df = pd.read_parquet(CLEAN_FILE)
    zones = pd.read_csv(ZONE_FILE)
    zones["Borough"] = zones["Borough"].fillna("Unknown")
    zones["Zone"] = zones["Zone"].fillna("Unknown")
    print(f"Cleaned rows: {len(df):,}")
    print(f"Zones in lookup: {len(zones)}")

    # ---------------------------------------------------------------
    # 2. Time features
    # ---------------------------------------------------------------
    print("\nSTEP 2: Time features")
    pickup = df["tpep_pickup_datetime"]
    dropoff = df["tpep_dropoff_datetime"]
    df["pickup_hour"] = pickup.dt.hour.astype("int8")
    df["dropoff_hour"] = dropoff.dt.hour.astype("int8")
    df["pickup_weekday"] = pickup.dt.dayofweek.astype("int8")
    df["pickup_day_name"] = pd.Categorical.from_codes(
        df["pickup_weekday"].to_numpy(),
        categories=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    df["pickup_month"] = pickup.dt.month.astype("int8")
    df["is_weekend"] = df["pickup_weekday"] >= 5

    hour = df["pickup_hour"].to_numpy()
    period_code = np.select(
        [(hour >= 5) & (hour <= 11), (hour >= 12) & (hour <= 16), (hour >= 17) & (hour <= 21)],
        [0, 1, 2], default=3).astype("int8")
    df["time_period"] = pd.Categorical.from_codes(
        period_code, categories=["Morning", "Afternoon", "Evening", "Night"])

    # ---------------------------------------------------------------
    # 3. Trip features
    # ---------------------------------------------------------------
    print("STEP 3: Trip features (duration, speed, fare per mile, tip percentage)")
    df = df.rename(columns={"trip_duration_min": "trip_duration_minutes", "speed_mph": "avg_speed_mph"})
    df["fare_per_mile"] = (df["fare_amount"] / df["trip_distance"]).astype("float32")

    # Tip percentage only makes sense for credit-card trips (payment_type 1),
    # because cash tips are not recorded in the TLC data.
    is_card = (df["payment_type"] == 1) & (df["fare_amount"] > 0)
    tip_pct = (df["tip_amount"] / df["fare_amount"] * 100).astype("float32")
    df["tip_percentage"] = tip_pct.where(is_card)

    payment_labels = ["Flex fare", "Credit card", "Cash", "No charge", "Dispute", "Unknown", "Voided trip", "Other"]
    pay_codes = df["payment_type"].to_numpy().astype(np.intp)
    pay_lookup = np.full(max(int(pay_codes.max()), 7) + 1, 7, dtype=np.int8)   # 7 = "Other"
    pay_lookup[0:7] = np.arange(7)
    df["payment_type_name"] = pd.Categorical.from_codes(pay_lookup[pay_codes], categories=payment_labels)

    # ---------------------------------------------------------------
    # 4. Zone join (borough and zone)
    # ---------------------------------------------------------------
    print("STEP 4: Joining taxi zone lookup")
    borough_of = dict(zip(zones["LocationID"], zones["Borough"]))
    zone_of = dict(zip(zones["LocationID"], zones["Zone"]))

    pu_ids = df["PULocationID"].to_numpy().astype(np.intp)
    do_ids = df["DOLocationID"].to_numpy().astype(np.intp)
    df["pickup_borough"] = lookup_category(pu_ids, borough_of)
    df["dropoff_borough"] = lookup_category(do_ids, borough_of)
    df["pickup_zone"] = lookup_category(pu_ids, zone_of)
    df["dropoff_zone"] = lookup_category(do_ids, zone_of)

    unmatched = int((~pd.Series(pu_ids).isin(zones["LocationID"])).sum())
    print(f"Pickup IDs not found in the lookup file: {unmatched:,}")

    # ---------------------------------------------------------------
    # 5. Airport indicator (found from zone names, then printed so you can verify)
    # ---------------------------------------------------------------
    airport_zones = zones[zones["Zone"].str.contains("Airport", case=False, na=False)]
    print("\nSTEP 5: Airport zones found in the lookup file:")
    print(airport_zones[["LocationID", "Borough", "Zone"]].to_string(index=False))
    airport_ids = airport_zones["LocationID"].tolist()
    df["is_airport_trip"] = df["PULocationID"].isin(airport_ids) | df["DOLocationID"].isin(airport_ids)

    # ---------------------------------------------------------------
    # 6. Save and report
    # ---------------------------------------------------------------
    df.to_parquet(FEATURE_FILE, index=False)
    print("\nSaved:", FEATURE_FILE)
    print(f"Rows: {len(df):,} | Columns: {df.shape[1]}")
    print(f"Airport trips: {int(df['is_airport_trip'].sum()):,} ({df['is_airport_trip'].mean() * 100:.1f}%)")
    print(f"Card trips with a tip percentage: {int(df['tip_percentage'].notna().sum()):,}")

    new_features = ["pickup_hour", "dropoff_hour", "pickup_weekday", "pickup_day_name", "pickup_month",
                    "is_weekend", "time_period", "trip_duration_minutes", "avg_speed_mph", "fare_per_mile",
                    "tip_percentage", "payment_type_name", "pickup_borough", "dropoff_borough",
                    "pickup_zone", "dropoff_zone", "is_airport_trip"]
    print("\nFirst 5 rows of the new features:")
    print(df[new_features].head().to_string())

    save_results("features", {
        "rows": int(len(df)),
        "airport_trip_share_pct": round(float(df["is_airport_trip"].mean() * 100), 2),
        "airport_zone_names": airport_zones["Zone"].tolist(),
        "card_trips_with_tip_pct": int(df["tip_percentage"].notna().sum()),
        "unmatched_pickup_ids": unmatched,
    })

    elapsed = time.time() - START_TIME
    log_runtime("03_feature_engineering", elapsed)
    print(f"\nScript finished in {elapsed:.1f} seconds.")


# ====================================================================
# STAGE 4: Exploratory analysis: 10 charts with interpretations
# ====================================================================
def stage_4():
    """Exploratory analysis: 10 charts with interpretations."""
    START_TIME = time.time()

    CHART_DIR = OUT_DIR / "charts"
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    FEATURE_FILE = OUT_DIR / "feature_engineered_taxi_q1_2025.parquet"

    RANDOM_SEED = 42
    PRIMARY = "#1F4E79"      # dark blue
    ACCENT = "#F2B705"       # taxi yellow
    RED = "#C0392B"
    FIGSIZE = (11, 6.8)
    WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    plt.switch_backend("Agg")                 # charts go straight to files
    sns.set_theme(style="whitegrid", font_scale=1.0)
    plt.rcParams.update({"axes.titlesize": 14, "axes.titleweight": "bold", "axes.labelsize": 11})


    INTERPRETATIONS = []


    def finish_chart(fig, filename, interpretation):
        """Add the interpretation under the chart, save the PNG, remember the text."""
        safe_text = interpretation.replace("$", r"\$")       # '$' would start math mode in matplotlib
        wrapped = textwrap.fill("Interpretation: " + safe_text, width=125)
        fig.tight_layout(rect=[0, 0.12, 1, 1])
        fig.text(0.5, 0.012, wrapped, ha="center", va="bottom", fontsize=9, style="italic", color="#333333")
        fig.savefig(CHART_DIR / filename, dpi=150)
        plt.close(fig)
        INTERPRETATIONS.append({"chart": filename, "interpretation": interpretation})
        print(f"\n[{filename}]\n  {interpretation}")


    def thousands(x, _pos=None):
        return f"{x:,.0f}"


    # ---------------------------------------------------------------
    # Load only the columns needed for charts
    # ---------------------------------------------------------------
    print("=" * 70)
    print("Loading feature-engineered data")
    print("=" * 70)
    if not FEATURE_FILE.exists():
        print("ERROR: run stage 3 first (python nyc_taxi_analysis.py 3).")
        sys.exit(1)

    df = pd.read_parquet(FEATURE_FILE, columns=[
        "fare_amount", "trip_distance", "trip_duration_minutes", "tip_percentage",
        "pickup_hour", "pickup_weekday", "pickup_borough", "is_airport_trip", "payment_type_name"])
    total = len(df)
    print(f"Rows: {total:,}")

    eda = {}   # findings saved for the final report

    # ---------------------------------------------------------------
    # Chart 1: Fare distribution
    # ---------------------------------------------------------------
    fare = df["fare_amount"]
    fare_cap = float(fare.quantile(0.99))
    fare_mean, fare_median = float(fare.mean()), float(fare.median())

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.hist(fare[fare <= fare_cap], bins=60, color=PRIMARY, edgecolor="white")
    ax.axvline(fare_mean, color=RED, linestyle="--", linewidth=2, label=f"Mean ${fare_mean:.2f}")
    ax.axvline(fare_median, color=ACCENT, linestyle="-", linewidth=2.5, label=f"Median ${fare_median:.2f}")
    ax.set_title("Distribution of Taxi Fares (Jan-Mar 2025)")
    ax.set_xlabel("Fare amount ($), shown up to the 99th percentile")
    ax.set_ylabel("Number of trips")
    ax.yaxis.set_major_formatter(FuncFormatter(thousands))
    ax.legend()
    skew_text = ("The mean is above the median, so fares are right-skewed: a minority of long trips pull the average up."
                 if fare_mean > fare_median else "The mean is not above the median, so fares are fairly symmetric.")
    finish_chart(fig, "01_fare_distribution.png",
                 f"The typical (median) fare is ${fare_median:.2f} and the mean is ${fare_mean:.2f}. {skew_text} "
                 f"99% of fares are at or below ${fare_cap:.2f}.")
    eda.update({"median_fare": fare_median, "mean_fare": fare_mean, "fare_p99": fare_cap})

    # ---------------------------------------------------------------
    # Chart 2: Trip distance distribution
    # ---------------------------------------------------------------
    dist = df["trip_distance"]
    dist_cap = float(dist.quantile(0.99))
    dist_median, dist_mean = float(dist.median()), float(dist.mean())
    short_share = float((dist <= 3).mean() * 100)

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.hist(dist[dist <= dist_cap], bins=60, color=PRIMARY, edgecolor="white")
    ax.axvline(dist_median, color=ACCENT, linewidth=2.5, label=f"Median {dist_median:.2f} miles")
    ax.set_title("Distribution of Trip Distances")
    ax.set_xlabel("Trip distance (miles), shown up to the 99th percentile")
    ax.set_ylabel("Number of trips")
    ax.yaxis.set_major_formatter(FuncFormatter(thousands))
    ax.legend()
    finish_chart(fig, "02_trip_distance_distribution.png",
                 f"Most trips are short: the median is {dist_median:.2f} miles and {short_share:.1f}% of trips are 3 miles or less. "
                 f"The long right tail reaches {dist_cap:.1f} miles at the 99th percentile.")
    eda.update({"median_distance": dist_median, "mean_distance": dist_mean, "short_trip_share_pct": short_share})

    # ---------------------------------------------------------------
    # Chart 3: Fare versus distance (scatter on a fixed random sample + average line)
    # ---------------------------------------------------------------
    sample = df[["trip_distance", "fare_amount"]].sample(n=min(20000, total), random_state=RANDOM_SEED)
    correlation = float(fare.corr(dist))
    strength = "very strongly" if correlation >= 0.9 else "strongly" if correlation >= 0.7 else "moderately" if correlation >= 0.4 else "weakly"
    slope, intercept = np.polyfit(sample["trip_distance"].astype(float), sample["fare_amount"].astype(float), 1)
    near = dist <= 30
    mean_by_mile = fare[near].groupby(np.floor(dist[near]).astype(int)).mean()

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.scatter(sample["trip_distance"], sample["fare_amount"], s=6, alpha=0.25, color=PRIMARY,
               label="Trips (random sample of 20,000)")
    ax.plot(mean_by_mile.index + 0.5, mean_by_mile.values, color=ACCENT, linewidth=3, marker="o",
            markersize=4, label="Average fare per 1-mile band")
    ax.set_xlim(0, 30)
    ax.set_ylim(0, min(float(fare.quantile(0.995)), 200))
    ax.set_title("Fare vs Trip Distance")
    ax.set_xlabel("Trip distance (miles)")
    ax.set_ylabel("Fare amount ($)")
    ax.legend(loc="upper left")
    finish_chart(fig, "03_fare_vs_distance.png",
                 f"Fare and distance are {strength} related (correlation {correlation:.2f}); on the sample each extra mile "
                 f"adds about ${slope:.2f}. The spread around the line shows that distance alone does not fully explain the fare "
                 f"(time, tolls and flat-rate trips also play a part).")
    eda.update({"fare_distance_correlation": correlation, "fare_per_extra_mile": float(slope)})

    # ---------------------------------------------------------------
    # Chart 4: Average fare by hour
    # ---------------------------------------------------------------
    fare_by_hour = df.groupby("pickup_hour")["fare_amount"].mean()
    best_hour, worst_hour = int(fare_by_hour.idxmax()), int(fare_by_hour.idxmin())
    dist_by_hour = df.groupby("pickup_hour")["trip_distance"].mean()

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(fare_by_hour.index, fare_by_hour.values, color=PRIMARY, marker="o", linewidth=2.5)
    ax.scatter([best_hour], [fare_by_hour[best_hour]], color=RED, s=120, zorder=5, label=f"Highest: hour {best_hour}")
    ax.scatter([worst_hour], [fare_by_hour[worst_hour]], color=ACCENT, s=120, zorder=5, edgecolor="black",
               label=f"Lowest: hour {worst_hour}")
    ax.set_xticks(range(24))
    ax.set_title("Average Fare by Pickup Hour")
    ax.set_xlabel("Pickup hour (0 = midnight, 23 = 11 PM)")
    ax.set_ylabel("Average fare ($)")
    ax.legend()
    finish_chart(fig, "04_average_fare_by_hour.png",
                 f"The highest average fare (${fare_by_hour[best_hour]:.2f}) is for trips starting at hour {best_hour}, "
                 f"the lowest (${fare_by_hour[worst_hour]:.2f}) at hour {worst_hour}. Average trip distance is "
                 f"{dist_by_hour[best_hour]:.1f} miles at hour {best_hour} versus {dist_by_hour[worst_hour]:.1f} miles at hour {worst_hour}.")
    eda.update({"highest_fare_hour": best_hour, "highest_fare_hour_value": float(fare_by_hour[best_hour]),
                "lowest_fare_hour": worst_hour, "lowest_fare_hour_value": float(fare_by_hour[worst_hour])})

    # ---------------------------------------------------------------
    # Chart 5: Demand heatmap (weekday x hour)
    # ---------------------------------------------------------------
    pivot = (df.groupby(["pickup_weekday", "pickup_hour"]).size().unstack(fill_value=0)
             .reindex(range(7), fill_value=0))
    pivot.index = WEEKDAYS
    peak_day, peak_hour = pivot.stack().idxmax()
    peak_value = int(pivot.stack().max())
    hour_totals = pivot.sum(axis=0)
    quiet_hour = int(hour_totals.idxmin())
    day_totals = pivot.sum(axis=1)
    busiest_day = day_totals.idxmax()

    fig, ax = plt.subplots(figsize=FIGSIZE)
    sns.heatmap(pivot, cmap="YlOrRd", ax=ax,
                cbar_kws={"label": "Number of trips", "format": FuncFormatter(thousands)})
    ax.set_title("Taxi Demand by Hour and Weekday")
    ax.set_xlabel("Pickup hour")
    ax.set_ylabel("")
    ax.tick_params(axis="y", rotation=0)
    finish_chart(fig, "05_demand_heatmap_hour_weekday.png",
                 f"Demand peaks on {peak_day} at hour {peak_hour} ({peak_value:,} trips) and is lowest around hour {quiet_hour}. "
                 f"{busiest_day} has the most trips overall ({int(day_totals.max()):,}), and {day_totals.idxmin()} has the fewest "
                 f"({int(day_totals.min()):,}). Counts are totals, not averages per calendar day.")
    eda.update({"peak_day": peak_day, "peak_hour": int(peak_hour), "peak_cell_trips": peak_value,
                "quietest_hour": quiet_hour, "busiest_weekday": busiest_day})

    # ---------------------------------------------------------------
    # Chart 6: Demand by pickup borough
    # ---------------------------------------------------------------
    borough_counts = df["pickup_borough"].value_counts()
    borough_counts = borough_counts[borough_counts > 0].sort_values()
    borough_share = borough_counts / total * 100
    top_borough = str(borough_counts.index[-1])
    second_borough = str(borough_counts.index[-2]) if len(borough_counts) > 1 else "n/a"
    concentration = ("Demand is highly concentrated in the top borough." if borough_share.iloc[-1] > 50
                     else "Demand is spread across several boroughs.")

    fig, ax = plt.subplots(figsize=FIGSIZE)
    bars = ax.barh(borough_counts.index.astype(str), borough_counts.values, color=PRIMARY)
    for bar, share in zip(bars, borough_share.values):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f"  {share:.1f}%", va="center", fontsize=10)
    ax.set_title("Taxi Demand by Pickup Borough")
    ax.set_xlabel("Number of trips")
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(FuncFormatter(thousands))
    ax.set_xlim(0, borough_counts.max() * 1.12)
    finish_chart(fig, "06_demand_by_borough.png",
                 f"{top_borough} accounts for {borough_share.iloc[-1]:.1f}% of pickups, followed by {second_borough} "
                 f"({borough_share.iloc[-2]:.1f}%). {concentration}")
    eda.update({"top_pickup_borough": top_borough, "top_borough_share_pct": float(borough_share.iloc[-1])})

    # ---------------------------------------------------------------
    # Chart 7: Tip percentage (distribution + by hour), credit-card trips only
    # ---------------------------------------------------------------
    card = df.loc[df["tip_percentage"].notna(), ["tip_percentage", "pickup_hour"]]
    tip_median = float(card["tip_percentage"].median())
    tip_mean = float(card["tip_percentage"].mean())
    zero_tip_share = float((card["tip_percentage"] == 0).mean() * 100)
    tip_cap = float(card["tip_percentage"].quantile(0.99))
    tip_by_hour_mean = card.groupby("pickup_hour")["tip_percentage"].mean()
    tip_by_hour_median = card.groupby("pickup_hour")["tip_percentage"].median()
    best_tip_hour = int(tip_by_hour_mean.idxmax())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGSIZE)
    ax1.hist(card.loc[card["tip_percentage"] <= tip_cap, "tip_percentage"], bins=50, color=PRIMARY, edgecolor="white")
    ax1.set_title("Tip Percentage Distribution")
    ax1.set_xlabel("Tip as % of fare (card trips, up to 99th percentile)")
    ax1.set_ylabel("Number of trips")
    ax1.yaxis.set_major_formatter(FuncFormatter(thousands))
    ax2.plot(tip_by_hour_mean.index, tip_by_hour_mean.values, color=PRIMARY, marker="o", label="Mean")
    ax2.plot(tip_by_hour_median.index, tip_by_hour_median.values, color=ACCENT, marker="s", label="Median")
    ax2.set_xticks(range(0, 24, 2))
    ax2.set_title("Tip Percentage by Pickup Hour")
    ax2.set_xlabel("Pickup hour")
    ax2.set_ylabel("Tip as % of fare")
    ax2.legend()
    fig.suptitle("Tipping Behaviour (credit-card trips only)", fontsize=15, fontweight="bold")
    finish_chart(fig, "07_tip_percentage_analysis.png",
                 f"On card trips the median tip is {tip_median:.1f}% of the fare (mean {tip_mean:.1f}%), and {zero_tip_share:.1f}% of "
                 f"card trips have no tip. The highest mean tip is at hour {best_tip_hour} ({tip_by_hour_mean[best_tip_hour]:.1f}%). "
                 f"Cash tips are not recorded, so they are excluded.")
    eda.update({"median_tip_pct_card": tip_median, "mean_tip_pct_card": tip_mean,
                "zero_tip_share_card_pct": zero_tip_share, "best_tip_hour": best_tip_hour})

    # ---------------------------------------------------------------
    # Chart 8: Airport vs non-airport
    # ---------------------------------------------------------------
    air = (df.groupby("is_airport_trip", observed=True)
             .agg(avg_fare=("fare_amount", "mean"), avg_distance=("trip_distance", "mean"),
                  avg_tip_pct=("tip_percentage", "mean"), trips=("fare_amount", "size"))
             .reindex([False, True]))
    labels = ["Non-airport", "Airport"]
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE)
    panels = [("avg_fare", "Average fare ($)", "${:.2f}"),
              ("avg_distance", "Average distance (miles)", "{:.1f}"),
              ("avg_tip_pct", "Average tip (% of fare, card trips)", "{:.1f}%")]
    for ax, (column, title, fmt) in zip(axes, panels):
        values = air[column].fillna(0).values
        bars = ax.bar(labels, values, color=[PRIMARY, ACCENT], edgecolor="black")
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), fmt.format(value),
                    ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, max(values.max() * 1.18, 1))
    fig.suptitle("Airport vs Non-Airport Trips", fontsize=15, fontweight="bold")
    airport_share = float(air.loc[True, "trips"] / total * 100) if not np.isnan(air.loc[True, "trips"]) else 0.0
    a_fare, n_fare = float(air.loc[True, "avg_fare"]), float(air.loc[False, "avg_fare"])
    a_tip, n_tip = float(air.loc[True, "avg_tip_pct"]), float(air.loc[False, "avg_tip_pct"])
    finish_chart(fig, "08_airport_vs_non_airport.png",
                 f"Airport trips are {airport_share:.1f}% of all trips and have an average fare of ${a_fare:.2f} versus ${n_fare:.2f} "
                 f"for other trips ({a_fare / n_fare:.1f}x the non-airport average); average distance is {float(air.loc[True, 'avg_distance']):.1f} miles versus "
                 f"{float(air.loc[False, 'avg_distance']):.1f} miles. Average tip percentage is {a_tip:.1f}% for airport trips and "
                 f"{n_tip:.1f}% for others.")
    eda.update({"airport_trip_share_pct": airport_share, "airport_avg_fare": a_fare, "non_airport_avg_fare": n_fare,
                "airport_avg_tip_pct": a_tip, "non_airport_avg_tip_pct": n_tip,
                "airport_avg_distance": float(air.loc[True, "avg_distance"]),
                "non_airport_avg_distance": float(air.loc[False, "avg_distance"])})

    # ---------------------------------------------------------------
    # Chart 9: Trip duration distribution
    # ---------------------------------------------------------------
    duration = df["trip_duration_minutes"]
    duration_cap = float(duration.quantile(0.99))
    duration_median = float(duration.median())
    under_20_share = float((duration <= 20).mean() * 100)

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.hist(duration[duration <= duration_cap], bins=60, color=PRIMARY, edgecolor="white")
    ax.axvline(duration_median, color=ACCENT, linewidth=2.5, label=f"Median {duration_median:.1f} min")
    ax.set_title("Distribution of Trip Duration")
    ax.set_xlabel("Trip duration (minutes), shown up to the 99th percentile")
    ax.set_ylabel("Number of trips")
    ax.yaxis.set_major_formatter(FuncFormatter(thousands))
    ax.legend()
    finish_chart(fig, "09_trip_duration_distribution.png",
                 f"The median trip lasts {duration_median:.1f} minutes, and 99% of trips are shorter than {duration_cap:.0f} minutes. "
                 f"{under_20_share:.1f}% of trips take 20 minutes or less.")
    eda.update({"median_duration_min": duration_median, "duration_p99": duration_cap})

    # ---------------------------------------------------------------
    # Chart 10: Payment-type share
    # ---------------------------------------------------------------
    pay = df["payment_type_name"].value_counts()
    pay = pay[pay > 0]
    pay_share = pay / total * 100

    fig, ax = plt.subplots(figsize=FIGSIZE)
    bars = ax.bar(pay.index.astype(str), pay.values, color=PRIMARY)
    for bar, share in zip(bars, pay_share.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{share:.1f}%", ha="center", va="bottom", fontsize=10)
    ax.set_title("Trips by Payment Type")
    ax.set_xlabel("Payment type")
    ax.set_ylabel("Number of trips")
    ax.yaxis.set_major_formatter(FuncFormatter(thousands))
    ax.set_ylim(0, pay.max() * 1.12)
    card_share = float(pay_share.get("Credit card", 0.0))
    cash_share = float(pay_share.get("Cash", 0.0))
    finish_chart(fig, "10_payment_type_share.png",
                 f"Credit cards are used for {card_share:.1f}% of trips and cash for {cash_share:.1f}%. Because cash tips are not "
                 f"recorded, tip analysis is limited to card trips.")
    eda.update({"card_share_pct": card_share, "cash_share_pct": cash_share})

    # ---------------------------------------------------------------
    # Save findings
    # ---------------------------------------------------------------
    pd.DataFrame(INTERPRETATIONS).to_csv(OUT_DIR / "chart_interpretations.csv", index=False, encoding="utf-8")
    save_results("eda", eda)

    print("\n" + "=" * 70)
    print(f"{len(INTERPRETATIONS)} charts saved in: {CHART_DIR}")
    print("=" * 70)

    elapsed = time.time() - START_TIME
    log_runtime("04_eda", elapsed)
    print(f"Script finished in {elapsed:.1f} seconds.")


# ====================================================================
# STAGE 5: Three hypothesis tests with effect sizes
# ====================================================================
def stage_5():
    """Three hypothesis tests with effect sizes."""
    START_TIME = time.time()

    FEATURE_FILE = OUT_DIR / "feature_engineered_taxi_q1_2025.parquet"

    SEED = 42
    SAMPLE_SIZE = 500_000
    ALPHA = 0.05 / 3
    rng = np.random.default_rng(SEED)


    def fmt_p(p):
        return "< 0.001" if p < 0.001 else f"= {p:.4f}"


    def draw_sample(frame):
        return frame.sample(n=min(SAMPLE_SIZE, len(frame)), random_state=SEED)


    def cohens_d(a, b):
        n1, n2 = len(a), len(b)
        pooled = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
        return float((a.mean() - b.mean()) / pooled)


    def magnitude_d(d):
        d = abs(d)
        return "negligible" if d < 0.2 else "small" if d < 0.5 else "medium" if d < 0.8 else "large"


    def magnitude_r(r):
        r = abs(r)
        return "negligible" if r < 0.1 else "small" if r < 0.3 else "medium" if r < 0.5 else "large"


    def magnitude_eps(e):
        return "negligible" if e < 0.01 else "small" if e < 0.06 else "medium" if e < 0.14 else "large"


    def normality_check(values, label):
        """Shapiro-Wilk works only up to 5,000 values, so we test a random 5,000. Skewness is shown too."""
        chunk = rng.choice(values, size=min(5000, len(values)), replace=False)
        w, p = stats.shapiro(chunk)
        skew = float(stats.skew(values))
        return f"{label}: Shapiro-Wilk W={w:.3f}, p {fmt_p(p)}, skewness={skew:.2f}"


    # ---------------------------------------------------------------
    # Load data
    # ---------------------------------------------------------------
    print("=" * 70)
    print("Loading data")
    print("=" * 70)
    if not FEATURE_FILE.exists():
        print("ERROR: run stage 3 first (python nyc_taxi_analysis.py 3).")
        sys.exit(1)
    df = pd.read_parquet(FEATURE_FILE, columns=[
        "tip_percentage", "pickup_hour", "is_airport_trip", "fare_amount", "is_weekend"])
    print(f"Rows: {len(df):,}")
    print(f"Significance level (Bonferroni, 3 tests): {ALPHA:.4f}")

    card = df.loc[df["tip_percentage"].notna(), ["tip_percentage", "pickup_hour", "is_airport_trip"]]
    card_sample = draw_sample(card)
    fare_sample = draw_sample(df[["fare_amount", "is_weekend"]])
    print(f"Card trips with tip percentage: {len(card):,} (sample used: {len(card_sample):,})")
    print(f"Fare sample used: {len(fare_sample):,}")

    results = []

    # ===============================================================
    # HYPOTHESIS 1: tip percentage differs by pickup hour
    # ===============================================================
    print("\n" + "=" * 70)
    print("HYPOTHESIS 1: Tip percentage across pickup hours (card trips)")
    print("=" * 70)
    h0 = "Tip percentage has the same distribution in every pickup hour."
    h1 = "Tip percentage differs in at least one pickup hour."
    print("H0:", h0)
    print("H1:", h1)

    grouped = card_sample.groupby("pickup_hour")["tip_percentage"]
    hour_groups = {int(h): g.to_numpy(dtype="float64") for h, g in grouped if len(g) >= 30}
    all_values = np.concatenate(list(hour_groups.values()))
    check1 = normality_check(all_values, "All hours")
    levene1 = stats.levene(*hour_groups.values(), center="median")
    print("Assumption checks:")
    print("  ", check1, "-> not normal, so a rank-based test is chosen")
    print(f"   Levene test for equal spread: statistic={levene1.statistic:.2f}, p {fmt_p(levene1.pvalue)}")
    print("Test chosen: Kruskal-Wallis H (compares 3+ groups without assuming normality;")
    print("             tip percentages are skewed and many tips are exactly 0).")

    H, p1 = stats.kruskal(*hour_groups.values())
    n1 = len(all_values)
    epsilon_sq = float(H * (n1 + 1) / (n1 ** 2 - 1))
    mag1 = magnitude_eps(epsilon_sq)
    medians = {h: float(np.median(v)) for h, v in hour_groups.items()}
    means = {h: float(np.mean(v)) for h, v in hour_groups.items()}
    hi_h, lo_h = max(means, key=means.get), min(means, key=means.get)
    print(f"Kruskal-Wallis H = {H:.2f}, p {fmt_p(p1)}")
    print(f"Effect size (epsilon-squared) = {epsilon_sq:.4f} ({mag1})")

    if p1 < ALPHA:
        text1 = (f"Yes, tip percentage differs by pickup hour (p {fmt_p(p1)}), but the practical effect is {mag1} "
                 f"(epsilon-squared {epsilon_sq:.4f}). Mean tip ranges from {means[lo_h]:.1f}% (hour {lo_h}) to "
                 f"{means[hi_h]:.1f}% (hour {hi_h}). ")
    else:
        text1 = (f"No clear evidence that tip percentage differs by pickup hour (p {fmt_p(p1)}). ")
    text1 += ("For pricing, hour of day is not a strong tipping driver."
              if mag1 in ("negligible", "small") else "Hour of day is a meaningful tipping driver worth using in pricing.")
    print("Interpretation:", text1)
    results.append({
        "hypothesis": "H1: Tip % differs by pickup hour", "H0": h0, "H1": h1,
        "test": "Kruskal-Wallis H", "assumption_checks": check1 + f"; Levene p {fmt_p(levene1.pvalue)}",
        "statistic": round(float(H), 3), "p_value": float(p1), "effect_size_name": "epsilon-squared",
        "effect_size": round(epsilon_sq, 5), "effect_magnitude": mag1, "n": int(n1), "interpretation": text1})

    # ===============================================================
    # HYPOTHESIS 2: airport vs non-airport tip percentage
    # ===============================================================
    print("\n" + "=" * 70)
    print("HYPOTHESIS 2: Tip percentage, airport vs non-airport trips (card trips)")
    print("=" * 70)
    h0 = "Airport and non-airport trips have the same tip percentage distribution."
    h1 = "Airport and non-airport trips have different tip percentage distributions."
    print("H0:", h0)
    print("H1:", h1)

    airport = card_sample.loc[card_sample["is_airport_trip"], "tip_percentage"].to_numpy(dtype="float64")
    regular = card_sample.loc[~card_sample["is_airport_trip"], "tip_percentage"].to_numpy(dtype="float64")
    if len(airport) < 30 or len(regular) < 30:
        print("ERROR: not enough airport or non-airport trips to test.")
        sys.exit(1)
    check2a = normality_check(airport, "Airport")
    check2b = normality_check(regular, "Non-airport")
    levene2 = stats.levene(airport, regular, center="median")
    print("Assumption checks:")
    print("  ", check2a)
    print("  ", check2b)
    print(f"   Levene test: statistic={levene2.statistic:.2f}, p {fmt_p(levene2.pvalue)}")
    print("Test chosen: Mann-Whitney U (two independent groups, skewed data, no normality assumed).")
    print("             A Welch t-test is shown as a cross-check for the difference in means.")

    U, p2 = stats.mannwhitneyu(airport, regular, alternative="two-sided")
    rank_biserial = float(2 * U / (len(airport) * len(regular)) - 1)
    welch2 = stats.ttest_ind(airport, regular, equal_var=False)
    d2 = cohens_d(airport, regular)
    mag2 = magnitude_r(rank_biserial)
    print(f"Mann-Whitney U = {U:,.0f}, p {fmt_p(p2)}")
    print(f"Effect size (rank-biserial r) = {rank_biserial:.3f} ({mag2}); Cohen's d = {d2:.3f}")
    print(f"Welch t-test cross-check: t = {welch2.statistic:.2f}, p {fmt_p(welch2.pvalue)}")
    print(f"Mean tip %: airport {airport.mean():.2f} | non-airport {regular.mean():.2f}")

    direction = "higher" if airport.mean() > regular.mean() else "lower"
    if p2 < ALPHA:
        text2 = (f"Yes, airport trips have a {direction} tip percentage (mean {airport.mean():.1f}% vs {regular.mean():.1f}%, "
                 f"p {fmt_p(p2)}), but the effect is {mag2} (rank-biserial r = {rank_biserial:.2f}). ")
    else:
        text2 = (f"No clear difference in tip percentage between airport and other trips "
                 f"(mean {airport.mean():.1f}% vs {regular.mean():.1f}%, p {fmt_p(p2)}). ")
    text2 += ("Airport status alone is not a strong tipping driver."
              if mag2 in ("negligible", "small") else "Airport status is a meaningful tipping driver.")
    print("Interpretation:", text2)
    results.append({
        "hypothesis": "H2: Tip % differs, airport vs non-airport", "H0": h0, "H1": h1,
        "test": "Mann-Whitney U (Welch t-test cross-check)",
        "assumption_checks": f"{check2a}; {check2b}; Levene p {fmt_p(levene2.pvalue)}",
        "statistic": round(float(U), 1), "p_value": float(p2), "effect_size_name": "rank-biserial r (Cohen's d = %.3f)" % d2,
        "effect_size": round(rank_biserial, 4), "effect_magnitude": mag2,
        "n": int(len(airport) + len(regular)), "interpretation": text2})

    # ===============================================================
    # HYPOTHESIS 3: weekday vs weekend average fare
    # ===============================================================
    print("\n" + "=" * 70)
    print("HYPOTHESIS 3: Average fare, weekdays vs weekends (all trips)")
    print("=" * 70)
    h0 = "Mean fare is the same on weekdays and weekends."
    h1 = "Mean fare differs between weekdays and weekends."
    print("H0:", h0)
    print("H1:", h1)

    weekday = fare_sample.loc[~fare_sample["is_weekend"], "fare_amount"].to_numpy(dtype="float64")
    weekend = fare_sample.loc[fare_sample["is_weekend"], "fare_amount"].to_numpy(dtype="float64")
    check3a = normality_check(weekday, "Weekday")
    check3b = normality_check(weekend, "Weekend")
    levene3 = stats.levene(weekday, weekend, center="median")
    print("Assumption checks:")
    print("  ", check3a)
    print("  ", check3b)
    print(f"   Levene test: statistic={levene3.statistic:.2f}, p {fmt_p(levene3.pvalue)}")
    print("Test chosen: Welch t-test (does not assume equal variances). Fares are right-skewed,")
    print("             but with hundreds of thousands of trips per group the Central Limit Theorem")
    print("             makes the comparison of MEANS reliable. Mann-Whitney U is shown as a robustness check.")

    t3 = stats.ttest_ind(weekday, weekend, equal_var=False)
    U3, p3_mw = stats.mannwhitneyu(weekday, weekend, alternative="two-sided")
    d3 = cohens_d(weekend, weekday)
    mag3 = magnitude_d(d3)
    diff = float(weekend.mean() - weekday.mean())
    print(f"Welch t = {t3.statistic:.2f}, p {fmt_p(t3.pvalue)}")
    print(f"Effect size (Cohen's d, weekend minus weekday) = {d3:.3f} ({mag3})")
    print(f"Mann-Whitney robustness check: p {fmt_p(p3_mw)}")
    print(f"Mean fare: weekday ${weekday.mean():.2f} | weekend ${weekend.mean():.2f} | difference ${diff:+.2f}")

    higher = "higher" if diff > 0 else "lower"
    if t3.pvalue < ALPHA:
        text3 = (f"Yes, weekend fares are statistically {higher} (${weekend.mean():.2f} vs ${weekday.mean():.2f}, "
                 f"a difference of ${abs(diff):.2f}, p {fmt_p(t3.pvalue)}), and the effect is {mag3} (Cohen's d = {d3:.2f}). ")
    else:
        text3 = (f"No clear difference in average fare between weekdays and weekends "
                 f"(${weekday.mean():.2f} vs ${weekend.mean():.2f}, p {fmt_p(t3.pvalue)}). ")
    text3 += ("The gap is too small to justify a separate weekday/weekend price on its own."
              if mag3 in ("negligible", "small") else "The gap is large enough to matter for pricing.")
    if t3.pvalue >= ALPHA and p3_mw < ALPHA:
        text3 += (" The rank-based check does pick up a small difference in the overall shape of the fare "
                  "distribution, even though the average fare is the same.")
    print("Interpretation:", text3)
    results.append({
        "hypothesis": "H3: Mean fare differs, weekday vs weekend", "H0": h0, "H1": h1,
        "test": "Welch t-test (Mann-Whitney U robustness check)",
        "assumption_checks": f"{check3a}; {check3b}; Levene p {fmt_p(levene3.pvalue)}",
        "statistic": round(float(t3.statistic), 3), "p_value": float(t3.pvalue), "effect_size_name": "Cohen's d",
        "effect_size": round(d3, 4), "effect_magnitude": mag3,
        "n": int(len(weekday) + len(weekend)), "interpretation": text3})

    # ---------------------------------------------------------------
    # Save
    # ---------------------------------------------------------------
    pd.DataFrame(results).to_csv(OUT_DIR / "hypothesis_test_results.csv", index=False, encoding="utf-8")
    save_results("hypotheses", results)
    print("\nSaved: outputs/hypothesis_test_results.csv")

    elapsed = time.time() - START_TIME
    log_runtime("05_hypothesis_testing", elapsed)
    print(f"Script finished in {elapsed:.1f} seconds.")


# ====================================================================
# STAGE 6: Baseline fare-prediction model, cross-validation, RMSE
# ====================================================================
def stage_6():
    """Baseline fare-prediction model, cross-validation, RMSE."""
    START_TIME = time.time()

    FEATURE_FILE = OUT_DIR / "feature_engineered_taxi_q1_2025.parquet"

    TARGET = "fare_amount"
    SEED = 42
    MODEL_SAMPLE_SIZE = 1_000_000      # rows used for modelling (see justification below)
    CV_FOLDS = 5


    # ---------------------------------------------------------------
    # 1. Prepare the data
    # ---------------------------------------------------------------
    print("=" * 70)
    print("STEP 1: Preparing the modelling data")
    print("=" * 70)
    if not FEATURE_FILE.exists():
        print("ERROR: run stage 3 first (python nyc_taxi_analysis.py 3).")
        sys.exit(1)

    FEATURES = ["trip_distance", "trip_duration_minutes", "pickup_hour",
                "PULocationID", "DOLocationID", "pickup_borough", "dropoff_borough"]

    full_target = pd.read_parquet(FEATURE_FILE, columns=[TARGET])[TARGET]
    full_mean, full_std = float(full_target.mean()), float(full_target.std())
    total_rows = len(full_target)
    del full_target

    data = pd.read_parquet(FEATURE_FILE, columns=FEATURES + [TARGET])
    if len(data) > MODEL_SAMPLE_SIZE:
        data = data.sample(n=MODEL_SAMPLE_SIZE, random_state=SEED)
        print(f"Using a random sample of {len(data):,} of {total_rows:,} trips (seed {SEED}).")
        print("Sampling check (the sample should look like the full data):")
        print(f"   {TARGET} mean: full data ${full_mean:.2f} | sample ${data[TARGET].mean():.2f}")
        print(f"   {TARGET} std : full data ${full_std:.2f} | sample ${data[TARGET].std():.2f}")
        print("   Justification: only 7 inputs are used, so 1 million trips is ample for a stable baseline,")
        print("   and it keeps cross-validation inside the 10-minute run-time target.")
    else:
        print(f"Using all {len(data):,} rows.")

    # Categorical columns -> plain text so the encoder can handle them
    for column in ["pickup_borough", "dropoff_borough"]:
        data[column] = data[column].astype(str)

    X = data[FEATURES]
    y = data[TARGET].astype("float64")

    # ---------------------------------------------------------------
    # 2. Split the data
    # ---------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    print(f"\nTraining rows: {len(X_train):,} | Test rows: {len(X_test):,}")

    # ---------------------------------------------------------------
    # 3. Define models
    # ---------------------------------------------------------------
    # Linear model: numbers pass straight through, text/hour columns become 0/1 columns (one-hot).
    linear_prep = ColumnTransformer([
        ("numbers", "passthrough", ["trip_distance", "trip_duration_minutes"]),
        ("categories", OneHotEncoder(handle_unknown="ignore"), ["pickup_hour", "pickup_borough", "dropoff_borough"]),
    ])
    # Tree model: uses numeric columns only (zone IDs are treated as ordered numbers).
    tree_prep = ColumnTransformer([
        ("numbers", "passthrough", ["trip_distance", "trip_duration_minutes", "pickup_hour",
                                    "PULocationID", "DOLocationID"]),
    ])

    models = {
        "Naive baseline (mean fare)": DummyRegressor(strategy="mean"),
        "Linear regression": Pipeline([("prep", linear_prep), ("model", LinearRegression())]),
        "Gradient boosting (HistGB)": Pipeline([("prep", tree_prep),
                                                ("model", HistGradientBoostingRegressor(
                                                    max_iter=200, learning_rate=0.1, random_state=SEED))]),
    }

    # ---------------------------------------------------------------
    # 4. Cross-validation + test evaluation
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"STEP 2: {CV_FOLDS}-fold cross-validation and test-set evaluation")
    print("=" * 70)
    folds = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    rows = []
    fitted = {}
    for name, model in models.items():
        t0 = time.time()
        cv_scores = -cross_val_score(model, X_train, y_train, cv=folds, scoring="neg_root_mean_squared_error")
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        fitted[name] = (model, predictions)
        rows.append({
            "model": name,
            "cv_rmse_mean": float(cv_scores.mean()),
            "cv_rmse_std": float(cv_scores.std()),
            "test_rmse": float(root_mean_squared_error(y_test, predictions)),
            "test_mae": float(mean_absolute_error(y_test, predictions)),
            "test_r2": float(r2_score(y_test, predictions)),
        })
        print(f"{name:<30} CV RMSE ${cv_scores.mean():6.2f} (+/- {cv_scores.std():.2f}) | "
              f"test RMSE ${rows[-1]['test_rmse']:6.2f} | {time.time() - t0:5.1f}s")

    # Naive baseline B: median price per mile x distance (needs no training beyond one number)
    rate = float((y_train / X_train["trip_distance"]).median())
    naive_b = rate * X_test["trip_distance"].to_numpy()
    rows.insert(1, {
        "model": "Naive baseline (median $/mile x distance)",
        "cv_rmse_mean": np.nan, "cv_rmse_std": np.nan,
        "test_rmse": float(root_mean_squared_error(y_test, naive_b)),
        "test_mae": float(mean_absolute_error(y_test, naive_b)),
        "test_r2": float(r2_score(y_test, naive_b)),
    })
    print(f"{'Naive baseline (price per mile)':<30} (rate ${rate:.2f}/mile) test RMSE ${rows[1]['test_rmse']:.2f}")

    results_table = pd.DataFrame(rows)
    naive_rmse = float(results_table.loc[0, "test_rmse"])
    results_table["improvement_vs_mean_baseline_pct"] = (
        (naive_rmse - results_table["test_rmse"]) / naive_rmse * 100).round(2)
    results_table.round(4).to_csv(OUT_DIR / "model_results.csv", index=False, encoding="utf-8")

    # ---------------------------------------------------------------
    # 5. Compare and explain
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 3: RMSE comparison (test set, in dollars)")
    print("=" * 70)
    print(results_table[["model", "cv_rmse_mean", "test_rmse", "test_mae", "test_r2",
                         "improvement_vs_mean_baseline_pct"]].round(3).to_string(index=False))

    real_models = results_table[~results_table["model"].str.startswith("Naive")]
    best_name = real_models.sort_values("cv_rmse_mean").iloc[0]["model"]
    best_row = results_table[results_table["model"] == best_name].iloc[0]
    best_model, best_predictions = fitted[best_name]
    print(f"\nBest model by cross-validated RMSE: {best_name}")
    print(f"Its test RMSE is ${best_row['test_rmse']:.2f} versus ${naive_rmse:.2f} for the naive mean baseline "
          f"({best_row['improvement_vs_mean_baseline_pct']:.1f}% lower error).")

    # Where does the best model make bigger errors?
    bands = pd.cut(X_test["trip_distance"], bins=[0, 2, 5, 10, np.inf], labels=["0-2 mi", "2-5 mi", "5-10 mi", "10+ mi"])
    band_rows = []
    for band in bands.cat.categories:
        mask = (bands == band).to_numpy()
        if mask.sum() > 0:
            band_rows.append({"distance_band": band,
                              "trips": int(mask.sum()),
                              "rmse": float(root_mean_squared_error(y_test[mask], best_predictions[mask]))})
    band_table = pd.DataFrame(band_rows)
    print("\nBest model RMSE by trip distance:")
    print(band_table.round(2).to_string(index=False))
    band_table.to_csv(OUT_DIR / "model_error_by_distance.csv", index=False, encoding="utf-8")

    with open(OUT_DIR / "fare_model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    print("\nModel saved: outputs/fare_model.pkl")

    print("\nLimitations and possible improvements:")
    print(" - Distance and duration are only known AFTER a trip, so this model estimates a fare, it cannot quote one in advance.")
    print(" - Zone IDs are treated as numbers; target encoding or distance between zones would use geography better.")
    print(" - Random split: a time-based split (train Jan-Feb, test Mar) would test future performance more honestly.")
    print(" - Not included: traffic, weather, tolls, events, surge-like conditions.")

    save_results("model", {
        "target": TARGET,
        "features": FEATURES,
        "rows_used": int(len(data)),
        "table": json.loads(results_table.round(4).to_json(orient="records")),
        "best_model": best_name,
        "best_test_rmse": float(best_row["test_rmse"]),
        "naive_mean_rmse": naive_rmse,
        "improvement_pct": float(best_row["improvement_vs_mean_baseline_pct"]),
        "best_test_r2": float(best_row["test_r2"]),
        "price_per_mile_rate": rate,
        "error_by_distance": json.loads(band_table.round(3).to_json(orient="records")),
    })

    elapsed = time.time() - START_TIME
    log_runtime("06_fare_prediction", elapsed)
    print(f"\nScript finished in {elapsed:.1f} seconds.")


# ====================================================================
# STAGE 7: One-page PDF report, README results and LinkedIn text
# ====================================================================
def stage_7():
    """One-page PDF report, README results and LinkedIn text."""
    START_TIME = time.time()

    CHART_DIR = OUT_DIR / "charts"
    PDF_FILE = OUT_DIR / "summary_report.pdf"


    def fmt_p(p):
        return "< 0.001" if p < 0.001 else f"{p:.4f}"


    # ---------------------------------------------------------------
    # 1. Load real results
    # ---------------------------------------------------------------
    results_path = OUT_DIR / "results.json"
    if not results_path.exists():
        print("ERROR: outputs/results.json not found. Run stages 1 to 6 first.")
        sys.exit(1)
    R = json.loads(results_path.read_text(encoding="utf-8"))
    for section in ["load", "cleaning", "features", "eda", "hypotheses", "model"]:
        if section not in R:
            print(f"ERROR: results for '{section}' are missing. Run the earlier stages first.")
            sys.exit(1)

    load, clean, feat, eda, hyp, model = R["load"], R["cleaning"], R["features"], R["eda"], R["hypotheses"], R["model"]

    # Run time of scripts 01-06 (this script's own time is added at the very end)
    runtime_file = OUT_DIR / "runtime_log.csv"
    runtimes = pd.read_csv(runtime_file) if runtime_file.exists() else pd.DataFrame(columns=["script", "seconds"])
    runtimes = runtimes[runtimes["script"] != "07_final_report"]
    pipeline_seconds = float(runtimes["seconds"].sum()) + (time.time() - START_TIME)
    pipeline_minutes = pipeline_seconds / 60
    target_text = ("met" if pipeline_minutes < 10 else "NOT met")
    runtime_sentence = (f"Measured run time of all seven scripts on this computer: {pipeline_minutes:.1f} minutes "
                        f"({pipeline_seconds:.0f} s, excluding downloads). The 10-minute target was {target_text}.")

    # ---------------------------------------------------------------
    # 2. Text blocks built from the real numbers
    # ---------------------------------------------------------------
    cleaning_text = (f"{load['total_rows']:,} Yellow Taxi trips (Jan-Mar 2025) were loaded; {clean['removed_rows']:,} "
                     f"({clean['removed_pct']:.2f}%) were removed by 12 documented rules, leaving {clean['cleaned_rows']:,}. "
                     f"Every rule is counted in outputs/cleaning_log.csv and removed rows are kept in a separate file.")

    findings = [
        f"Typical (median) fare is ${eda['median_fare']:.2f} (mean ${eda['mean_fare']:.2f}); median trip is "
        f"{eda['median_distance']:.2f} miles and {eda['median_duration_min']:.1f} minutes.",
        f"Fare grows with distance (correlation {eda['fare_distance_correlation']:.2f}), about ${eda['fare_per_extra_mile']:.2f} per extra mile.",
        f"Demand peaks on {eda['peak_day']} at hour {eda['peak_hour']}; {eda['top_pickup_borough']} has "
        f"{eda['top_borough_share_pct']:.1f}% of pickups.",
        f"Airport trips are {eda['airport_trip_share_pct']:.1f}% of trips with an average fare of ${eda['airport_avg_fare']:.2f} "
        f"versus ${eda['non_airport_avg_fare']:.2f} for other trips.",
        f"{eda['card_share_pct']:.1f}% of trips are paid by card; median card tip is {eda['median_tip_pct_card']:.1f}% of the fare "
        f"and {eda['zero_tip_share_card_pct']:.1f}% of card trips have no tip.",
    ]

    model_table = pd.DataFrame(model["table"])
    best_name = model["best_model"]
    model_sentence = (f"{best_name} predicts fares with a test RMSE of ${model['best_test_rmse']:.2f}, compared with "
                      f"${model['naive_mean_rmse']:.2f} for always guessing the average fare "
                      f"({model['improvement_pct']:.1f}% lower error; R-squared {model['best_test_r2']:.3f}).")

    limitations = [
        "Cash tips are not recorded, so tip results describe credit-card trips only.",
        "Cleaning limits (80 mph, 24 hours, 99.9th percentile) are judgement calls and may remove some genuine trips.",
        "Distance and duration are known only after a trip, so the model estimates fares rather than quoting them in advance.",
        "Three months of one year cannot show seasonality; statistical tests use a 500,000-trip random sample and "
        "p-values are tiny with large samples, so effect sizes matter more.",
        "Only metered fare was modelled; traffic, weather, tolls and events were not included.",
        "Tip percentage is measured against the metered fare only (not tolls or surcharges), so it is higher than a tip "
        "calculated on the full bill.",
    ]


    # ---------------------------------------------------------------
    # 3. Build the one-page PDF (shrinks automatically until it fits one page)
    # ---------------------------------------------------------------
    def build_pdf(scale):
        base = 8.2 * scale
        title = ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=15 * scale, leading=18 * scale,
                               textColor=colors.HexColor("#1F4E79"))
        sub = ParagraphStyle("s", fontName="Helvetica", fontSize=base, leading=base * 1.25, textColor=colors.grey)
        head = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=base + 1.8, leading=(base + 1.8) * 1.2,
                              textColor=colors.HexColor("#1F4E79"), spaceBefore=4 * scale, spaceAfter=1.5 * scale)
        body = ParagraphStyle("b", fontName="Helvetica", fontSize=base, leading=base * 1.28)
        bullet = ParagraphStyle("bl", parent=body, leftIndent=9, bulletIndent=0)
        cell = ParagraphStyle("c", fontName="Helvetica", fontSize=base - 0.6, leading=(base - 0.6) * 1.2)
        cell_b = ParagraphStyle("cb", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)

        def table(data, widths):
            t = Table(data, colWidths=widths)
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6FA")]),
                ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
            ]))
            return t

        story = [
            Paragraph("NYC Yellow Taxi: Fare, Tip and Demand Analysis", title),
            Paragraph("Pricing study summary | Data: NYC TLC Yellow Taxi Trip Records, January-March 2025", sub),
            Paragraph("Data and cleaning", head),
            Paragraph(escape(cleaning_text), body),
            Paragraph("Key findings", head),
        ]
        for item in findings:
            story.append(Paragraph(escape(item), bullet, bulletText="-"))

        story.append(Paragraph("Hypothesis tests (significance level 0.0167, Bonferroni for 3 tests)", head))
        rows = [[Paragraph(h, cell_b) for h in ["Hypothesis", "Test", "p-value", "Effect size", "Plain-language result"]]]
        for h in hyp:
            text = h["interpretation"].split(". ")[0] + "."
            rows.append([
                Paragraph(escape(h["hypothesis"]), cell),
                Paragraph(escape(h["test"].split(" (")[0]), cell),
                Paragraph(fmt_p(h["p_value"]), cell),
                Paragraph(escape(f"{h['effect_size']} ({h['effect_magnitude']})"), cell),
                Paragraph(escape(text), cell),
            ])
        story.append(table(rows, [38 * mm, 27 * mm, 15 * mm, 28 * mm, 78 * mm]))

        story.append(Paragraph("Fare prediction model (RMSE in dollars, lower is better)", head))
        mrows = [[Paragraph(h, cell_b) for h in ["Model", "CV RMSE", "Test RMSE", "Test R-squared", "Error vs mean baseline"]]]
        for _, r in model_table.iterrows():
            cv = "-" if pd.isna(r["cv_rmse_mean"]) else f"${r['cv_rmse_mean']:.2f}"
            mrows.append([Paragraph(escape(r["model"]), cell), Paragraph(cv, cell),
                          Paragraph(f"${r['test_rmse']:.2f}", cell), Paragraph(f"{r['test_r2']:.3f}", cell),
                          Paragraph(f"{r['improvement_vs_mean_baseline_pct']:.1f}% lower", cell)])
        story.append(table(mrows, [62 * mm, 22 * mm, 24 * mm, 24 * mm, 34 * mm]))
        story.append(Spacer(1, 2))
        story.append(Paragraph(escape(model_sentence), body))

        # two charts side by side
        images = []
        for filename in ["05_demand_heatmap_hour_weekday.png", "03_fare_vs_distance.png"]:
            path = CHART_DIR / filename
            if path.exists():
                width_px, height_px = ImageReader(str(path)).getSize()
                width = 88 * mm * scale
                images.append(Image(str(path), width=width, height=width * height_px / width_px))
        if images:
            story.append(Spacer(1, 3))
            story.append(Table([images], colWidths=[93 * mm * scale] * len(images)))

        story.append(Paragraph("Limitations", head))
        for item in limitations:
            story.append(Paragraph(escape(item), bullet, bulletText="-"))
        story.append(Spacer(1, 2))
        story.append(Paragraph(escape(runtime_sentence), sub))

        doc = SimpleDocTemplate(str(PDF_FILE), pagesize=A4, leftMargin=12 * mm, rightMargin=12 * mm,
                                topMargin=10 * mm, bottomMargin=9 * mm,
                                title="NYC Taxi Data Exploration - Summary", author="Data Analytics Portfolio")
        doc.build(story)
        return doc.page


    print("=" * 70)
    print("Building one-page PDF report")
    print("=" * 70)
    fitted_scale = None
    for scale in [1.0, 0.94, 0.88, 0.82, 0.76, 0.70, 0.64]:
        pages = build_pdf(scale)
        print(f"  size {scale:.2f}: {pages} page(s)")
        if pages == 1:
            fitted_scale = scale
            break
    if fitted_scale is None:
        print("WARNING: the report did not fit on one page even at the smallest size.")
    else:
        print("Saved:", PDF_FILE)

    # ---------------------------------------------------------------
    # 4. README results section (real numbers)
    # ---------------------------------------------------------------
    lines = ["## Results", "", "### Data and cleaning", cleaning_text, "", "### Key findings", ""]
    lines += [f"- {item}" for item in findings]
    lines += ["", "### Hypothesis tests", "",
              "| Hypothesis | Test | p-value | Effect size | Result |", "|---|---|---|---|---|"]
    for h in hyp:
        lines.append(f"| {h['hypothesis']} | {h['test'].split(' (')[0]} | {fmt_p(h['p_value'])} | "
                     f"{h['effect_size']} ({h['effect_magnitude']}) | {h['interpretation'].split('. ')[0]}. |")
    lines += ["", "### Machine learning: fare prediction", "",
              "| Model | CV RMSE | Test RMSE | Test R-squared |", "|---|---|---|---|"]
    for _, r in model_table.iterrows():
        cv = "-" if pd.isna(r["cv_rmse_mean"]) else f"${r['cv_rmse_mean']:.2f}"
        lines.append(f"| {r['model']} | {cv} | ${r['test_rmse']:.2f} | {r['test_r2']:.3f} |")
    lines += ["", model_sentence, "", "### Run time", runtime_sentence, "", "### Limitations", ""]
    lines += [f"- {item}" for item in limitations]
    (OUT_DIR / "results_for_readme.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved: outputs/results_for_readme.md")

    # ---------------------------------------------------------------
    # 5. LinkedIn description (only real results)
    # ---------------------------------------------------------------
    linkedin = f"""NYC Taxi Data Exploration and Analysis (Python)

    I built an end-to-end data analytics project on {load['total_rows']:,} NYC Yellow Taxi trips (Jan-Mar 2025, public NYC TLC data) to study fare, tip and demand patterns for a pricing study.

    What I did:
    - Loaded and combined three monthly Parquet files with memory-efficient data types (pandas, PyArrow).
    - Cleaned the data with 12 documented rules, logging every row removed ({clean['removed_rows']:,} rows, {clean['removed_pct']:.2f}% of the data) in a cleaning log.
    - Joined the taxi-zone lookup and engineered features (hour, weekday, trip duration, speed, fare per mile, tip percentage, airport flag, borough/zone).
    - Produced 10 charts with matplotlib and seaborn, including a demand heatmap by hour and weekday.
    - Ran 3 hypothesis tests with SciPy (Kruskal-Wallis, Mann-Whitney U, Welch t-test) and reported effect sizes, not just p-values.
    - Built a baseline fare-prediction model with scikit-learn and 5-fold cross-validation: test RMSE ${model['best_test_rmse']:.2f} versus ${model['naive_mean_rmse']:.2f} for a naive average-fare estimate.
    - Generated a one-page PDF summary with ReportLab. Full pipeline run time measured: {pipeline_minutes:.1f} minutes.

    Skills: Python, pandas, NumPy, data cleaning, feature engineering, exploratory data analysis, data visualisation, hypothesis testing, scikit-learn, reproducible workflows.

    Code and report: <add your GitHub link here>
    #DataAnalytics #Python #Pandas #DataVisualization #MachineLearning
    """
    (OUT_DIR / "linkedin_description.txt").write_text(linkedin.replace("\n    ", "\n"), encoding="utf-8")
    print("Saved: outputs/linkedin_description.txt")

    elapsed = time.time() - START_TIME
    log_runtime("07_final_report", elapsed)
    print(f"\nScript finished in {elapsed:.1f} seconds.")
    print(runtime_sentence)


# ====================================================================
# STAGE 8: Animated taxi simulation window (or GIF with --save)
# ====================================================================
# ---------------------------------------------------------------
# Settings you can change
# ---------------------------------------------------------------
GRID_COLS = 16              # streets running left-right
GRID_ROWS = 10              # streets running up-down
BLOCK_MILES = 0.1           # assumed length of one city block (miles)
TIME_SCALE = 3.0            # simulated minutes per real second (at speed 1x)
PEAK_PASSENGERS_PER_MIN = 1.4   # new passengers per simulated minute in the busiest hour
MAX_WAITING = 30            # stop adding passengers when this many are waiting
START_FLEET = 24
START_HOUR = 8
SIM_SEED = 42
FRAME_INTERVAL_MS = 40

SIM_FEATURE_FILE = OUT_DIR / "feature_engineered_taxi_q1_2025.parquet"

# Colours
BG, PANEL, PANEL_EDGE = "#0B1220", "#121B2D", "#22304A"
LAND, WATER, SHORE = "#0E1626", "#0C2340", "#1E3A5F"
ROAD, ROAD_MAJOR, PARK = "#232E42", "#2D3B55", "#10301F"
ACCENT, TEXT, MUTED = "#FACC15", "#E5E7EB", "#94A3B8"
COL_IDLE, COL_PICKUP, COL_DRIVE, COL_WAIT = "#FACC15", "#FDE68A", "#F97316", "#60A5FA"
GREEN = "#34D399"


def esc(text):
    """'$' starts math mode in Matplotlib text, so escape it."""
    return text.replace("$", r"\$")


# ---------------------------------------------------------------
# 1. Inputs: real data if available, otherwise illustrative numbers
# ---------------------------------------------------------------
def sim_illustrative_inputs():
    hours = np.arange(24)

    def bump(h, centre, width):
        return np.exp(-((h - centre) ** 2) / (2 * width ** 2))

    demand = 0.12 + 0.88 * np.minimum(
        1.0, 0.9 * bump(hours, 8.5, 2) + bump(hours, 18, 2.8) + 0.35 * bump(hours, 13, 3))
    mph = 14.0 - 5.0 * demand                  # busier hours are slower (assumption)
    return {"demand": demand, "mph": mph, "fare_base": 3.0, "fare_per_mile": 3.0,
            "source": "ILLUSTRATIVE numbers (no real data file found)", "real": False}


def sim_load_inputs():
    if not SIM_FEATURE_FILE.exists():
        print("Real data file not found, using illustrative numbers:")
        print("  ", SIM_FEATURE_FILE)
        return sim_illustrative_inputs()
    try:
        df = pd.read_parquet(SIM_FEATURE_FILE, columns=[
            "pickup_hour", "trip_distance", "trip_duration_minutes", "fare_amount"])
        counts = df.groupby("pickup_hour").size().reindex(range(24), fill_value=0)
        demand = (counts / counts.max()).to_numpy(dtype=float)

        grouped = df.groupby("pickup_hour")
        miles = grouped["trip_distance"].sum().reindex(range(24))
        hours = grouped["trip_duration_minutes"].sum().reindex(range(24)) / 60
        mph = (miles / hours).to_numpy(dtype=float)
        mph = np.where(np.isfinite(mph), np.clip(mph, 4, 30), 11.0)

        sample = df.sample(n=min(200_000, len(df)), random_state=SIM_SEED)
        slope, intercept = np.polyfit(sample["trip_distance"].astype(float),
                                      sample["fare_amount"].astype(float), 1)
        print(f"Using REAL data from {SIM_FEATURE_FILE.name}: {len(df):,} trips")
        print(f"  fare formula: ${intercept:.2f} + ${slope:.2f} per mile (fitted to the data)")
        return {"demand": demand, "mph": mph, "fare_base": float(intercept),
                "fare_per_mile": float(slope),
                "source": f"REAL data: {len(df):,} NYC yellow taxi trips (Jan-Mar 2025)", "real": True}
    except Exception as error:
        print("Could not read the real data file:", error)
        print("Using illustrative numbers instead.")
        return sim_illustrative_inputs()


# ---------------------------------------------------------------
# 2. The simulation (no drawing code here)
# ---------------------------------------------------------------
class Taxi:
    def __init__(self, x, y):
        self.x, self.y = float(x), float(y)
        self.tx, self.ty = float(x), float(y)
        self.state = "idle"            # idle -> pickup -> drive -> idle
        self.passenger = None
        self.heading = (1, 0)


class Passenger:
    def __init__(self, x, y, dx, dy, created):
        self.x, self.y, self.dx, self.dy = x, y, dx, dy
        self.created = created
        self.taxi = None
        self.boarded = False


class Simulation:
    def __init__(self, inputs, fleet, hour):
        self.inputs = inputs
        self.rng = np.random.default_rng(SIM_SEED)
        self.taxis, self.passengers = [], []
        self.minutes = hour * 60.0
        self.total_minutes = 0.0
        self.events = []                 # finished trips, used for "+$" pop-ups
        self.set_fleet(fleet)
        self.reset_counters()

    # ----- helpers
    def hour(self):
        return int(self.minutes // 60) % 24

    def random_node(self):
        return int(self.rng.integers(0, GRID_COLS + 1)), int(self.rng.integers(0, GRID_ROWS + 1))

    def set_fleet(self, size):
        while len(self.taxis) < size:
            x, y = self.random_node()
            self.taxis.append(Taxi(x, y))
        while len(self.taxis) > size:
            taxi = self.taxis.pop()
            if taxi.passenger is not None:          # release their passenger
                taxi.passenger.taxi = None
                taxi.passenger.boarded = False

    def reset_counters(self):
        self.trips, self.revenue = 0, 0.0
        self.wait_sum, self.wait_count = 0.0, 0
        self.trips_by_hour = np.zeros(24)

    # ----- one time step
    def step(self, sim_minutes):
        hour = self.hour()
        self.minutes = (self.minutes + sim_minutes) % 1440
        self.total_minutes += sim_minutes

        # new passengers (Poisson process: more demand -> more arrivals)
        expected = PEAK_PASSENGERS_PER_MIN * self.inputs["demand"][hour] * sim_minutes
        for _ in range(int(self.rng.poisson(expected))):
            if len(self.passengers) < MAX_WAITING:
                self.spawn_passenger()

        self.dispatch()
        blocks_per_min = self.inputs["mph"][hour] / (BLOCK_MILES * 60)
        for taxi in self.taxis:
            self.move(taxi, blocks_per_min * sim_minutes)

    def spawn_passenger(self):
        ax, ay = self.random_node()
        bx, by = self.random_node()
        for _ in range(20):                          # destination at least 3 blocks away
            if abs(ax - bx) + abs(ay - by) >= 3:
                break
            bx, by = self.random_node()
        self.passengers.append(Passenger(ax, ay, bx, by, self.total_minutes))

    def dispatch(self):
        for p in self.passengers:
            if p.taxi is not None:
                continue
            best, best_distance = None, 10 ** 9
            for taxi in self.taxis:
                if taxi.state == "idle":
                    distance = abs(taxi.x - p.x) + abs(taxi.y - p.y)
                    if distance < best_distance:
                        best, best_distance = taxi, distance
            if best is not None:
                best.state, best.passenger, p.taxi = "pickup", p, best
                best.tx, best.ty = p.x, p.y

    def arrive(self, taxi):
        if taxi.state == "idle":                     # cruise: pick a neighbouring crossing
            options = []
            if taxi.x > 0: options.append((-1, 0))
            if taxi.x < GRID_COLS: options.append((1, 0))
            if taxi.y > 0: options.append((0, -1))
            if taxi.y < GRID_ROWS: options.append((0, 1))
            if taxi.heading in options and self.rng.random() < 0.6:
                step = taxi.heading                  # keep going straight most of the time
            else:
                step = options[int(self.rng.integers(0, len(options)))]
            taxi.tx, taxi.ty = taxi.x + step[0], taxi.y + step[1]
        elif taxi.state == "pickup":
            p = taxi.passenger
            p.boarded = True
            self.wait_sum += self.total_minutes - p.created
            self.wait_count += 1
            taxi.state = "drive"
            taxi.tx, taxi.ty = p.dx, p.dy
        elif taxi.state == "drive":
            p = taxi.passenger
            miles = (abs(p.dx - p.x) + abs(p.dy - p.y)) * BLOCK_MILES
            fare = self.inputs["fare_base"] + self.inputs["fare_per_mile"] * miles
            self.revenue += fare
            self.trips += 1
            self.trips_by_hour[self.hour()] += 1
            self.events.append({"x": p.dx, "y": p.dy, "fare": fare})
            self.passengers.remove(p)
            taxi.passenger, taxi.state = None, "idle"

    def move(self, taxi, distance):
        guard = 0
        while distance > 1e-9 and guard < 50:
            guard += 1
            dx, dy = taxi.tx - taxi.x, taxi.ty - taxi.y
            if dx == 0 and dy == 0:
                self.arrive(taxi)
                if taxi.tx == taxi.x and taxi.ty == taxi.y:
                    break
                continue
            if dx != 0:                              # move along the street left/right first
                amount = min(abs(dx), distance)
                taxi.x = taxi.tx if amount == abs(dx) else taxi.x + np.sign(dx) * amount
                taxi.heading = (int(np.sign(dx)), 0)
            else:
                amount = min(abs(dy), distance)
                taxi.y = taxi.ty if amount == abs(dy) else taxi.y + np.sign(dy) * amount
                taxi.heading = (0, int(np.sign(dy)))
            distance -= amount


# ---------------------------------------------------------------
# 3. Drawing
# ---------------------------------------------------------------
# Car shapes, drawn pointing east (right). Each taxi is turned to face the way it drives.
CAR_SCALE = 0.95
CAR_BODY = CAR_SCALE * np.array([(-0.28, -0.10), (-0.25, -0.14), (0.22, -0.14), (0.29, -0.08),
                                 (0.29, 0.08), (0.22, 0.14), (-0.25, 0.14), (-0.28, 0.10)])
CAR_WINDOWS = CAR_SCALE * np.array([(-0.11, -0.10), (0.08, -0.10), (0.17, -0.06),
                                    (0.17, 0.06), (0.08, 0.10), (-0.11, 0.10)])
CAR_SIGN = CAR_SCALE * np.array([(-0.04, -0.045), (0.02, -0.045), (0.02, 0.045), (-0.04, 0.045)])
CAR_WHEELS = [CAR_SCALE * np.array([(cx - 0.055, cy - 0.025), (cx + 0.055, cy - 0.025),
                                    (cx + 0.055, cy + 0.025), (cx - 0.055, cy + 0.025)])
              for cx in (-0.17, 0.15) for cy in (-0.15, 0.15)]
STATE_COLOUR = {"idle": COL_IDLE, "pickup": COL_PICKUP, "drive": COL_DRIVE}


def place_shape(shape, x, y, heading):
    """Rotate a car shape to face 'heading' and move it to the taxi position."""
    hx, hy = heading
    rotation = np.array([[hx, -hy], [hy, hx]], dtype=float)
    return shape @ rotation.T + np.array([x, y])


def draw_taxis(parts, taxis):
    shadow, wheels, body, windows, sign = parts
    body_verts = [place_shape(CAR_BODY, t.x, t.y, t.heading) for t in taxis]
    body.set_verts(body_verts)
    body.set_facecolor([STATE_COLOUR[t.state] for t in taxis])
    shadow.set_verts([v + np.array([0.04, -0.04]) for v in body_verts])
    windows.set_verts([place_shape(CAR_WINDOWS, t.x, t.y, t.heading) for t in taxis])
    sign.set_verts([place_shape(CAR_SIGN, t.x, t.y, t.heading) for t in taxis])
    wheels.set_verts([place_shape(w, t.x, t.y, t.heading) for t in taxis for w in CAR_WHEELS])


def route_lines(taxis):
    """Dashed route for every taxi that is heading somewhere (streets are followed left/right first)."""
    segments, colours = [], []
    for t in taxis:
        if t.state == "idle":
            continue
        points = [(t.x, t.y)]
        if t.x != t.tx:
            points.append((t.tx, t.y))
        if (t.tx, t.ty) != points[-1]:
            points.append((t.tx, t.ty))
        if len(points) > 1:
            segments.append(np.array(points))
            colours.append(COL_DRIVE if t.state == "drive" else COL_PICKUP)
    return segments, colours


def draw_city(ax):
    """Static background: rivers, blocks, park, streets and avenues."""
    rng = np.random.default_rng(7)
    ax.set_xlim(-1.4, GRID_COLS + 1.4)
    ax.set_ylim(-0.9, GRID_ROWS + 0.9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor(BG)

    ax.add_patch(Rectangle((-0.45, -0.9), GRID_COLS + 0.9, GRID_ROWS + 1.8, color=LAND, zorder=0))
    ax.add_patch(Rectangle((-1.4, -0.9), 0.95, GRID_ROWS + 1.8, color=WATER, zorder=0))
    ax.add_patch(Rectangle((GRID_COLS + 0.45, -0.9), 0.95, GRID_ROWS + 1.8, color=WATER, zorder=0))
    ax.vlines([-0.45, GRID_COLS + 0.45], -0.9, GRID_ROWS + 0.9, colors=SHORE, linewidth=2, zorder=0.5)
    for y in np.linspace(-0.6, GRID_ROWS + 0.6, 9):             # faint water ripples
        ax.plot([-1.25, -0.7], [y, y], color="#123A63", linewidth=1, alpha=0.6, zorder=0.5)
        ax.plot([GRID_COLS + 0.7, GRID_COLS + 1.25], [y + 0.3, y + 0.3], color="#123A63",
                linewidth=1, alpha=0.6, zorder=0.5)

    park_cols, park_rows = range(6, 9), range(4, 7)
    block_polys, block_cols, roof_polys, roof_cols = [], [], [], []
    for i in range(GRID_COLS):
        for j in range(GRID_ROWS):
            x0, y0, x1, y1 = i + 0.13, j + 0.13, i + 0.87, j + 0.87
            block_polys.append([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
            if i in park_cols and j in park_rows:
                block_cols.append(PARK)
                continue
            shade = rng.choice(["#111A2B", "#131D30", "#15203A", "#101827"])
            block_cols.append(shade)
            inset = 0.10 + 0.08 * rng.random()
            roof_polys.append([(x0 + inset, y0 + inset), (x1 - inset, y0 + inset),
                               (x1 - inset, y1 - inset), (x0 + inset, y1 - inset)])
            roof_cols.append(rng.choice(["#1A2740", "#18233B", "#1C2B47", "#16213A"]))
    ax.add_collection(PolyCollection(block_polys, facecolors=block_cols, edgecolors="none", zorder=1))
    ax.add_collection(PolyCollection(roof_polys, facecolors=roof_cols, edgecolors="none", zorder=1.2))

    trees = np.array([(6.2 + 2.6 * rng.random(), 4.2 + 2.6 * rng.random()) for _ in range(70)])
    ax.scatter(trees[:, 0], trees[:, 1], s=14, c="#1B6B3F", alpha=0.7, zorder=1.3, linewidths=0)

    minor_x = [i for i in range(GRID_COLS + 1) if i % 4]
    major_x = [i for i in range(GRID_COLS + 1) if i % 4 == 0]
    minor_y = [j for j in range(GRID_ROWS + 1) if j % 3]
    major_y = [j for j in range(GRID_ROWS + 1) if j % 3 == 0]
    ax.vlines(minor_x, 0, GRID_ROWS, colors=ROAD, linewidth=9, zorder=2)
    ax.hlines(minor_y, 0, GRID_COLS, colors=ROAD, linewidth=9, zorder=2)
    ax.vlines(major_x, 0, GRID_ROWS, colors=ROAD_MAJOR, linewidth=12, zorder=2.1)
    ax.hlines(major_y, 0, GRID_COLS, colors=ROAD_MAJOR, linewidth=12, zorder=2.1)
    dash = (0, (3, 6))
    ax.vlines(major_x, 0, GRID_ROWS, colors=ACCENT, linewidth=0.8, alpha=0.35, linestyles=[dash], zorder=2.2)
    ax.hlines(major_y, 0, GRID_COLS, colors=ACCENT, linewidth=0.8, alpha=0.35, linestyles=[dash], zorder=2.2)
    ax.text(-0.95, GRID_ROWS / 2, "WEST RIVER", color="#2B5B8E", fontsize=8, rotation=90,
            ha="center", va="center", zorder=1)
    ax.text(GRID_COLS + 0.95, GRID_ROWS / 2, "EAST RIVER", color="#2B5B8E", fontsize=8, rotation=270,
            ha="center", va="center", zorder=1)
    ax.text(7.5, 5.5, "PARK", color="#2F8F5B", fontsize=9, ha="center", va="center", alpha=0.8, zorder=1.4)


def make_card(fig, x, y, w, h, title, colour=TEXT):
    """A small KPI card. Returns the value text so it can be updated."""
    card = fig.add_axes([x, y, w, h], facecolor=PANEL)
    card.set_xticks([])
    card.set_yticks([])
    for spine in card.spines.values():
        spine.set_color(PANEL_EDGE)
    card.text(0.08, 0.74, title, color=MUTED, fontsize=7.5, transform=card.transAxes)
    return card.text(0.08, 0.20, "-", color=colour, fontsize=17, fontweight="bold", transform=card.transAxes)


def style_chart(ax, title):
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=TEXT, fontsize=9, fontweight="bold", loc="left", pad=6)
    ax.tick_params(colors=MUTED, labelsize=7, length=0)
    for name, spine in ax.spines.items():
        spine.set_visible(name == "bottom")
        spine.set_color(PANEL_EDGE)
    ax.set_yticks([])


def sim_build_figure(sim):
    fig = plt.figure(figsize=(15, 8.4), facecolor=BG)
    ui = {}

    # ----- header
    fig.text(0.02, 0.955, "NYC TAXI OPERATIONS SIMULATION", color=TEXT, fontsize=18, fontweight="bold")
    fig.text(0.02, 0.925, esc(sim.inputs["source"]), color=MUTED, fontsize=9)
    ui["clock"] = fig.text(0.98, 0.962, "08:00", color=ACCENT, fontsize=26, fontweight="bold",
                           ha="right", va="center", family="monospace")
    ui["period"] = fig.text(0.98, 0.915, "", color=MUTED, fontsize=9, ha="right", va="center")

    # ----- city map
    ax = fig.add_axes([0.02, 0.17, 0.63, 0.74])
    draw_city(ax)
    routes = LineCollection([], linewidths=1.6, linestyles=[(0, (3, 3))], alpha=0.75, zorder=3)
    dest = ax.scatter([], [], marker="D", s=55, c="white", edgecolors=COL_DRIVE, linewidths=1.6, zorder=3.5)
    glow = ax.scatter([], [], marker="o", s=260, c=COL_WAIT, alpha=0.18, linewidths=0, zorder=3.6)
    waiting = ax.scatter([], [], marker="o", s=70, c=COL_WAIT, edgecolors="white", linewidths=1, zorder=3.7)
    shadow = PolyCollection([], facecolors="black", alpha=0.45, edgecolors="none", zorder=3.8)
    wheels = PolyCollection([], facecolors="black", edgecolors="none", zorder=3.9)
    body = PolyCollection([], edgecolors="black", linewidths=0.8, zorder=4)
    windows = PolyCollection([], facecolors="#1E293B", edgecolors="none", zorder=4.1)
    sign = PolyCollection([], facecolors="white", edgecolors="black", linewidths=0.4, zorder=4.2)
    for artist in (routes, shadow, wheels, body, windows, sign):
        ax.add_collection(artist)
    ui.update(routes=routes, dest=dest, glow=glow, waiting=waiting, car_parts=(shadow, wheels, body, windows, sign))
    ui["popups"] = [{"text": ax.text(0, 0, "", color=GREEN, fontsize=11, fontweight="bold", ha="center",
                                     va="center", zorder=10, visible=False), "age": 0, "x": 0, "y": 0}
                    for _ in range(10)]

    # ----- KPI cards (right panel)
    names = ["TRIPS COMPLETED", "REVENUE", "AVERAGE FARE", "WAITING NOW", "AVG PASSENGER WAIT", "FLEET WITH FARE"]
    colours = [TEXT, GREEN, TEXT, COL_WAIT, TEXT, COL_DRIVE]
    ui["kpi"] = []
    for index, (name, colour) in enumerate(zip(names, colours)):
        col, row = index % 3, index // 3
        ui["kpi"].append(make_card(fig, 0.665 + col * 0.1085, 0.807 - row * 0.101, 0.098, 0.088, name, colour))

    # ----- chart: real demand by hour
    ax_demand = fig.add_axes([0.675, 0.545, 0.30, 0.125])
    style_chart(ax_demand, "Demand by hour (from the data)" if sim.inputs["real"] else "Demand by hour (illustrative)")
    ui["demand_bars"] = ax_demand.bar(range(24), sim.inputs["demand"], color="#334155", width=0.75)
    ax_demand.set_xticks([0, 6, 12, 18, 23])
    ax_demand.set_ylim(0, 1.1)

    # ----- chart: simulated trips by hour
    ax_trips = fig.add_axes([0.675, 0.37, 0.30, 0.125])
    style_chart(ax_trips, "Simulated trips by hour")
    ui["trip_bars"] = ax_trips.bar(range(24), np.zeros(24), color="#3B82F6", width=0.75)
    ax_trips.set_xticks([0, 6, 12, 18, 23])
    ax_trips.set_ylim(0, 5)
    ui["ax_trips"] = ax_trips

    # ----- fleet status bar
    ax_fleet = fig.add_axes([0.675, 0.225, 0.30, 0.045])
    style_chart(ax_fleet, "Fleet status")
    ax_fleet.spines["bottom"].set_visible(False)
    ax_fleet.set_xticks([])
    ax_fleet.set_ylim(0, 1)
    ui["fleet_rects"] = []
    for colour in (COL_IDLE, COL_PICKUP, COL_DRIVE):
        rect = Rectangle((0, 0.1), 0, 0.8, facecolor=colour, edgecolor="none")
        ax_fleet.add_patch(rect)
        ui["fleet_rects"].append(rect)
    ui["ax_fleet"] = ax_fleet
    ui["fleet_text"] = fig.text(0.675, 0.195, "", color=MUTED, fontsize=8)

    # ----- legend and notes
    legend = [("Cruising taxi", COL_IDLE), ("Heading to pickup", COL_PICKUP),
              ("Carrying passenger", COL_DRIVE), ("Waiting passenger", COL_WAIT)]
    handles = [Line2D([0], [0], marker="o" if label.startswith("Waiting") else ">", linestyle="none",
                      markerfacecolor=colour, markeredgecolor="black", markersize=10, label=label)
               for label, colour in legend]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, 0.132), ncol=4, frameon=False,
               labelcolor=TEXT, fontsize=9, columnspacing=2.5)
    fig.text(0.02, 0.014,
             esc(f"Simulation of historical patterns, not live tracking.  Fare = ${sim.inputs['fare_base']:.2f} + "
                 f"${sim.inputs['fare_per_mile']:.2f} per mile"
                 + (" (fitted to real trips)" if sim.inputs["real"] else " (assumed)")
                 + ".  1 block = 0.1 mile (assumed)."),
             color=MUTED, fontsize=8)

    # ----- controls
    def slider(y, label, low, high, value, step):
        ax_s = fig.add_axes([0.085, y, 0.33, 0.017], facecolor="#1E293B")
        s = Slider(ax_s, label, low, high, valinit=value, valstep=step, color=ACCENT, initcolor="none")
        s.label.set_color(TEXT)
        s.label.set_fontsize(9)
        s.valtext.set_color(TEXT)
        s.valtext.set_fontsize(9)
        return s

    ui["hour_slider"] = slider(0.100, "Hour", 0, 23, sim.hour(), 1)
    ui["fleet_slider"] = slider(0.070, "Taxis", 6, 60, len(sim.taxis), 1)
    ui["speed_slider"] = slider(0.040, "Speed", 0.5, 4, 1, 0.5)

    def button(x, w, label):
        ax_b = fig.add_axes([x, 0.078, w, 0.04])
        b = Button(ax_b, label, color="#1E293B", hovercolor="#334155")
        b.label.set_color(TEXT)
        b.label.set_fontsize(9)
        return b

    ui["btn_pause"] = button(0.47, 0.07, "Pause")
    ui["btn_auto"] = button(0.55, 0.115, "Run the day: OFF")
    ui["btn_reset"] = button(0.675, 0.07, "Reset")
    fig.text(0.47, 0.048, "Keys:  Space = pause    A = run the day    R = reset counters", color=MUTED, fontsize=8)
    return fig, ui


def stage_8():
    save_gif = "--save" in sys.argv
    plt.close("all")
    plt.switch_backend("Agg" if save_gif else INTERACTIVE_BACKEND)
    matplotlib.rcdefaults()
    inputs = sim_load_inputs()
    sim = Simulation(inputs, START_FLEET, START_HOUR)
    fig, ui = sim_build_figure(sim)
    state = {"paused": False, "auto": False, "ignore": False, "frame": 0, "last": time.perf_counter(),
             "fixed_dt": FRAME_INTERVAL_MS / 1000 if save_gif else None, "shown_hour": -1}

    # ----- control callbacks
    def on_hour(value):
        if not state["ignore"]:
            sim.minutes = float(value) * 60

    def set_paused(flag):
        state["paused"] = flag
        ui["btn_pause"].label.set_text("Play" if flag else "Pause")

    def set_auto(flag):
        state["auto"] = flag
        ui["btn_auto"].label.set_text("Run the day: ON" if flag else "Run the day: OFF")

    ui["hour_slider"].on_changed(on_hour)
    ui["fleet_slider"].on_changed(lambda v: sim.set_fleet(int(v)))
    ui["btn_pause"].on_clicked(lambda _e: set_paused(not state["paused"]))
    ui["btn_auto"].on_clicked(lambda _e: set_auto(not state["auto"]))
    ui["btn_reset"].on_clicked(lambda _e: sim.reset_counters())

    def on_key(event):
        if event.key == " ":
            set_paused(not state["paused"])
        elif event.key in ("a", "A"):
            set_auto(not state["auto"])
        elif event.key in ("r", "R"):
            sim.reset_counters()

    fig.canvas.mpl_connect("key_press_event", on_key)

    demand = inputs["demand"]

    def period_of(hour):
        return "Morning" if 5 <= hour <= 11 else "Afternoon" if 12 <= hour <= 16 \
            else "Evening" if 17 <= hour <= 21 else "Night"

    def refresh_charts(hour):
        for i, bar in enumerate(ui["demand_bars"]):
            bar.set_facecolor(ACCENT if i == hour else "#334155")
        peak = max(5.0, float(sim.trips_by_hour.max()) * 1.2)
        ui["ax_trips"].set_ylim(0, peak)
        for i, bar in enumerate(ui["trip_bars"]):
            bar.set_height(sim.trips_by_hour[i])
            bar.set_facecolor(ACCENT if i == hour else "#3B82F6")

    def update(_frame):
        now = time.perf_counter()
        dt = state["fixed_dt"] if state["fixed_dt"] else min(0.08, now - state["last"])
        state["last"] = now
        speed = float(ui["speed_slider"].val)
        if not state["paused"]:
            sim.step(TIME_SCALE * speed * dt)
            if state["auto"]:
                if int(ui["hour_slider"].val) != sim.hour():
                    state["ignore"] = True            # move the slider without resetting the clock
                    ui["hour_slider"].set_val(sim.hour())
                    state["ignore"] = False
            else:                                     # hold the chosen hour: the clock cycles inside it
                sim.minutes = float(ui["hour_slider"].val) * 60 + (sim.minutes % 60)

        # ----- map
        draw_taxis(ui["car_parts"], sim.taxis)
        segments, colours = route_lines(sim.taxis)
        ui["routes"].set_segments(segments)
        ui["routes"].set_color(colours)
        waiting_points = np.array([[p.x, p.y] for p in sim.passengers if not p.boarded]).reshape(-1, 2)
        ui["waiting"].set_offsets(waiting_points)
        ui["glow"].set_offsets(waiting_points)
        ui["glow"].set_sizes([220 + 120 * np.sin(now * 4 + k) for k in range(len(waiting_points))] or [220])
        ui["dest"].set_offsets(np.array([[t.passenger.dx, t.passenger.dy]
                                         for t in sim.taxis if t.state == "drive"]).reshape(-1, 2))

        # ----- "+$" pop-ups for finished trips
        for event in sim.events:
            free = next((p for p in ui["popups"] if not p["text"].get_visible()), None)
            if free is not None:
                free.update(x=event["x"], y=event["y"], age=0)
                free["text"].set_text(esc(f"+${event['fare']:.2f}"))
                free["text"].set_visible(True)
        sim.events.clear()
        for popup in ui["popups"]:
            if popup["text"].get_visible():
                popup["age"] += 1
                popup["text"].set_position((popup["x"], popup["y"] + 0.25 + 0.02 * popup["age"]))
                popup["text"].set_alpha(max(0.0, 1 - popup["age"] / 40))
                if popup["age"] >= 40:
                    popup["text"].set_visible(False)

        # ----- header and cards
        hour = sim.hour()
        minute = int(sim.minutes % 60)
        ui["clock"].set_text(f"{hour:02d}:{minute:02d}")
        level = demand[hour]
        word = "HIGH" if level > 0.66 else "MEDIUM" if level > 0.33 else "LOW"
        ui["period"].set_text(f"{period_of(hour).upper()}   |   DEMAND {word}   |   "
                              f"TRAFFIC {inputs['mph'][hour]:.1f} MPH")
        busy = sum(1 for t in sim.taxis if t.state == "drive")
        pickup = sum(1 for t in sim.taxis if t.state == "pickup")
        idle = len(sim.taxis) - busy - pickup
        trips = sim.trips
        average_fare = sim.revenue / trips if trips else 0.0
        average_wait = sim.wait_sum / sim.wait_count if sim.wait_count else 0.0
        values = [f"{trips:,}", esc(f"${sim.revenue:,.0f}"), esc(f"${average_fare:,.2f}"), f"{len(waiting_points)}",
                  f"{average_wait:.1f} min", f"{busy / len(sim.taxis) * 100:.0f}%"]
        for text, value in zip(ui["kpi"], values):
            text.set_text(value)

        # ----- fleet bar
        fleet_size = len(sim.taxis)
        ui["ax_fleet"].set_xlim(0, fleet_size)
        left = 0
        for rect, count in zip(ui["fleet_rects"], (idle, pickup, busy)):
            rect.set_x(left)
            rect.set_width(count)
            left += count
        ui["fleet_text"].set_text(f"Cruising {idle}   |   Heading to pickup {pickup}   |   Carrying passenger {busy}"
                                  f"   (fleet {fleet_size})")

        # ----- charts (updated a few times per second, not every frame)
        state["frame"] += 1
        if state["frame"] % 5 == 0 or state["shown_hour"] != hour:
            refresh_charts(hour)
            state["shown_hour"] = hour
        return ()

    if save_gif:
        out_file = PROJECT / "outputs" / "taxi_simulation.gif"
        out_file.parent.mkdir(exist_ok=True)
        set_auto(True)
        animation = FuncAnimation(fig, update, frames=300, interval=FRAME_INTERVAL_MS)
        print("Saving", out_file, "(this can take a few minutes) ...")
        animation.save(out_file, writer="pillow", fps=25, dpi=70)
        print("Saved:", out_file)
    else:
        animation = FuncAnimation(fig, update, interval=FRAME_INTERVAL_MS, cache_frame_data=False)
        print("Simulation window opened. Close the window to stop.")
        plt.show()
    return animation

STAGES = {1: stage_1, 2: stage_2, 3: stage_3, 4: stage_4, 5: stage_5, 6: stage_6, 7: stage_7, 8: stage_8}


def main():
    try:
        numbers = [a for a in sys.argv[1:] if not a.startswith("--")]
        wanted = sorted({int(a) for a in numbers}) if numbers else list(STAGES)
    except ValueError:
        print("Use numbers 1-8, for example:  python nyc_taxi_analysis.py 4 5")
        sys.exit(1)
    unknown = [n for n in wanted if n not in STAGES]
    if unknown:
        print("Unknown stage number(s):", unknown, "- choose from 1 to 8.")
        sys.exit(1)

    overall_start = time.time()
    analysis_done = False
    for number in wanted:
        if number == 8 and not analysis_done and len(wanted) > 1:
            analysis_done = True
            took = time.time() - overall_start
            print("\n" + "#" * 70)
            print(f"Analysis stages finished. Wall-clock time: {took / 60:.1f} minutes ({took:.0f} seconds).")
        print("\n" + "#" * 70)
        print(f"#  RUNNING STAGE {number}")
        print("#" * 70)
        STAGES[number]()
    if not analysis_done and wanted != [8]:
        took = time.time() - overall_start
        print("\n" + "#" * 70)
        print(f"All requested stages finished. Total wall-clock time: {took / 60:.1f} minutes ({took:.0f} seconds).")


if __name__ == "__main__":
    main()