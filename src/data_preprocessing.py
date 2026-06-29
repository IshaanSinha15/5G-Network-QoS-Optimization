"""
======================================================================
Project : AI-Powered 5G Network Resource Slicing & QoS Optimization
Phase   : 1 - Data Cleaning, Validation & Preprocessing
Author  : Ishaan Sinha
======================================================================

Description:
------------
This script performs the first phase of the project by:

1. Loading the training and testing datasets.
2. Inspecting dataset structure.
3. Performing data quality checks.
4. Standardizing column names.
5. Validating numeric and binary features.
6. Generating a Data Quality Report.
7. Saving cleaned datasets.

NOTE:
Duplicate rows are intentionally NOT removed because repeated
network conditions can represent legitimate observations.
"""

import pandas as pd

# ==============================================================
# File Paths
# ==============================================================

TRAIN_PATH = "data/raw/train_dataset.csv"
TEST_PATH = "data/raw/test_dataset.csv"

OUTPUT_TRAIN = "data/processed/train_dataset_cleaned.csv"
OUTPUT_TEST = "data/processed/test_dataset_cleaned.csv"

# ==============================================================
# Load Dataset
# ==============================================================

print("=" * 70)
print("LOADING DATASETS")
print("=" * 70)

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

print("Datasets loaded successfully.\n")

# ==============================================================
# Dataset Overview
# ==============================================================

print("=" * 70)
print("DATASET SUMMARY")
print("=" * 70)

print(f"Training Dataset Shape : {train_df.shape}")
print(f"Testing Dataset Shape  : {test_df.shape}")

print("\nTraining Dataset Preview")
print("-" * 70)
print(train_df.head())

print("\nTraining Dataset Information")
print("-" * 70)
train_df.info()

print("\nSummary Statistics")
print("-" * 70)
print(train_df.describe())

# ==============================================================
# Missing Value Analysis
# ==============================================================

print("\n" + "=" * 70)
print("MISSING VALUE ANALYSIS")
print("=" * 70)

missing_values = train_df.isnull().sum()

print(missing_values)

if missing_values.sum() == 0:
    print("\nNo missing values found.")
else:
    print("\nMissing values detected!")

# ==============================================================
# Duplicate Analysis
# ==============================================================

print("\n" + "=" * 70)
print("DUPLICATE RECORD ANALYSIS")
print("=" * 70)

duplicate_count = train_df.duplicated().sum()

print(f"Duplicate Rows Found : {duplicate_count}")

print(
    "\nAction Taken : No rows removed.\n"
    "Reason       : Duplicate network observations may represent\n"
    "               valid repeated traffic conditions."
)

# ==============================================================
# Standardize Column Names
# ==============================================================

print("\n" + "=" * 70)
print("STANDARDIZING COLUMN NAMES")
print("=" * 70)


def clean_column(column):
    column = column.lower()
    column = column.replace(" ", "_")
    column = column.replace("/", "_")
    column = column.replace("-", "_")
    column = column.replace(".", "_")
    column = column.replace("&", "")
    column = column.replace("__", "_")

    return column


train_df.columns = [clean_column(col) for col in train_df.columns]
test_df.columns = [clean_column(col) for col in test_df.columns]

print("Updated Columns:\n")

for column in train_df.columns:
    print(column)

# ==============================================================
# Numeric Column Validation
# ==============================================================

print("\n" + "=" * 70)
print("NUMERIC COLUMN VALIDATION")
print("=" * 70)

numeric_columns = [
    "packet_loss_rate",
    "packet_delay",
    "time",
]

for column in numeric_columns:

    if column in train_df.columns:

        print(f"\n{column}")

        print(f"Minimum Value : {train_df[column].min()}")

        print(f"Maximum Value : {train_df[column].max()}")

# ==============================================================
# Binary Column Validation
# ==============================================================

print("\n" + "=" * 70)
print("BINARY COLUMN VALIDATION")
print("=" * 70)

binary_columns = [
    "iot",
    "lte_5g",
    "gbr",
    "non_gbr",
    "ar_vr_gaming",
    "healthcare",
    "industry_4_0",
    "iot_devices",
    "public_safety",
    "smart_city_home",
    "smart_transportation",
    "smartphone",
]

for column in binary_columns:

    if column in train_df.columns:

        unique_values = sorted(train_df[column].unique().tolist())

        print(f"{column:<30} {unique_values}")

# ==============================================================
# Target Distribution
# ==============================================================

print("\n" + "=" * 70)
print("TARGET CLASS DISTRIBUTION")
print("=" * 70)

print(train_df["slice_type"].value_counts().sort_index())

# ==============================================================
# Data Types
# ==============================================================

print("\n" + "=" * 70)
print("DATA TYPES")
print("=" * 70)

print(train_df.dtypes)

# ==============================================================
# Memory Usage
# ==============================================================

memory = train_df.memory_usage(deep=True).sum() / (1024 * 1024)

print("\n" + "=" * 70)
print("MEMORY USAGE")
print("=" * 70)

print(f"Training Dataset Memory : {memory:.2f} MB")

# ==============================================================
# Data Quality Report
# ==============================================================

print("\n" + "=" * 70)
print("DATA QUALITY REPORT")
print("=" * 70)

print(f"Training Records        : {len(train_df):,}")
print(f"Testing Records         : {len(test_df):,}")

print(f"\nMissing Values          : {missing_values.sum()}")

print(f"Duplicate Rows          : {duplicate_count}")
print("Action Taken            : Retained")

print(f"\nNumeric Features        : {train_df.select_dtypes(include=['int64','float64']).shape[1]}")
print(f"Categorical Features    : {train_df.select_dtypes(include=['object']).shape[1]}")

print(f"\nTarget Classes          : {train_df['slice_type'].nunique()}")

print("\nOverall Dataset Status  : READY FOR ANALYSIS")

# ==============================================================
# Save Processed Dataset
# ==============================================================

train_df.to_csv(
    OUTPUT_TRAIN,
    index=False
)

test_df.to_csv(
    OUTPUT_TEST,
    index=False
)

print("\n" + "=" * 70)
print("DATASETS SAVED")
print("=" * 70)

print(f"Training Dataset Saved : {OUTPUT_TRAIN}")
print(f"Testing Dataset Saved  : {OUTPUT_TEST}")
