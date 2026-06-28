"""
===============================================================
  SyntecxHub Internship - Data Science
  Project 3: Data Cleaning Utility
  Repository: Syntecxhub_Project_Name
===============================================================
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os


# ─────────────────────────────────────────────
#  CLEANING LOG
# ─────────────────────────────────────────────
cleaning_log = []

def log(message):
    timestamp = datetime.now().strftime("%H:%M:%S")
    entry = f"[{timestamp}] {message}"
    cleaning_log.append(entry)
    print(entry)


# ─────────────────────────────────────────────
#  STEP 1 – LOAD DATASET
# ─────────────────────────────────────────────
def load_dataset(filepath):
    """Load CSV or Excel file into a DataFrame."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(filepath)
    elif ext in [".xlsx", ".xls"]:
        df = pd.read_excel(filepath)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    log(f"Dataset loaded: '{filepath}' | Shape: {df.shape}")
    return df


# ─────────────────────────────────────────────
#  STEP 2 – MISSING VALUES
# ─────────────────────────────────────────────
def handle_missing_values(df, strategy="auto"):
    """
    Detect and handle missing values.
    strategy:
        'drop'   – drop rows with any NaN
        'fill'   – fill numeric with median, categorical with mode
        'impute' – same as fill (alias)
        'auto'   – drop if missing < 5%, else fill
    """
    missing_before = df.isnull().sum()
    total_missing = missing_before.sum()

    if total_missing == 0:
        log("Missing values: None found. ✔")
        return df

    log(f"Missing values detected:\n{missing_before[missing_before > 0].to_string()}")

    if strategy == "drop":
        df = df.dropna()
        log(f"Dropped rows with missing values. New shape: {df.shape}")

    elif strategy in ["fill", "impute", "auto"]:
        for col in df.columns:
            n_missing = df[col].isnull().sum()
            if n_missing == 0:
                continue

            pct_missing = n_missing / len(df)

            if strategy == "auto" and pct_missing < 0.05:
                df = df.dropna(subset=[col])
                log(f"  '{col}': {n_missing} missing (<5%) → rows dropped.")
            else:
                if pd.api.types.is_numeric_dtype(df[col]):
                    fill_val = df[col].median()
                    df[col] = df[col].fillna(fill_val)
                    log(f"  '{col}': {n_missing} missing → filled with median ({fill_val:.2f})")
                else:
                    fill_val = df[col].mode()[0] if not df[col].mode().empty else "Unknown"
                    df[col] = df[col].fillna(fill_val)
                    log(f"  '{col}': {n_missing} missing → filled with mode ('{fill_val}')")

    return df


# ─────────────────────────────────────────────
#  STEP 3 – FIX INCORRECT DTYPES
# ─────────────────────────────────────────────
def fix_dtypes(df, date_columns=None):
    """
    Fix incorrect data types:
    - Convert numeric-looking strings to numbers
    - Parse date columns
    """
    log("Fixing data types...")

    for col in df.select_dtypes(include=["object", "string"]).columns:
        # Try numeric conversion
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notnull().sum() / max(len(df), 1) > 0.8:
            df[col] = converted
            log(f"  '{col}': converted to numeric.")
            continue

        # Try date conversion
        if date_columns and col in date_columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
            log(f"  '{col}': parsed as datetime.")

    return df


# ─────────────────────────────────────────────
#  STEP 4 – REMOVE DUPLICATES
# ─────────────────────────────────────────────
def remove_duplicates(df):
    """Remove exact duplicate rows."""
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    if removed > 0:
        log(f"Duplicates removed: {removed} rows. New shape: {df.shape}")
    else:
        log("Duplicates: None found. ✔")
    return df


# ─────────────────────────────────────────────
#  STEP 5 – STANDARDIZE COLUMN NAMES
# ─────────────────────────────────────────────
def standardize_columns(df):
    """
    Standardize column names:
    - Lowercase
    - Spaces → underscores
    - Remove special characters
    """
    original = list(df.columns)
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    renamed = {o: n for o, n in zip(original, df.columns) if o != n}
    if renamed:
        log(f"Column names standardized: {renamed}")
    else:
        log("Column names: Already clean. ✔")
    return df


# ─────────────────────────────────────────────
#  STEP 6 – SAVE OUTPUT
# ─────────────────────────────────────────────
def save_output(df, output_path="cleaned_dataset.csv"):
    """Save cleaned DataFrame to CSV."""
    df.to_csv(output_path, index=False)
    log(f"Cleaned dataset saved → '{output_path}'")


def save_log(log_path="cleaning_log.txt"):
    """Save cleaning log to a text file."""
    with open(log_path, "w") as f:
        f.write("=" * 55 + "\n")
        f.write("  DATA CLEANING LOG – SyntecxHub Project 3\n")
        f.write(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 55 + "\n\n")
        for entry in cleaning_log:
            f.write(entry + "\n")
    print(f"\nCleaning log saved → '{log_path}'")


# ─────────────────────────────────────────────
#  MAIN PIPELINE
# ─────────────────────────────────────────────
def clean_dataset(
    filepath,
    output_path="cleaned_dataset.csv",
    log_path="cleaning_log.txt",
    missing_strategy="auto",
    date_columns=None
):
    """
    Full data cleaning pipeline.

    Parameters
    ----------
    filepath        : str  – path to raw CSV/Excel file
    output_path     : str  – where to save cleaned CSV
    log_path        : str  – where to save cleaning log
    missing_strategy: str  – 'auto' | 'drop' | 'fill' | 'impute'
    date_columns    : list – column names to parse as dates
    """
    print("\n" + "=" * 55)
    print("  DATA CLEANING UTILITY – SyntecxHub Project 3")
    print("=" * 55 + "\n")

    df = load_dataset(filepath)

    print(f"\n--- Initial Info ---")
    print(df.dtypes)
    print(f"Shape: {df.shape}\n")

    df = standardize_columns(df)
    df = fix_dtypes(df, date_columns=date_columns)
    df = handle_missing_values(df, strategy=missing_strategy)
    df = remove_duplicates(df)

    print("\n--- Final Info ---")
    print(df.dtypes)
    print(f"Shape: {df.shape}\n")

    save_output(df, output_path)
    save_log(log_path)

    print("\n✅ Data cleaning complete!")
    return df


# ─────────────────────────────────────────────
#  DEMO
# ─────────────────────────────────────────────
def demo():
    """Create a sample dirty dataset and clean it."""
    print("\n[DEMO MODE – using sample dirty dataset]\n")

    data = {
        "Name":       ["Alice", "Bob", None, "Alice", "Charlie", "David"],
        "Age":        [25, None, 30, 25, "abc", 22],
        "  Salary ":  [50000.0, 60000.0, None, 50000.0, 70000.0, None],
        "Join Date":  ["2021-01-10", "2020-05-15", None, "2021-01-10", "bad-date", "2019-03-22"],
        "Department": ["HR", "IT", "HR", "HR", None, "Finance"],
    }

    df = pd.DataFrame(data)

    raw_path = "/tmp/sample_dirty.csv"
    df.to_csv(raw_path, index=False)
    print("Sample dirty dataset:\n", df, "\n")

    clean_dataset(
        filepath=raw_path,
        output_path="/mnt/user-data/outputs/cleaned_dataset.csv",
        log_path="/mnt/user-data/outputs/cleaning_log.txt",
        missing_strategy="auto",
        date_columns=["join_date"]
    )


if __name__ == "__main__":
    # ── APNI FILE KE LIYE YAHAN CHANGE KARO ──────────────
    # clean_dataset(
    #     filepath="your_file.csv",
    #     output_path="cleaned_dataset.csv",
    #     log_path="cleaning_log.txt",
    #     missing_strategy="auto",     # 'auto' | 'drop' | 'fill' | 'impute'
    #     date_columns=["date_col"]    # date columns ki list (optional)
    # )
    # ──────────────────────────────────────────────────────
    demo()
