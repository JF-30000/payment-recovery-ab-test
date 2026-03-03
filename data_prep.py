"""
data_prep.py
------------
Loads and cleans the UCI Default of Credit Card Clients dataset from Kaggle,
then reframes it as a healthcare billing collections population.

Dataset source:
    https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset

Requires:
    kagglehub — pip install kagglehub
    Kaggle API credentials configured (C:\Users\<name>\.kaggle\kaggle.json)
    See: https://www.kaggle.com/docs/api#authentication

"""

import os
import glob
import pandas as pd
import numpy as np
import kagglehub


# 1 - LOAD

def load_raw() -> pd.DataFrame:
    """
    Download the UCI Credit Card Default dataset via the Kaggle API
    and load it into a DataFrame.

    kagglehub caches the download locally, so subsequent runs are instant.
    """
    print("Downloading dataset via Kaggle API (cached after first run)...")
    path = kagglehub.dataset_download("uciml/default-of-credit-card-clients-dataset")
    print(f"Dataset path: {path}")

    # find the CSV in the downloaded directory
    csv_files = glob.glob(os.path.join(path, "*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV found in downloaded dataset at: {path}")

    filepath = csv_files[0]
    print(f"Loading: {filepath}")
    df = pd.read_csv(filepath, index_col=0)
    print(f"Loaded {len(df):,} records with {df.shape[1]} columns.")
    return df


# 2 - RENAME

COLUMN_MAP = {
    "LIMIT_BAL": "credit_limit",
    "SEX": "sex",
    "EDUCATION": "education",
    "MARRIAGE": "marriage",
    "AGE": "age",
    "PAY_0": "pay_status_sep",   # most recent month (september)
    "PAY_2": "pay_status_aug",
    "PAY_3": "pay_status_jul",
    "PAY_4": "pay_status_jun",
    "PAY_5": "pay_status_may",
    "PAY_6": "pay_status_apr",
    "BILL_AMT1": "bill_amt_sep",
    "BILL_AMT2": "bill_amt_aug",
    "BILL_AMT3": "bill_amt_jul",
    "BILL_AMT4": "bill_amt_jun",
    "BILL_AMT5": "bill_amt_may",
    "BILL_AMT6": "bill_amt_apr",
    "PAY_AMT1": "pay_amt_sep",
    "PAY_AMT2": "pay_amt_aug",
    "PAY_AMT3": "pay_amt_jul",
    "PAY_AMT4": "pay_amt_jun",
    "PAY_AMT5": "pay_amt_may",
    "PAY_AMT6": "pay_amt_apr",
    "default.payment.next.month": "defaulted_next_month",
}

def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=COLUMN_MAP)
    print("Columns renamed.")
    return df


# 3 - CLEAN

def clean_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle known data quality issues in the UCI dataset:

    EDUCATION: Values 0, 5, 6 are undocumented. Per UCI discussion forums,
    these are treated as 'Other/Unknown' and mapped to category 4.
        1 = Graduate school
        2 = University
        3 = High school
        4 = Other / Unknown  (consolidates 0, 4, 5, 6)

    MARRIAGE: Value 0 is undocumented. Mapped to category 3 (Other).
        1 = Married
        2 = Single
        3 = Other / Unknown  (consolidates 0, 3)

    PAY_* columns: Values -2 and -1 have separate meaning from 0.
        -2 = No consumption
        -1 = Paid in full
         0 = Revolving credit used (no delay)
         1-9 = Months of payment delay
    We keep these as-is but document them clearly.
    """
    # EDUCATION
    df["education"] = df["education"].replace({0: 4, 5: 4, 6: 4})
    education_labels = {1: "Graduate", 2: "University", 3: "High School", 4: "Other"}
    df["education_label"] = df["education"].map(education_labels)

    # MARRIAGE
    df["marriage"] = df["marriage"].replace({0: 3})
    marriage_labels = {1: "Married", 2: "Single", 3: "Other"}
    df["marriage_label"] = df["marriage"].map(marriage_labels)

    # SEX
    sex_labels = {1: "Male", 2: "Female"}
    df["sex_label"] = df["sex"].map(sex_labels)

    print(f"  EDUCATION value counts after cleaning:\n{df['education'].value_counts().sort_index()}")
    print(f"  MARRIAGE value counts after cleaning:\n{df['marriage'].value_counts().sort_index()}")
    return df


# 4 - FILTER TO COLLECTIONS POPULATION

def filter_to_delinquent_population(df: pd.DataFrame) -> pd.DataFrame:
    """
    Isolate the 'collections population': members who are exactly 1 month
    delinquent on their most recent statement (pay_status_sep == 1).

    Use case: a member has missed one payment cycle and
    the billing team is deciding which outreach message to send.

    Excludes:
    - Clients already 2+ months delinquent (too late for first-touch outreach)
    - Clients with no consumption or paid-in-full status (not relevant)
    """
    n_before = len(df)
    population = df[df["pay_status_sep"] == 1].copy()
    n_after = len(population)
    print(f"\nFiltered to 1-month delinquent population: {n_after:,} of {n_before:,} records ({n_after/n_before:.1%})")
    return population.reset_index(drop=True)


# 5 - DERIVE TARGET VARIABLE

def derive_recovery_outcome(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reframe the UCI default flag as a collections recovery outcome.

    Original: defaulted_next_month (1 = defaulted, 0 = did not default)
    Reframed: recovered (1 = member resolved balance, 0 = continued to default)
    """
    df["recovered"] = (df["defaulted_next_month"] == 0).astype(int)
    recovery_rate = df["recovered"].mean()
    print(f"Baseline recovery rate in population: {recovery_rate:.1%}")
    return df


# 6 - PIPELINE

def run_data_prep(output_path: str = "data/cleaned_population.csv") -> pd.DataFrame:
    print("=" * 60)
    print("DATA PREP: UCI Credit Card > Collections Population")
    print("=" * 60)

    df = load_raw()
    df = rename_columns(df)
    df = clean_categorical(df)
    df = filter_to_delinquent_population(df)
    df = derive_recovery_outcome(df)

    # Final shape check
    print(f"\nFinal dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nNull check:\n{df.isnull().sum()[df.isnull().sum() > 0]}")

    df.to_csv(output_path, index=False)
    print(f"\nSaved to: {output_path}")
    return df


if __name__ == "__main__":
    run_data_prep()