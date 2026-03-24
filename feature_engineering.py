"""
feature_engineering.py
-----------------------
Builds segmentation and analytical features on top of the cleaned collections
population. These features are used in:
    - 01_eda.ipynb
    - 02_experiment_design.ipynb
    - 04_business_impact.ipynb

Features created:
    - balance_tier: Low / Mid / High based on most recent bill amount
    - prior_delinquency_count: number of months delinquent in prior 5 months
    - tenure_proxy: months with any bill activity (proxy for member tenure)
    - high_risk_flag: composite flag combining balance tier + prior delinquency
    - age_band: bucketed age groups

Usage:
    from feature_engineering import build_features
    df = build_features(df)
"""

import pandas as pd
import numpy as np


# 1 - BALANCE TIER

def add_balance_tier(df: pd.DataFrame) -> pd.DataFrame:
    """
    Segment members by most recent outstanding balance (bill_amt_sep).

    Tiers are based on approximate tertiles of the filtered population,
    representing meaningfully different collection contexts:
        Low:  < $30,000 NT (~$900 USD) — small balances, likely one-time miss
        Mid:  $30,000–$100,000 NT (~$900–$3,100 USD) — moderate risk
        High: > $100,000 NT (>$3,100 USD) — highest recovery impact per member

    Note: Original data is in New Taiwan Dollars (NT).
    For portfolio narrative purposes, we reference USD equivalents (~0.031 rate).
    """
    conditions = [
        df["bill_amt_sep"] < 30_000,
        (df["bill_amt_sep"] >= 30_000) & (df["bill_amt_sep"] < 100_000),
        df["bill_amt_sep"] >= 100_000,
    ]
    choices = ["Low", "Mid", "High"]
    df["balance_tier"] = np.select(conditions, choices, default="Low")

    tier_counts = df["balance_tier"].value_counts()
    print(f"Balance tier distribution:\n{tier_counts}\n")
    return df


# 2 - PRIOR DELINQUENCY COUNT

def add_prior_delinquency_count(df: pd.DataFrame) -> pd.DataFrame:
    """
    Count the number of months in the prior 5 months where the member had
    a positive pay_status (i.e., was behind on payments).

    pay_status values > 0 indicate months of delay.
    Values <= 0 mean paid in full, revolving, or no consumption.

    This is a strong behavioral signal: a first-time miss is very different
    from a chronic delinquent. The experiment hypothesis is that empathetic
    messaging is especially effective for first-time missers.
    """
    prior_cols = [
        "pay_status_aug",
        "pay_status_jul",
        "pay_status_jun",
        "pay_status_may",
        "pay_status_apr",
    ]
    df["prior_delinquency_count"] = (df[prior_cols] > 0).sum(axis=1)

    print(f"Prior delinquency count distribution:\n{df['prior_delinquency_count'].value_counts().sort_index()}\n")
    return df


# 3 - FIRST-TIME MISS FLAG

def add_first_time_miss_flag(df: pd.DataFrame) -> pd.DataFrame:
    """
    Binary flag: 1 if this is the member's first missed payment (no prior
    delinquency in previous 5 months), 0 otherwise.

    Hypothesis: Empathetic messaging is most effective for first-time missers
    who may have experienced a one-off financial disruption, vs. chronic
    delinquents whose behavior may require a different intervention entirely.
    """
    df["first_time_miss"] = (df["prior_delinquency_count"] == 0).astype(int)
    pct = df["first_time_miss"].mean()
    print(f"First-time miss: {pct:.1%} of delinquent population")
    return df


# 4 - TENURE PROXY

def add_tenure_proxy(df: pd.DataFrame) -> pd.DataFrame:
    """
    Proxy for member tenure: count of months (out of 6) where the member
    had a non-zero bill amount. A member with 6 months of activity is
    likely more established than one with 1-2 months.

    This is a proxy because the UCI dataset does not include account open date.
    We document this limitation explicitly in the notebook.
    """
    bill_cols = [
        "bill_amt_sep", "bill_amt_aug", "bill_amt_jul",
        "bill_amt_jun", "bill_amt_may", "bill_amt_apr"
    ]
    df["tenure_proxy_months"] = (df[bill_cols] > 0).sum(axis=1)
    return df


# 5 - AGE BAND

def add_age_band(df: pd.DataFrame) -> pd.DataFrame:
    bins = [0, 29, 39, 49, 100]
    labels = ["18-29", "30-39", "40-49", "50+"]
    df["age_band"] = pd.cut(df["age"], bins=bins, labels=labels, right=True)
    return df


# 6 - HIGH RISK FLAG

def add_high_risk_flag(df: pd.DataFrame) -> pd.DataFrame:
    """
    Composite risk flag combining balance tier and prior delinquency.
    High risk = High balance tier OR 2+ prior delinquent months.

    Used as a guardrail in experiment design: we ensure high-risk members
    are evenly distributed across control and treatment groups via stratification.
    """
    df["high_risk"] = (
        (df["balance_tier"] == "High") |
        (df["prior_delinquency_count"] >= 2)
    ).astype(int)

    pct = df["high_risk"].mean()
    print(f"High-risk members: {pct:.1%} of delinquent population")
    return df


# 7 - DELINQUENCY MONTH FLAG

def add_delinquency_month(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flag whether the member is 1 or 2 months delinquent.
    Used as a stratification variable in experiment design and a covariate
    in the Bayesian analysis to account for the population expansion.

        1 = 1-month delinquent (original population)
        2 = 2-month delinquent (added for sample size)
    """
    df["delinquency_month"] = df["pay_status_sep"].astype(int)
    counts = df["delinquency_month"].value_counts().sort_index()
    print(f"Delinquency month distribution:\n{counts}\n")
    return df


# 8 - USD BALANCE

def add_usd_balance(df: pd.DataFrame, nt_to_usd: float = 0.031) -> pd.DataFrame:
    """
    Convert NT dollar balances to approximate USD for portfolio narrative.
    Rate: 1 NT = ~$0.031 USD (approximate 2005 rate, consistent with dataset era).
    """
    df["bill_amt_sep_usd"] = (df["bill_amt_sep"] * nt_to_usd).round(2)
    return df


# 8 - PIPELINE

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    print("=" * 60)
    print("FEATURE ENGINEERING")
    print("=" * 60)

    df = add_balance_tier(df)
    df = add_prior_delinquency_count(df)
    df = add_first_time_miss_flag(df)
    df = add_tenure_proxy(df)
    df = add_age_band(df)
    df = add_high_risk_flag(df)
    df = add_delinquency_month(df)
    df = add_usd_balance(df)

    print(f"\nFinal feature set: {list(df.columns)}")
    print(f"Shape: {df.shape}")
    return df


if __name__ == "__main__":
    input_path = "data/cleaned_population.csv"
    output_path = "data/featured_population.csv"

    df = pd.read_csv(input_path)
    df = build_features(df)
    df.to_csv(output_path, index=False)
    print(f"\nSaved to: {output_path}")
