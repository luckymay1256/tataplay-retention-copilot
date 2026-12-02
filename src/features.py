
"""Shared feature engineering for Part B and the Retention Copilot."""

from pathlib import Path
import pandas as pd

CUTOFF_DATE = pd.Timestamp("2026-03-31")
START_DATE = pd.Timestamp("2025-10-01")

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]


def build_churn_features(subscribers, recharges):
    """Build the same subscriber-level features used in Part B."""

    subscribers = subscribers.copy()
    recharges = recharges.copy()

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="coerce"
    )

    recharges["status"] = (
        recharges["status"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    recharges_6m = recharges[
        (recharges["recharge_date"] >= START_DATE)
        & (recharges["recharge_date"] <= CUTOFF_DATE)
    ].copy()

    recharges_6m["is_success"] = (
        recharges_6m["status"] == "success"
    ).astype(int)

    recharges_6m["is_failed"] = (
        recharges_6m["status"] == "failed"
    ).astype(int)

    recharge_features = (
        recharges_6m
        .groupby("subscriber_id")
        .agg(
            n_success_6m=("is_success", "sum"),
            n_failed_6m=("is_failed", "sum"),
            last_success_date=(
                "recharge_date",
                lambda dates: dates[
                    recharges_6m.loc[
                        dates.index, "is_success"
                    ] == 1
                ].max()
            ),
        )
        .reset_index()
    )

    recharge_features["recency_days"] = (
        CUTOFF_DATE - recharge_features["last_success_date"]
    ).dt.days

    recharge_features = recharge_features.drop(
        columns=["last_success_date"]
    )

    modeling_table = subscribers.merge(
        recharge_features,
        on="subscriber_id",
        how="left"
    )

    modeling_table["n_success_6m"] = (
        modeling_table["n_success_6m"]
        .fillna(0)
        .astype(int)
    )

    modeling_table["n_failed_6m"] = (
        modeling_table["n_failed_6m"]
        .fillna(0)
        .astype(int)
    )

    modeling_table["recency_days"] = pd.to_numeric(
        modeling_table["recency_days"],
        errors="coerce"
    )

    return modeling_table


def load_and_build_churn_features(data_dir):
    """Load cleaned CSV files and return the Part B modelling table."""

    data_dir = Path(data_dir)

    subscribers = pd.read_csv(data_dir / "subscribers.csv")
    recharges = pd.read_csv(data_dir / "recharges.csv")

    return build_churn_features(subscribers, recharges)
