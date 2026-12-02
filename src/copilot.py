"""Part D - Task 5: Subscriber Retention Copilot."""

import sys
from pathlib import Path

# Add project root before importing project modules.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import sqlite3
import json
from typing import Literal

import numpy as np
import pandas as pd
import joblib
import mock_llm

from pydantic import BaseModel

SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from features import (
    build_churn_features,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)

from llm_client import call_llm
import policy_rag


# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

DB_PATH = PROJECT_ROOT / "data" / "tataplay.db"
PRIORITY_PATH = PROJECT_ROOT / "outputs" / "retention_priority.csv"
SEGMENTS_PATH = PROJECT_ROOT / "outputs" / "segments.csv"
MODEL_PATH = PROJECT_ROOT / "outputs" / "churn_model.joblib"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "retention_briefs.jsonl"
POLICY_DIR = PROJECT_ROOT / "data" / "policies"

CUTOFF_DATE = "2026-03-31"
START_DATE = "2025-10-01"


# --------------------------------------------------
# 2. Pydantic output schema
# --------------------------------------------------

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


# --------------------------------------------------
# 3. Load resources once
# --------------------------------------------------

MODEL = None
COLLECTION = None
PRIORITY_DATA = None
SEGMENT_DATA = None
POLICY_FILES = None


def initialize_resources():
    """Load the saved model, subscriber files and RAG collection."""

    global MODEL, COLLECTION
    global PRIORITY_DATA, SEGMENT_DATA, POLICY_FILES

    MODEL = joblib.load(MODEL_PATH)

    PRIORITY_DATA = pd.read_csv(PRIORITY_PATH)
    SEGMENT_DATA = pd.read_csv(SEGMENTS_PATH)

    documents = policy_rag.load_policy_documents()
    _, COLLECTION = policy_rag.build_vector_store(documents)

    POLICY_FILES = {
        path.name for path in POLICY_DIR.glob("*.txt")
    }

    print("Copilot resources loaded successfully.")
    print("Priority subscribers:", len(PRIORITY_DATA))
    print("Policy documents:", len(POLICY_FILES))


# --------------------------------------------------
# 4. Read subscriber data using SQL
# --------------------------------------------------

def get_subscriber_data(subscriber_id):
    """Read subscriber and recharge records from SQLite."""

    connection = sqlite3.connect(DB_PATH)

    try:
        subscriber = pd.read_sql_query(
            """
            SELECT *
            FROM subscribers
            WHERE subscriber_id = ?
            """,
            connection,
            params=(subscriber_id,)
        )

        recharges = pd.read_sql_query(
            """
            SELECT *
            FROM recharges
            WHERE subscriber_id = ?
            """,
            connection,
            params=(subscriber_id,)
        )

        facts = pd.read_sql_query(
            """
            SELECT
                s.tenure_months,

                COALESCE(
                    SUM(
                        CASE
                            WHEN lower(trim(r.status)) = 'failed'
                            THEN 1
                            ELSE 0
                        END
                    ), 0
                ) AS n_failed_6m

            FROM subscribers s

            LEFT JOIN recharges r
                ON s.subscriber_id = r.subscriber_id
                AND date(r.recharge_date)
                    BETWEEN ? AND ?

            WHERE s.subscriber_id = ?

            GROUP BY s.subscriber_id
            """,
            connection,
            params=(
                START_DATE,
                CUTOFF_DATE,
                subscriber_id
            )
        )

    finally:
        connection.close()

    if subscriber.empty or facts.empty:
        raise ValueError(
            f"Subscriber {subscriber_id} was not found in SQLite."
        )

    return subscriber, recharges, facts.iloc[0]


# --------------------------------------------------
# 5. Rebuild and verify churn prediction
# --------------------------------------------------

def verify_churn_probability(subscriber_id, stored_probability):
    """Rebuild Part B features and verify the saved model prediction."""

    subscriber, recharges, facts = get_subscriber_data(
        subscriber_id
    )

    # Use the same shared feature-building function as Part B.
    feature_table = build_churn_features(
        subscriber,
        recharges
    )

    feature_columns = (
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    )

    X = feature_table[feature_columns].copy()

    # Convert SQL/Python None values to NaN.
    X = X.replace({None: np.nan})

    for column in NUMERIC_FEATURES:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    predicted_probability = float(
        MODEL.predict_proba(X)[0, 1]
    )

    # Verify to four decimal places.
    if round(predicted_probability, 4) != round(
        float(stored_probability), 4
    ):
        raise AssertionError(
            f"Probability mismatch for {subscriber_id}: "
            f"model={predicted_probability:.4f}, "
            f"priority file={float(stored_probability):.4f}"
        )

    tenure_months = int(facts["tenure_months"])
    failed_recharges = int(facts["n_failed_6m"])

    return (
        predicted_probability,
        tenure_months,
        failed_recharges
    )


# --------------------------------------------------
# 6. Assign risk band
# --------------------------------------------------

def assign_risk_band(probability):

    if probability >= 0.40:
        return "High"

    if probability >= 0.20:
        return "Medium"

    return "Low"


# --------------------------------------------------
# 7. Retrieve relevant retention policy
# --------------------------------------------------

def retrieve_retention_policy(
    risk_band,
    tenure_months,
    failed_recharges
):
    """Retrieve the top three policy chunks."""

    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure and "
        f"{failed_recharges} failed recharges"
    )

    retrieved = policy_rag.retrieve(
        query,
        COLLECTION,
        k=3
    )

    if not retrieved:
        raise ValueError("No policy chunks were retrieved.")

    policy_context = "\n\n".join(
        f"[{item['source']}]\n{item['chunk']}"
        for item in retrieved
    )

    return policy_context, retrieved


# --------------------------------------------------
# 8. Generate and validate retention brief
# --------------------------------------------------

def generate_validated_brief(
    subscriber_id,
    risk_band,
    tenure_months,
    failed_recharges,
    segment,
    policy_context
):
    """Generate a JSON brief and validate it using Pydantic."""

    system_prompt = """
RETENTION BRIEF

You are a Tata Play subscriber retention assistant.

Return exactly one valid JSON object.
Do not include Markdown or explanations outside the JSON.

Use only the supplied policy context to recommend an action.
Do not invent discounts, extensions, benefits or policy rules.

The JSON must contain these four fields:
- subscriber_id
- risk_band
- recommended_action
- policy_source

The subscriber_id and risk_band must exactly match the facts.
The policy_source must be the filename of a supplied policy document.
"""

    user_prompt = f"""
FACTS:
subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {tenure_months}
failed_recharges_6m: {failed_recharges}
segment: {segment}

POLICY CONTEXT:
{policy_context}
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]

    last_error = None

    # Initial attempt + maximum two correction attempts.
    for attempt in range(3):

        if attempt > 0:
            messages.append({
                "role": "assistant",
                "content": response
            })

            messages.append({
                "role": "user",
                "content": (
                    "VALIDATION ERROR: "
                    f"{last_error}. "
                    "Return one corrected JSON object only."
                )
            })

        response = call_llm(
            messages,
            temperature=0,
            max_tokens=300
        )

        try:
            brief = RetentionBrief.model_validate_json(
                response
            )

            if brief.subscriber_id != str(subscriber_id):
                raise ValueError(
                    "Returned subscriber_id does not match input."
                )

            if brief.risk_band != risk_band:
                raise ValueError(
                    "Returned risk_band does not match input."
                )

            if brief.policy_source not in POLICY_FILES:
                raise ValueError(
                    "Returned policy_source is not a real policy file."
                )

            return brief

        except Exception as error:
            last_error = str(error)

    raise ValueError(
        f"Could not generate a valid brief for {subscriber_id}: "
        f"{last_error}"
    )


# --------------------------------------------------
# 9. Build one subscriber's retention brief
# --------------------------------------------------

def build_brief(subscriber_id):
    """Build a complete validated retention brief."""

    if MODEL is None or COLLECTION is None:
        initialize_resources()

    subscriber_id = str(subscriber_id)

    priority_match = PRIORITY_DATA[
        PRIORITY_DATA["subscriber_id"].astype(str)
        == subscriber_id
    ]

    if priority_match.empty:
        raise ValueError(
            f"{subscriber_id} is not in retention_priority.csv."
        )

    stored_probability = float(
        priority_match.iloc[0]["churn_probability"]
    )

    (
        probability,
        tenure_months,
        failed_recharges
    ) = verify_churn_probability(
        subscriber_id,
        stored_probability
    )

    risk_band = assign_risk_band(probability)

    segment_match = SEGMENT_DATA[
        SEGMENT_DATA["subscriber_id"].astype(str)
        == subscriber_id
    ]

    if segment_match.empty:
        raise ValueError(
            f"Segment not found for {subscriber_id}."
        )

    segment = str(
        segment_match.iloc[0]["segment_name"]
    )

    policy_context, retrieved = retrieve_retention_policy(
        risk_band,
        tenure_months,
        failed_recharges
    )

    brief = generate_validated_brief(
        subscriber_id,
        risk_band,
        tenure_months,
        failed_recharges,
        segment,
        policy_context
    )

    facts = {
        "subscriber_id": subscriber_id,
        "churn_probability": round(probability, 4),
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": failed_recharges,
        "segment": segment,
        "retrieved_policy_sources": [
            item["source"] for item in retrieved
        ]
    }

    return {
        "facts": facts,
        "brief": brief.model_dump()
    }


# --------------------------------------------------
# 10. Run Copilot for the top 15 subscribers
# --------------------------------------------------

def main():

    initialize_resources()

    mock_llm.reset()

    top_subscribers = PRIORITY_DATA.head(15)

    results = []
    failures = []

    for _, row in top_subscribers.iterrows():

        subscriber_id = str(row["subscriber_id"])

        print(f"\nProcessing {subscriber_id}...")

        try:
            result = build_brief(subscriber_id)
            results.append(result)

            print(
                "Risk:",
                result["brief"]["risk_band"]
            )

            print(
                "Action:",
                result["brief"]["recommended_action"]
            )

        except Exception as error:
            failures.append({
                "subscriber_id": subscriber_id,
                "error": str(error)
            })

            print("ERROR:", error)

    # Save successful validated results.
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        for result in results:
            file.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                ) + "\n"
            )

    print("\n" + "=" * 55)
    print("RETENTION COPILOT SUMMARY")
    print("=" * 55)

    print("Subscribers requested:", len(top_subscribers))
    print("Valid briefs:", len(results))
    print("Failed briefs:", len(failures))

    if results:

        output_df = pd.DataFrame([
            result["brief"] for result in results
        ])

        print("\nRisk band distribution:")
        print(
            output_df["risk_band"].value_counts()
        )

        print("\nRecommended action distribution:")
        print(
            output_df["recommended_action"].value_counts()
        )

        print("\nPolicy source distribution:")
        print(
            output_df["policy_source"].value_counts()
        )

    if failures:
        print("\nFailures:")
        for failure in failures:
            print(failure)

    print("\nRetention briefs generated successfully.")
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
