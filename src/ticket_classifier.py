
"""Classify support tickets using weak, zero-shot and few-shot prompts."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import mock_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm_client import call_llm


VALID_LABELS = {
    "billing",
    "signal",
    "plan_change",
    "cancellation"
}


def call_prompt(prompt_value):
    """Convert a LangChain prompt value into messages and call the LLM."""

    messages = []

    for message in prompt_value.to_messages():
        role = {
            "system": "system",
            "human": "user",
            "ai": "assistant"
        }[message.type]

        messages.append({
            "role": role,
            "content": message.content
        })

    return call_llm(messages)


def classify_tickets(system_prompt, tickets):
    """Run a classification prompt on every supplied ticket."""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}")
    ])

    chain = prompt | call_prompt | StrOutputParser()

    results = []

    for ticket in tickets:
        result = chain.invoke({"ticket": ticket})
        results.append(result.strip())

    return results


def build_few_shot_prompt(examples):
    """Build the strong classifier prompt with all 13 examples."""

    system_prompt = """TICKET CLASSIFIER

You are a professional customer support ticket classifier.

Classify each customer support ticket into exactly one of these four labels:
billing
signal
plan_change
cancellation

Respond with only the label.
Do not create new labels or add explanations.

Examples:
"""

    for _, example in examples.iterrows():
        system_prompt += (
            f"\nTicket: {example['text']}"
            f"\nLabel: {example['label']}\n"
        )

    return system_prompt


def main():
    """Run weak, zero-shot and few-shot classification and save results."""

    tickets = pd.read_csv("data/raw/tickets.csv")
    examples = pd.read_csv("data/raw/few_shot_examples.csv")

    readable = tickets[
        ~tickets["text"].astype(str).str.strip().eq("...")
    ].copy()

    weak_prompt = "TICKET CLASSIFIER. Classify the ticket."

    strong_prompt = """TICKET CLASSIFIER

You are a professional customer support ticket classifier.

Classify the ticket into exactly one of these four allowed labels:
billing
signal
plan_change
cancellation

Respond with only the label.
Do not create new labels or use any other labels.
"""

    few_shot_prompt = build_few_shot_prompt(examples)

    runs = {}

    for name, system_prompt in [
        ("weak", weak_prompt),
        ("zero_shot", strong_prompt),
        ("few_shot", few_shot_prompt)
    ]:
        mock_llm.reset()

        predictions = classify_tickets(
            system_prompt,
            readable["text"].tolist()
        )

        valid_count = sum(
            prediction in VALID_LABELS
            for prediction in predictions
        )

        accuracy = sum(
            prediction == actual
            for prediction, actual in zip(
                predictions,
                readable["true_category"]
            )
        ) / len(readable)

        total_calls = mock_llm._state["calls"]
        recovered = total_calls - len(readable)

        runs[name] = predictions

        print(f"\n{name.upper()} RESULTS")
        print("Valid labels:", valid_count, "of", len(readable))
        print(f"Accuracy: {accuracy:.4%}")
        print("Recovered rate limits:", recovered)

    output = readable[["ticket_id", "true_category"]].copy()
    output["zero_shot"] = runs["zero_shot"]
    output["few_shot"] = runs["few_shot"]

    output.to_csv(
        "outputs/ticket_classification.csv",
        index=False
    )

    wrong = output[
        output["few_shot"] != output["true_category"]
    ]

    print("\nFEW-SHOT INCORRECT PREDICTIONS:")
    print(wrong.to_string(index=False))

    print("\nSaved outputs/ticket_classification.csv")


if __name__ == "__main__":
    main()
