"""Extract and validate structured information from support tickets."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import mock_llm
from llm_client import call_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from langchain_core.output_parsers import PydanticOutputParser

class TicketRecord(BaseModel):
    """Validated structured information extracted from a support ticket."""

    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool

parser = PydanticOutputParser(pydantic_object=TicketRecord)

def call_prompt(prompt_value):
    """Convert LangChain messages into the format expected by call_llm."""

    messages = []

    for message in prompt_value.to_messages():
        if message.type == "system":
            role = "system"
        elif message.type == "human":
            role = "user"
        elif message.type == "ai":
            role = "assistant"
        else:
            continue

        messages.append({
            "role": role,
            "content": message.content
        })

    return call_llm(messages)

extraction_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "TICKET EXTRACTOR\n"
        "Extract the subscriber details and issue information from the ticket. "
        "Use only the permitted category values. "
        "If the subscriber ID is not available, use null. "
        "Return only valid JSON matching the required schema.\n"
        "{format_instructions}"
    ),
    ("human", "{ticket}")
]).partial(
    format_instructions=parser.get_format_instructions()
)

def extract_ticket(ticket_text):
    """Extract one ticket, retrying up to two times after validation failures."""

    prompt_value = extraction_prompt.invoke({"ticket": ticket_text})
    messages = prompt_value.to_messages()

    for attempt in range(1, 4):
        # Convert the current conversation into a LangChain prompt value.
        from langchain_core.prompt_values import ChatPromptValue

        current_prompt = ChatPromptValue(messages=messages)
        reply = call_prompt(current_prompt)

        try:
            record = parser.parse(reply)
            return {
                "status": "success",
                "attempts": attempt,
                "record": record
            }

        except Exception as error:
            if attempt == 3:
                return {
                    "status": "manual_review",
                    "attempts": attempt,
                    "record": None
                }

            # Keep the invalid response and provide its validation error.
            messages.append(AIMessage(content=reply))
            messages.append(
                HumanMessage(content=f"VALIDATION ERROR: {error}")
            )

    return {
        "status": "manual_review",
        "attempts": 3,
        "record": None
    }

if __name__ == "__main__":
    print("TEST 1: Urgency string conversion")

    record = TicketRecord(
        subscriber_id="TP00123",
        category="billing",
        urgency="3",
        wants_refund=True
    )

    print(record)
    print("Urgency type:", type(record.urgency).__name__)

    print("\nTEST 2: Invalid urgency")

    try:
        TicketRecord(
            category="billing",
            urgency=9,
            wants_refund=False
        )
    except ValidationError as error:
        print("Field:", error.errors()[0]["loc"][0])
        print("Error type:", error.errors()[0]["type"])

    print("\nTEST 3: Invalid category")

    try:
        TicketRecord(
            category="refund",
            urgency=3,
            wants_refund=True
        )
    except ValidationError as error:
        print("Field:", error.errors()[0]["loc"][0])
        print("Error type:", error.errors()[0]["type"])
    print("\nPydantic Output Format Instructions:")
    print(parser.get_format_instructions())

    print("\nPROCESSING ALL TICKETS")

    import json
    import pandas as pd

    input_path = PROJECT_ROOT / "data" / "raw" / "tickets.csv"
    output_path = PROJECT_ROOT / "outputs" / "ticket_extractions.jsonl"

    df = pd.read_csv(input_path)

    mock_llm.reset()

    successful = 0
    manual_review = 0
    first_attempt_success = 0
    retry_success = 0
    total_attempts = 0
    refund_count = 0
    missing_subscriber_ids = 0

    with open(output_path, "w", encoding="utf-8") as output_file:

        for _, row in df.iterrows():

            result = extract_ticket(row["text"])
            total_attempts += result["attempts"]

            if result["status"] == "success":
                successful += 1

                if result["attempts"] == 1:
                    first_attempt_success += 1
                else:
                    retry_success += 1

                record = result["record"]

                if record.wants_refund:
                    refund_count += 1

                if record.subscriber_id is None:
                    missing_subscriber_ids += 1

                record_json = json.loads(record.model_dump_json())

            else:
                manual_review += 1
                record_json = None

            output_record = {
                "ticket_id": row["ticket_id"],
                "status": result["status"],
                "attempts": result["attempts"],
                "record": record_json
            }

            output_file.write(
                json.dumps(output_record) + "\n"
            )

    print("\nEXTRACTION RESULTS")
    print("Total tickets:", len(df))
    print("Successful:", successful)
    print("First-attempt successes:", first_attempt_success)
    print("Retry successes:", retry_success)
    print("Manual review:", manual_review)
    print("Total extraction attempts:", total_attempts)
    print("Wants refund:", refund_count)
    print("Missing subscriber IDs:", missing_subscriber_ids)
    print("Mock API calls:", mock_llm._state["calls"])
    print("Saved:", output_path)