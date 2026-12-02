
"""Reliable chat-completion client for the offline mock and optional live API."""

import os
import time
import warnings

import requests
import mock_llm


BASE_DELAY = 0.05

MOCK_URL = mock_llm.URL
LIVE_URL = os.getenv(
    "LLM_URL",
    "https://openrouter.ai/api/v1/chat/completions"
)


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send chat messages to the configured LLM and retry rate-limited requests."""

    mode = os.getenv("LLM_MODE", "mock").lower()

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    if mode == "live":
        url = LIVE_URL
        api_key = os.getenv("LLM_API_KEY")

        if not api_key:
            raise RuntimeError(
                "LLM_API_KEY is required when LLM_MODE=live."
            )

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        post_request = requests.post

    else:
        url = MOCK_URL

        headers = {
            "Authorization": "Bearer offline-mock-token",
            "Content-Type": "application/json"
        }

        post_request = mock_llm.post

    for retry_number in range(4):
        response = post_request(
            url,
            headers=headers,
            json=payload
        )

        if response.status_code == 200:
            result = response.json()
            choice = result["choices"][0]

            if choice.get("finish_reason") == "length":
                warnings.warn(
                    "The model response was truncated because of max_tokens.",
                    RuntimeWarning
                )

            return choice["message"]["content"]

        if response.status_code == 429:
            if retry_number < 3:
                time.sleep(BASE_DELAY * (2 ** retry_number))
                continue

            raise RuntimeError(
                "LLM request failed: rate limit persisted after 3 retries."
            )

        raise RuntimeError(
            f"LLM request failed with HTTP {response.status_code}: "
            f"{response.text}"
        )

    raise RuntimeError("LLM request failed unexpectedly.")
