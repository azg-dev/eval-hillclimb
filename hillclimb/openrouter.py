"""OpenRouter chat client: request pacing, 429/5xx backoff, request accounting.

Obey rate limits by construction: a minimum interval between requests is
enforced on every call, and 429 responses honour Retry-After before retrying.
"""
import json
import time

import requests


class OpenRouterClient:
    def __init__(self, api_key, model, base_url="https://openrouter.ai/api/v1",
                 min_interval_s=3.0, max_retries=5, timeout=180, mock=False):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self.timeout = timeout
        self.mock = mock
        self.requests_made = 0
        self._last_request_at = 0.0

    def _pace(self):
        wait = self.min_interval_s - (time.time() - self._last_request_at)
        if wait > 0:
            time.sleep(wait)

    def chat(self, messages, max_tokens=1024, temperature=0.0, mock_response=None,
             reasoning_effort="low"):
        """One chat completion; returns the assistant content string.

        Ember 1.1 has mandatory reasoning; without a cap it can spend the whole
        max_tokens budget thinking and return empty content. effort="low" keeps
        room for the actual answer.
        """
        if self.mock:
            self.requests_made += 1
            return mock_response if mock_response is not None else ""

        self._pace()
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if reasoning_effort:
            body["reasoning"] = {"effort": reasoning_effort}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        for attempt in range(self.max_retries):
            self._last_request_at = time.time()
            self.requests_made += 1
            resp = requests.post(f"{self.base_url}/chat/completions",
                                 headers=headers, json=body, timeout=self.timeout)
            if resp.status_code == 429 or resp.status_code >= 500:
                try:
                    retry_after = float(resp.headers.get("Retry-After", ""))
                except ValueError:
                    retry_after = 0.0
                time.sleep(max(retry_after, 2.0 ** attempt, 5.0))
                continue
            resp.raise_for_status()
            data = resp.json()
            msg = data["choices"][0]["message"]
            return msg.get("content") or ""
        raise RuntimeError(
            f"OpenRouter: exhausted {self.max_retries} retries (rate limited or server error)")
