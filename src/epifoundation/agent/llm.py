"""Optional OpenAI-compatible LLM adapter.

The LLM is deliberately limited to classification and narration.  Tool
arguments, numerical results, approvals, and safety decisions remain
deterministic.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import requests


@dataclass
class LLMConfig:
    enabled: bool = False
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "qwen2.5:7b-instruct"
    api_key_env: str | None = None
    timeout_seconds: float = 30.0
    temperature: float = 0.2


class LLMAdapter:
    def __init__(self, config: LLMConfig):
        self.config = config

    @property
    def available(self) -> bool:
        return self.config.enabled

    def complete(self, system_prompt: str, user_prompt: str) -> str | None:
        if not self.config.enabled:
            return None
        headers = {"Content-Type": "application/json"}
        api_key = os.getenv(self.config.api_key_env) if self.config.api_key_env else None
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.config.temperature,
        }
        response = requests.post(
            f"{self.config.base_url.rstrip('/')}/chat/completions",
            headers=headers,
            json=payload,
            timeout=self.config.timeout_seconds,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    def narrate(self, report: dict) -> str | None:
        return self.complete(
            "You summarize public-health decision support. Preserve uncertainty, evidence limits, and approval requirements. "
            "Do not add pathogen engineering, dosing, culturing, transmission optimization, or operational diffusion details.",
            f"Summarize this structured report in concise Chinese:\n{report}",
        )
