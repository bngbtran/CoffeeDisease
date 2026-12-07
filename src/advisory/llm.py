"""Optional LLM backends. ``LLM_PROVIDER=none`` (default) keeps the assistant fully extractive/offline.

Environment:
    LLM_PROVIDER   none | ollama | openai          (openai = any OpenAI-compatible /v1/chat/completions API)
    LLM_MODEL      e.g. qwen2.5:7b-instruct (ollama) or the provider's model id
    LLM_API_KEY    for openai-compatible providers
    LLM_BASE_URL   default http://localhost:11434 (ollama) / https://api.openai.com (openai)
    LLM_TIMEOUT    seconds, default 30
"""

from __future__ import annotations

import os
from typing import Protocol

import httpx


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    name: str

    def generate(self, system: str, prompt: str, max_tokens: int = 600) -> str: ...


class OllamaLLM:
    def __init__(self, model: str, base_url: str = "http://localhost:11434", timeout: float = 30.0) -> None:
        self.name, self.model, self.base_url, self.timeout = (
            f"ollama:{model}",
            model,
            base_url.rstrip("/"),
            timeout,
        )

    def generate(self, system: str, prompt: str, max_tokens: int = 600) -> str:
        try:
            r = httpx.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "stream": False,
                    "options": {"num_predict": max_tokens, "temperature": 0.2},
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                },
                timeout=self.timeout,
            )
            r.raise_for_status()
            return r.json()["message"]["content"]
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise LLMError(str(exc)) from exc


class OpenAICompatLLM:
    def __init__(
        self, model: str, api_key: str, base_url: str = "https://api.openai.com", timeout: float = 30.0
    ) -> None:
        self.name, self.model, self.api_key = f"openai:{model}", model, api_key
        self.base_url, self.timeout = base_url.rstrip("/"), timeout

    def generate(self, system: str, prompt: str, max_tokens: int = 600) -> str:
        try:
            r = httpx.post(
                f"{self.base_url}/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "max_tokens": max_tokens,
                    "temperature": 0.2,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                },
                timeout=self.timeout,
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise LLMError(str(exc)) from exc


def llm_from_env() -> LLM | None:
    provider = os.getenv("LLM_PROVIDER", "none").strip().lower()
    timeout = float(os.getenv("LLM_TIMEOUT", "30"))
    if provider in ("", "none"):
        return None
    if provider == "ollama":
        return OllamaLLM(
            os.getenv("LLM_MODEL", "qwen2.5:7b-instruct"),
            os.getenv("LLM_BASE_URL") or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            timeout,
        )
    if provider == "openai":
        key = os.getenv("LLM_API_KEY", "")
        if not key:
            raise ValueError("LLM_PROVIDER=openai requires LLM_API_KEY")
        return OpenAICompatLLM(
            os.getenv("LLM_MODEL", "gpt-4o-mini"),
            key,
            os.getenv("LLM_BASE_URL", "https://api.openai.com"),
            timeout,
        )
    raise ValueError(f"unknown LLM_PROVIDER: {provider}")
