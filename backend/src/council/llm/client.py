import os
import time

import openai
from openai import AsyncOpenAI
from pydantic import BaseModel

from council.config import ProviderConfig


class LLMResponse(BaseModel):
    text: str
    provider: str
    model: str
    tokens_in: int
    tokens_out: int
    latency_ms: int


class LLMError(Exception):
    """The only error the rest of the app sees from an LLM call, whatever the provider."""


class LLMClient:
    def __init__(self, provider_name: str, provider: ProviderConfig):
        api_key = os.environ.get(provider.api_key_env)
        if not api_key:
            raise LLMError(f"{provider_name}: missing env var {provider.api_key_env} (check .env)")
        self.provider_name = provider_name
        # The SDK already retries 429/5xx/connection errors with exponential backoff.
        self._client = AsyncOpenAI(
            base_url=provider.base_url, api_key=api_key, max_retries=5, timeout=60
        )

    async def chat(
        self, model: str, messages: list[dict], temperature: float = 0.3
    ) -> LLMResponse:
        start = time.perf_counter()
        try:
            resp = await self._client.chat.completions.create(
                model=model, messages=messages, temperature=temperature
            )
        except openai.APIError as e:
            raise LLMError(f"{self.provider_name}/{model}: {e}") from e
        latency_ms = int((time.perf_counter() - start) * 1000)

        usage = resp.usage
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            provider=self.provider_name,
            model=model,
            tokens_in=usage.prompt_tokens if usage else 0,
            tokens_out=usage.completion_tokens if usage else 0,
            latency_ms=latency_ms,
        )
