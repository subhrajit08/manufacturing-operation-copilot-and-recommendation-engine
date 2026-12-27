"""Async Google Gemini streaming client using google-genai SDK."""

import asyncio
from collections.abc import AsyncIterator

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from copilot.config import Settings


class GeminiStreamingClient:
    """Wrapper around google.genai.Client for grounded async streaming generation."""

    def __init__(self, settings: Settings) -> None:
        self._client = genai.Client(api_key=settings.gemini_api_key)
        self._model = settings.gemini_model

    async def stream_generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_output_tokens: int = 900,
    ) -> AsyncIterator[str]:
        """Yield text chunks asynchronously from Gemini with pre-token transient retry."""
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            yielded_any = False
            try:
                stream = await self._client.aio.models.generate_content_stream(
                    model=self._model,
                    contents=user_prompt,
                    config=config,
                )
                async for chunk in stream:
                    if chunk.text:
                        yielded_any = True
                        yield chunk.text
                return
            except genai_errors.APIError as exc:
                retryable = exc.code in (429, 500, 502, 503, 504)
                if not retryable or yielded_any or attempt == max_attempts:
                    raise
                await asyncio.sleep(float(attempt))

    async def close(self) -> None:
        """Close underlying async HTTP resources if supported by SDK version."""
        aio_client = getattr(self._client, "aio", None)
        if aio_client is not None and hasattr(aio_client, "aclose"):
            await aio_client.aclose()
