"""Adapter for any API that speaks the OpenAI chat-completions format (Groq, OpenRouter, ...)."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any, Optional

import httpx

from ..errors import ErrorKind, ProviderError
from ..types import Completion, Message, StreamEvent, Usage
from .base import Provider, error_from_exception, error_from_response


def to_openai_messages(messages: list[Message]) -> list[dict[str, str]]:
    return [{"role": m.role, "content": m.content} for m in messages]


class OpenAICompatProvider(Provider):
    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self.cfg.headers}
        key = self.cfg.api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _payload(
        self,
        model_name: str,
        messages: list[Message],
        max_tokens: Optional[int],
        temperature: Optional[float],
        stream: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": to_openai_messages(messages),
            "stream": stream,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature
        if stream and self.cfg.options.get("stream_usage", False):
            payload["stream_options"] = {"include_usage": True}
        return payload

    @property
    def _url(self) -> str:
        return f"{self.cfg.base_url}/chat/completions"

    async def complete(
        self,
        model_name: str,
        messages: list[Message],
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Completion:
        start = time.perf_counter()
        payload = self._payload(model_name, messages, max_tokens, temperature, stream=False)
        try:
            resp = await self.client.post(
                self._url, json=payload, headers=self._headers(), timeout=self.cfg.timeout_s
            )
        except httpx.HTTPError as exc:
            raise error_from_exception(self.name, exc) from exc
        if resp.status_code != 200:
            raise error_from_response(self.name, resp.status_code, resp.text, resp.headers)
        try:
            data = resp.json()
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
            finish = choice.get("finish_reason") or "stop"
            usage_raw = data.get("usage") or {}
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ProviderError(
                ErrorKind.SERVER, "unexpected response shape", provider=self.name, status=resp.status_code
            ) from exc
        elapsed = (time.perf_counter() - start) * 1000
        return Completion(
            text=text,
            model_id=model_name,
            provider=self.name,
            usage=Usage(
                prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
                completion_tokens=int(usage_raw.get("completion_tokens") or 0),
            ),
            finish_reason=finish,
            latency_ms=elapsed,
            ttft_ms=elapsed,
        )

    async def stream(
        self,
        model_name: str,
        messages: list[Message],
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> AsyncIterator[StreamEvent]:
        payload = self._payload(model_name, messages, max_tokens, temperature, stream=True)
        try:
            async with self.client.stream(
                "POST", self._url, json=payload, headers=self._headers(), timeout=self.cfg.timeout_s
            ) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise error_from_response(self.name, resp.status_code, body, resp.headers)
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except ValueError:
                        continue
                    if isinstance(obj, dict) and obj.get("error"):
                        err = obj["error"]
                        message = err.get("message") if isinstance(err, dict) else str(err)
                        raise ProviderError(ErrorKind.SERVER, f"error in stream: {message}", provider=self.name)
                    event = _event_from_chunk(obj)
                    if event is not None:
                        yield event
        except httpx.HTTPError as exc:
            raise error_from_exception(self.name, exc) from exc


def _event_from_chunk(obj: Any) -> Optional[StreamEvent]:
    if not isinstance(obj, dict):
        return None
    choices = obj.get("choices") or []
    usage_raw = obj.get("usage")
    usage = None
    if isinstance(usage_raw, dict):
        usage = Usage(
            prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
            completion_tokens=int(usage_raw.get("completion_tokens") or 0),
        )
    delta = ""
    finish = None
    if choices:
        first = choices[0] or {}
        delta = (first.get("delta") or {}).get("content") or ""
        finish = first.get("finish_reason")
    if not delta and finish is None and usage is None:
        return None
    return StreamEvent(delta=delta, finish_reason=finish, usage=usage)
