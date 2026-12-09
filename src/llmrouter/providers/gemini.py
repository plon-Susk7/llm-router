"""Adapter for the Google Gemini API's native generateContent format.

This is deliberately the native format rather than an OpenAI-compatible shim: it is the second
wire format the canonical message type has to translate to, which is what makes cross-vendor
failover a real test of the design.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any, Optional

import httpx

from ..errors import ErrorKind, ProviderError
from ..types import Completion, Message, StreamEvent, Usage
from .base import Provider, error_from_exception, error_from_response

_FINISH = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
}


def to_gemini_payload(
    messages: list[Message], max_tokens: Optional[int], temperature: Optional[float]
) -> dict[str, Any]:
    system_parts = [{"text": m.content} for m in messages if m.role == "system"]
    contents: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "system":
            continue
        role = "user" if m.role == "user" else "model"
        if contents and contents[-1]["role"] == role:
            # Gemini expects alternating turns, so merge neighbours that share a role.
            contents[-1]["parts"].append({"text": m.content})
        else:
            contents.append({"role": role, "parts": [{"text": m.content}]})
    if contents and contents[0]["role"] == "model":
        contents.insert(0, {"role": "user", "parts": [{"text": "(conversation continues)"}]})
    payload: dict[str, Any] = {"contents": contents}
    if system_parts:
        payload["systemInstruction"] = {"parts": system_parts}
    generation: dict[str, Any] = {}
    if max_tokens is not None:
        generation["maxOutputTokens"] = max_tokens
    if temperature is not None:
        generation["temperature"] = temperature
    if generation:
        payload["generationConfig"] = generation
    return payload


def _text_of(candidate: dict[str, Any]) -> str:
    parts = (candidate.get("content") or {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts if isinstance(p, dict))


def _usage_of(data: dict[str, Any]) -> Optional[Usage]:
    meta = data.get("usageMetadata")
    if not isinstance(meta, dict):
        return None
    return Usage(
        prompt_tokens=int(meta.get("promptTokenCount") or 0),
        completion_tokens=int(meta.get("candidatesTokenCount") or 0),
    )


class GeminiProvider(Provider):
    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self.cfg.headers}
        key = self.cfg.api_key()
        if key:
            headers["x-goog-api-key"] = key
        return headers

    def _url(self, model_name: str, stream: bool) -> str:
        base = f"{self.cfg.base_url}/models/{model_name}"
        return f"{base}:streamGenerateContent?alt=sse" if stream else f"{base}:generateContent"

    async def complete(
        self,
        model_name: str,
        messages: list[Message],
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Completion:
        start = time.perf_counter()
        payload = to_gemini_payload(messages, max_tokens, temperature)
        try:
            resp = await self.client.post(
                self._url(model_name, False),
                json=payload,
                headers=self._headers(),
                timeout=self.cfg.timeout_s,
            )
        except httpx.HTTPError as exc:
            raise error_from_exception(self.name, exc) from exc
        if resp.status_code != 200:
            raise error_from_response(self.name, resp.status_code, resp.text, resp.headers)
        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderError(ErrorKind.SERVER, "response was not JSON", provider=self.name) from exc
        candidates = data.get("candidates") or []
        if candidates:
            text = _text_of(candidates[0])
            finish = _FINISH.get(candidates[0].get("finishReason", "STOP"), "stop")
        elif (data.get("promptFeedback") or {}).get("blockReason"):
            text, finish = "", "content_filter"  # the prompt was blocked: a result, not an outage
        else:
            raise ProviderError(ErrorKind.SERVER, "response had no candidates", provider=self.name)
        elapsed = (time.perf_counter() - start) * 1000
        return Completion(
            text=text,
            model_id=model_name,
            provider=self.name,
            usage=_usage_of(data) or Usage(),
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
        payload = to_gemini_payload(messages, max_tokens, temperature)
        try:
            async with self.client.stream(
                "POST",
                self._url(model_name, True),
                json=payload,
                headers=self._headers(),
                timeout=self.cfg.timeout_s,
            ) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise error_from_response(self.name, resp.status_code, body, resp.headers)
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    try:
                        obj = json.loads(line[5:].strip())
                    except ValueError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    if obj.get("error"):
                        raise ProviderError(
                            ErrorKind.SERVER, f"error in stream: {obj['error']}", provider=self.name
                        )
                    candidates = obj.get("candidates") or []
                    delta, finish = "", None
                    if candidates:
                        delta = _text_of(candidates[0])
                        raw_finish = candidates[0].get("finishReason")
                        finish = _FINISH.get(raw_finish, "stop") if raw_finish else None
                    usage = _usage_of(obj)
                    if delta or finish is not None:
                        yield StreamEvent(delta=delta, finish_reason=finish, usage=usage)
        except httpx.HTTPError as exc:
            raise error_from_exception(self.name, exc) from exc
