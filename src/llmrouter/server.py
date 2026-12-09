"""OpenAI-compatible HTTP server.

Point any OpenAI client at http://127.0.0.1:8000/v1 and set model="auto" to let the router choose.
Optional request extras:
  X-Session-Id header (or body "session_id" / "user"): enables portable memory for that session.
  X-Memory-Mode: append   the proxy owns the history and the client sends only new messages.
Responses carry X-Router-* headers saying which model answered and what the request cost at list price.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict

from .config import Config, load_config
from .errors import AllProvidersFailed, ErrorKind, NoCandidatesError, ProviderError
from .gateway import Gateway
from .types import ChatRequest, Message


class MessageIn(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: Any = None


class ChatIn(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = "auto"
    messages: list[MessageIn]
    stream: bool = False
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    temperature: Optional[float] = None
    user: Optional[str] = None
    session_id: Optional[str] = None


class ApiError(Exception):
    def __init__(self, status: int, message: str, kind: str = "invalid_request_error", code: Optional[str] = None,
                 headers: Optional[dict[str, str]] = None) -> None:
        super().__init__(message)
        self.status, self.message, self.kind, self.code, self.headers = status, message, kind, code, headers or {}


def error_body(message: str, kind: str, code: Optional[str] = None, **extra: Any) -> dict[str, Any]:
    return {"error": {"message": message, "type": kind, "code": code, **extra}}


def _text_of(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") in ("text", "input_text") and isinstance(part.get("text"), str):
                parts.append(part["text"])
            else:
                raise ApiError(400, "only text content parts are supported in version 1", code="unsupported_content")
        return "".join(parts)
    raise ApiError(400, "message content must be a string or a list of text parts")


def to_chat_request(body: ChatIn, session_header: Optional[str], mode_header: Optional[str]) -> ChatRequest:
    if not body.messages:
        raise ApiError(400, "messages must not be empty")
    messages: list[Message] = []
    for m in body.messages:
        role = {"developer": "system"}.get(m.role, m.role)
        if role not in ("system", "user", "assistant"):
            raise ApiError(400, f"messages with role '{m.role}' are not supported in version 1 (text only)",
                           code="unsupported_role")
        messages.append(Message(role, _text_of(m.content)))  # type: ignore[arg-type]
    if messages[-1].role != "user":
        raise ApiError(400, "the last message must come from the user")
    mode = "append" if (mode_header or "").lower() == "append" else "full"
    return ChatRequest(
        messages=messages,
        model=body.model or "auto",
        session_id=session_header or body.session_id or body.user,
        session_mode=mode,
        max_tokens=body.max_completion_tokens or body.max_tokens,
        temperature=body.temperature,
        stream=body.stream,
    )


def _failure_response(exc: Exception) -> JSONResponse:
    if isinstance(exc, NoCandidatesError):
        text = str(exc)
        status = 404 if "unknown model id" in text else 503
        return JSONResponse(error_body(text, "invalid_request_error" if status == 404 else "service_unavailable",
                                       "model_not_found" if status == 404 else None), status_code=status)
    if isinstance(exc, AllProvidersFailed):
        kinds = {a.error_kind for a in exc.attempts if not a.ok}
        status = 429 if kinds == {ErrorKind.RATE_LIMIT.value} else 503
        return JSONResponse(
            error_body(str(exc), "upstream_error", "all_providers_failed",
                       attempts=[a.__dict__ for a in exc.attempts]),
            status_code=status,
        )
    if isinstance(exc, ProviderError):
        status = 400 if exc.kind == ErrorKind.BAD_REQUEST else 502
        return JSONResponse(error_body(exc.message, "upstream_error", exc.kind.value), status_code=status)
    raise exc


def _sse(obj: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(obj)}\n\n".encode()


def create_app(gateway: Optional[Gateway] = None, config: Optional[Config] = None) -> FastAPI:
    if gateway is None:
        if config is None:
            config = load_config(os.environ.get("LLMROUTER_CONFIG", "config.yaml"))
        gateway = Gateway(config)
    gw = gateway

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await gw.aclose()

    app = FastAPI(title="llmrouter", version="0.1.0", lifespan=lifespan)
    api_key = os.environ.get("LLMROUTER_API_KEY")

    def check_auth(authorization: Optional[str] = Header(default=None)) -> None:
        if api_key and authorization != f"Bearer {api_key}":
            raise ApiError(401, "invalid or missing API key", "authentication_error", "invalid_api_key")

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(error_body(exc.message, exc.kind, exc.code), status_code=exc.status, headers=exc.headers)

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "providers": {n: p.enabled for n, p in gw.config.providers.items()},
            "models_available": [m.id for m in gw.config.models.values() if m.enabled and m.provider in gw.providers],
            "prices_verified": gw.config.prices_verified,
        }

    @app.get("/v1/models", dependencies=[Depends(check_auth)])
    async def models() -> dict[str, Any]:
        now = int(time.time())
        ids = ["auto"] + [m.id for m in gw.config.models.values() if m.enabled and m.provider in gw.providers]
        return {"object": "list", "data": [{"id": i, "object": "model", "created": now, "owned_by": "llmrouter"} for i in ids]}

    @app.get("/v1/router/stats", dependencies=[Depends(check_auth)])
    async def stats() -> dict[str, Any]:
        return {
            "cost_note": "list-price cost from configured prices"
            + ("" if gw.config.prices_verified else " (UNVERIFIED placeholder prices)"),
            **gw.log.summary(),
            "circuits": gw.executor.breakers.states(),
        }

    @app.get("/v1/router/log", dependencies=[Depends(check_auth)])
    async def log(limit: int = 50) -> dict[str, Any]:
        return {"data": gw.log.rows(limit=max(1, min(limit, 500)))}

    @app.delete("/v1/sessions/{sid}", dependencies=[Depends(check_auth)])
    async def delete_session(sid: str) -> dict[str, Any]:
        gw.store.delete_session(sid)
        return {"deleted": sid}

    @app.post("/v1/chat/completions", dependencies=[Depends(check_auth)])
    async def chat(
        body: ChatIn,
        x_session_id: Optional[str] = Header(default=None),
        x_memory_mode: Optional[str] = Header(default=None),
    ):
        req = to_chat_request(body, x_session_id, x_memory_mode)
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if not req.stream:
            try:
                res = await gw.chat(req)
            except (NoCandidatesError, AllProvidersFailed, ProviderError) as exc:
                return _failure_response(exc)
            comp = res.completion
            headers = {
                "X-Router-Model": res.completion.model_id,
                "X-Router-Strategy": res.decision.strategy,
                "X-Router-Failovers": str(res.failovers),
                "X-Router-Cost-USD": f"{res.cost_usd:.8f}",
                "X-Router-Compressed": str(bool(res.context and res.context.compressed)).lower(),
            }
            return JSONResponse(
                {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": comp.model_id,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": comp.text},
                                 "finish_reason": comp.finish_reason}],
                    "usage": {
                        "prompt_tokens": comp.usage.prompt_tokens,
                        "completion_tokens": comp.usage.completion_tokens,
                        "total_tokens": comp.usage.total_tokens,
                    },
                },
                headers=headers,
            )

        stream = gw.chat_stream(req)
        events = stream.events()
        try:
            first = await events.__anext__()  # surface pre-stream failures as real HTTP errors
        except StopAsyncIteration:
            first = None
        except (NoCandidatesError, AllProvidersFailed, ProviderError) as exc:
            return _failure_response(exc)

        def chunk(delta: dict[str, Any], finish: Optional[str] = None, **extra: Any) -> bytes:
            model = stream.decision.chosen.id if stream.decision else "auto"
            return _sse({
                "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra,
            })

        async def body_iter() -> AsyncIterator[bytes]:
            yield chunk({"role": "assistant", "content": ""})
            try:
                finish = "stop"
                pending = [first] if first is not None else []
                async for ev in _chain(pending, events):
                    if ev.delta:
                        yield chunk({"content": ev.delta})
                    if ev.finish_reason:
                        finish = ev.finish_reason
                usage = stream.run.usage if stream.run else None
                extra = {"usage": {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
                                   "total_tokens": usage.total_tokens}} if usage else {}
                yield chunk({}, finish, **extra)
                yield b"data: [DONE]\n\n"
            except (AllProvidersFailed, ProviderError) as exc:
                yield _sse(error_body(str(exc), "upstream_error", "stream_interrupted"))
            finally:
                await events.aclose()  # release the session lock even if the client went away

        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        if stream.decision:
            headers["X-Router-Strategy"] = stream.decision.strategy
            headers["X-Router-Model"] = stream.decision.chosen.id
        return StreamingResponse(body_iter(), media_type="text/event-stream", headers=headers)

    return app


async def _chain(first: list, rest: AsyncIterator) -> AsyncIterator:
    for item in first:
        yield item
    async for item in rest:
        yield item
