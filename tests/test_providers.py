import json

import httpx
import pytest

from llmrouter.config import ProviderConfig
from llmrouter.errors import ErrorKind, ProviderError
from llmrouter.providers import GeminiProvider, MockProvider, OpenAICompatProvider
from llmrouter.providers.gemini import to_gemini_payload
from llmrouter.types import Message

MSGS = [
    Message("system", "Be brief."),
    Message("user", "Hi"),
    Message("assistant", "Hello"),
    Message("user", "What is 2+2?"),
]


def oa_provider(handler):
    cfg = ProviderConfig(name="oa", type="openai_compat", base_url="https://api.example/v1", api_key_env="OA_KEY")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenAICompatProvider(cfg, client)


def gem_provider(handler):
    cfg = ProviderConfig(name="gem", type="gemini", base_url="https://gem.example/v1beta", api_key_env="GEM_KEY")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return GeminiProvider(cfg, client)


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OA_KEY", "oa-secret")
    monkeypatch.setenv("GEM_KEY", "gem-secret")


# ---------- OpenAI-compatible ----------

async def test_openai_complete_sends_expected_request_and_parses_reply():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "4"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 1},
        })

    result = await oa_provider(handler).complete("m1", MSGS, max_tokens=50, temperature=0.2)
    assert seen["url"] == "https://api.example/v1/chat/completions"
    assert seen["auth"] == "Bearer oa-secret"
    assert seen["body"]["model"] == "m1"
    assert seen["body"]["max_tokens"] == 50
    assert seen["body"]["messages"][0] == {"role": "system", "content": "Be brief."}
    assert result.text == "4"
    assert (result.usage.prompt_tokens, result.usage.completion_tokens) == (12, 1)


@pytest.mark.parametrize(
    "status, kind, failoverable",
    [
        (429, ErrorKind.RATE_LIMIT, True),
        (503, ErrorKind.SERVER, True),
        (500, ErrorKind.SERVER, True),
        (404, ErrorKind.SERVER, True),
        (401, ErrorKind.AUTH, True),
        (402, ErrorKind.AUTH, True),
        (400, ErrorKind.BAD_REQUEST, False),
        (422, ErrorKind.BAD_REQUEST, False),
    ],
)
async def test_openai_http_errors_are_classified(status, kind, failoverable):
    def handler(request):
        return httpx.Response(status, json={"error": {"message": "nope"}}, headers={"retry-after": "7"})

    with pytest.raises(ProviderError) as info:
        await oa_provider(handler).complete("m1", MSGS)
    assert info.value.kind == kind
    assert info.value.failoverable is failoverable
    assert info.value.retry_after == 7.0
    assert "nope" in info.value.message


async def test_openai_timeout_and_connection_errors():
    def timeout(request):
        raise httpx.ReadTimeout("slow", request=request)

    def refused(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ProviderError) as t:
        await oa_provider(timeout).complete("m", MSGS)
    assert t.value.kind == ErrorKind.TIMEOUT
    with pytest.raises(ProviderError) as c:
        await oa_provider(refused).complete("m", MSGS)
    assert c.value.kind == ErrorKind.CONNECTION


async def test_openai_unexpected_shape_is_a_server_error():
    def handler(request):
        return httpx.Response(200, json={"oops": True})

    with pytest.raises(ProviderError) as info:
        await oa_provider(handler).complete("m", MSGS)
    assert info.value.kind == ErrorKind.SERVER


def sse(*chunks: str) -> bytes:
    return ("".join(f"data: {c}\n\n" for c in chunks)).encode()


async def test_openai_stream_yields_deltas_and_finish():
    def handler(request):
        body = json.loads(request.content)
        assert body["stream"] is True
        return httpx.Response(200, content=sse(
            json.dumps({"choices": [{"delta": {"role": "assistant"}}]}),
            json.dumps({"choices": [{"delta": {"content": "Hel"}}]}),
            json.dumps({"choices": [{"delta": {"content": "lo"}, "finish_reason": None}]}),
            json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
            "[DONE]",
        ), headers={"content-type": "text/event-stream"})

    events = [e async for e in oa_provider(handler).stream("m", MSGS)]
    assert "".join(e.delta for e in events) == "Hello"
    assert events[-1].finish_reason == "stop"


async def test_openai_stream_error_event_raises():
    def handler(request):
        return httpx.Response(200, content=sse(
            json.dumps({"choices": [{"delta": {"content": "Hi"}}]}),
            json.dumps({"error": {"message": "upstream died"}}),
        ))

    got = []
    with pytest.raises(ProviderError) as info:
        async for e in oa_provider(handler).stream("m", MSGS):
            got.append(e.delta)
    assert got == ["Hi"]  # the error arrives after output started: a mid-stream failure
    assert "upstream died" in info.value.message


async def test_openai_stream_http_error_before_first_chunk():
    def handler(request):
        return httpx.Response(429, json={"error": {"message": "slow down"}})

    with pytest.raises(ProviderError) as info:
        async for _ in oa_provider(handler).stream("m", MSGS):
            pass
    assert info.value.kind == ErrorKind.RATE_LIMIT


# ---------- Gemini ----------

def test_gemini_payload_translation():
    payload = to_gemini_payload(MSGS, 64, 0.5)
    assert payload["systemInstruction"] == {"parts": [{"text": "Be brief."}]}
    assert [c["role"] for c in payload["contents"]] == ["user", "model", "user"]
    assert payload["contents"][1]["parts"] == [{"text": "Hello"}]
    assert payload["generationConfig"] == {"maxOutputTokens": 64, "temperature": 0.5}


def test_gemini_merges_same_role_neighbours_and_starts_with_user():
    payload = to_gemini_payload(
        [Message("assistant", "a1"), Message("assistant", "a2"), Message("user", "u")], None, None
    )
    roles = [c["role"] for c in payload["contents"]]
    assert roles == ["user", "model", "user"]
    assert payload["contents"][1]["parts"] == [{"text": "a1"}, {"text": "a2"}]
    assert "generationConfig" not in payload


async def test_gemini_complete_parses_reply_and_usage():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["key"] = request.headers["x-goog-api-key"]
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "four"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 1},
        })

    result = await gem_provider(handler).complete("gemini-x", MSGS)
    assert seen["url"] == "https://gem.example/v1beta/models/gemini-x:generateContent"
    assert seen["key"] == "gem-secret"
    assert result.text == "four"
    assert result.usage.prompt_tokens == 9
    assert result.finish_reason == "stop"


async def test_gemini_blocked_prompt_is_a_result_not_an_error():
    def handler(request):
        return httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})

    result = await gem_provider(handler).complete("g", MSGS)
    assert result.text == "" and result.finish_reason == "content_filter"


async def test_gemini_no_candidates_is_a_server_error():
    def handler(request):
        return httpx.Response(200, json={})

    with pytest.raises(ProviderError) as info:
        await gem_provider(handler).complete("g", MSGS)
    assert info.value.kind == ErrorKind.SERVER


async def test_gemini_rate_limit():
    def handler(request):
        return httpx.Response(429, json={"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})

    with pytest.raises(ProviderError) as info:
        await gem_provider(handler).complete("g", MSGS)
    assert info.value.kind == ErrorKind.RATE_LIMIT


async def test_gemini_stream():
    def handler(request):
        assert str(request.url).endswith(":streamGenerateContent?alt=sse")
        return httpx.Response(200, content=sse(
            json.dumps({"candidates": [{"content": {"parts": [{"text": "Hel"}]}}]}),
            json.dumps({"candidates": [{"content": {"parts": [{"text": "lo"}]}, "finishReason": "STOP"}],
                        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2}}),
        ))

    events = [e async for e in gem_provider(handler).stream("g", MSGS)]
    assert "".join(e.delta for e in events) == "Hello"
    assert events[-1].finish_reason == "stop"
    assert events[-1].usage.completion_tokens == 2


# ---------- Mock ----------

def mock(**options):
    return MockProvider(ProviderConfig(name="mock", type="mock", options=options))


async def test_mock_recall_answers_from_context_and_forgets_when_context_is_missing():
    p = mock(mode="recall")
    with_fact = [Message("user", "My lucky number is 42."), Message("user", "What is my lucky number?")]
    assert (await p.complete("m", with_fact)).text == "Your lucky number is 42."
    without = [Message("user", "What is my lucky number?")]
    assert (await p.complete("m", without)).text == "I don't know."


async def test_mock_fail_next_and_down():
    p = mock()
    p.fail_next(1, ErrorKind.RATE_LIMIT)
    with pytest.raises(ProviderError) as info:
        await p.complete("m", MSGS)
    assert info.value.kind == ErrorKind.RATE_LIMIT
    assert (await p.complete("m", MSGS)).text == "mock reply"
    p.down = True
    with pytest.raises(ProviderError):
        await p.complete("m", MSGS)


async def test_mock_midstream_cut():
    p = mock(mode="recall")
    p.cut_next_stream(after_chunks=1)
    got = []
    with pytest.raises(ProviderError) as info:
        async for e in p.stream("m", [Message("user", "My lucky number is 42."), Message("user", "What is my lucky number?")]):
            got.append(e.delta)
    assert len(got) == 1
    assert info.value.kind == ErrorKind.CONNECTION


async def test_mock_skill_mode_is_deterministic_and_difficulty_sensitive():
    p = mock(mode="skill", seed=3, skill={"weak": 0.2, "strong": 0.9})
    easy = [Message("user", "q <<sim:difficulty=0.1;answer=OK>>")]
    hard = [Message("user", "q <<sim:difficulty=0.95;answer=OK>>")]
    assert (await p.complete("strong", easy)).text == "OK"
    assert (await p.complete("weak", hard)).text == "no idea"
    again = [(await p.complete("weak", easy)).text for _ in range(3)]
    assert len(set(again)) == 1
