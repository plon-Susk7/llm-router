import json

import pytest
from fastapi.testclient import TestClient

from pathlib import Path

from llmrouter.cli import load_dotenv, main
from llmrouter.errors import ErrorKind
from llmrouter.server import create_app

from test_gateway import make_gateway


@pytest.fixture
def setup():
    gw, providers = make_gateway()
    client = TestClient(create_app(gw))
    return client, gw, providers


def post(client, messages, **extra):
    headers = extra.pop("headers", {})
    return client.post("/v1/chat/completions", json={"model": "auto", "messages": messages, **extra}, headers=headers)


def test_chat_completion_shape_and_router_headers(setup):
    client, gw, _ = setup
    r = post(client, [{"role": "user", "content": "hello"}])
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "Noted."}
    assert body["model"] == "p1/a"
    assert set(body["usage"]) == {"prompt_tokens", "completion_tokens", "total_tokens"}
    assert r.headers["x-router-model"] == "p1/a"
    assert r.headers["x-router-failovers"] == "0"
    assert float(r.headers["x-router-cost-usd"]) > 0


def test_session_memory_through_the_http_api(setup):
    client, _, _ = setup
    msgs = [{"role": "user", "content": "My lucky number is 42."}]
    first = post(client, msgs, headers={"X-Session-Id": "abc"}).json()
    msgs += [first["choices"][0]["message"], {"role": "user", "content": "What is my lucky number?"}]
    second = post(client, msgs, headers={"X-Session-Id": "abc"}).json()
    assert second["choices"][0]["message"]["content"] == "Your lucky number is 42."


def test_openai_user_field_is_used_as_the_session_id(setup):
    client, gw, _ = setup
    post(client, [{"role": "user", "content": "My lucky number is 42."}], user="u-7")
    assert [m.content for m in gw.store.messages("u-7")][0] == "My lucky number is 42."


def test_append_mode_header(setup):
    client, _, _ = setup
    h = {"X-Session-Id": "ap", "X-Memory-Mode": "append"}
    post(client, [{"role": "user", "content": "My lucky number is 42."}], headers=h)
    r = post(client, [{"role": "user", "content": "What is my lucky number?"}], headers=h)
    assert r.json()["choices"][0]["message"]["content"] == "Your lucky number is 42."


def test_content_parts_and_developer_role_are_accepted(setup):
    client, _, providers = setup
    r = post(client, [
        {"role": "developer", "content": "Be terse."},
        {"role": "user", "content": [{"type": "text", "text": "hi "}, {"type": "text", "text": "there"}]},
    ])
    assert r.status_code == 200
    sent = providers["p1"].seen_prompts[-1]
    assert sent[0].role == "system" and sent[1].content == "hi there"


@pytest.mark.parametrize(
    "messages, fragment",
    [
        ([], "must not be empty"),
        ([{"role": "assistant", "content": "x"}], "last message must come from the user"),
        ([{"role": "tool", "content": "x"}, {"role": "user", "content": "y"}], "not supported"),
        ([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://x"}}]}], "text content"),
    ],
)
def test_bad_requests_are_400s_in_the_openai_error_shape(setup, messages, fragment):
    client, _, _ = setup
    r = post(client, messages)
    assert r.status_code == 400
    assert fragment in r.json()["error"]["message"]


def test_unknown_model_is_404(setup):
    client, _, _ = setup
    r = post(client, [{"role": "user", "content": "hi"}], model="nope/none")
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"


def test_all_providers_down_is_503_with_the_attempt_path(setup):
    client, _, providers = setup
    providers["p1"].down = providers["p2"].down = True
    r = post(client, [{"role": "user", "content": "hi"}])
    assert r.status_code == 503
    err = r.json()["error"]
    assert err["code"] == "all_providers_failed" and len(err["attempts"]) == 2


def test_all_rate_limited_is_429(setup):
    client, _, providers = setup
    providers["p1"].fail_next(1, ErrorKind.RATE_LIMIT)
    providers["p2"].fail_next(1, ErrorKind.RATE_LIMIT)
    assert post(client, [{"role": "user", "content": "hi"}]).status_code == 429


def test_failover_is_invisible_but_reported(setup):
    client, _, providers = setup
    providers["p1"].fail_next(1, ErrorKind.SERVER)
    r = post(client, [{"role": "user", "content": "hi"}])
    assert r.status_code == 200 and r.json()["model"] == "p2/c"
    assert r.headers["x-router-failovers"] == "1"


def sse_events(response):
    out = []
    for line in response.iter_lines():
        if line.startswith("data: "):
            out.append(line[6:])
    return out


def test_streaming_returns_sse_chunks_then_done(setup):
    client, _, _ = setup
    with client.stream("POST", "/v1/chat/completions", json={
        "model": "auto", "stream": True,
        "messages": [{"role": "user", "content": "My lucky number is 42."},
                     {"role": "user", "content": "What is my lucky number?"}],
    }) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        events = sse_events(r)
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text == "Your lucky number is 42."
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["usage"]["total_tokens"] > 0


def test_stream_that_cannot_start_returns_a_real_http_error(setup):
    client, _, providers = setup
    providers["p1"].down = providers["p2"].down = True
    r = client.post("/v1/chat/completions", json={"stream": True, "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 503


def test_midstream_cut_is_continued_over_http(setup):
    client, _, providers = setup
    providers["p1"].cut_next_stream(after_chunks=2)
    with client.stream("POST", "/v1/chat/completions", json={
        "stream": True,
        "messages": [{"role": "user", "content": "My lucky number is 42."},
                     {"role": "user", "content": "What is my lucky number?"}],
    }) as r:
        events = sse_events(r)
    chunks = [json.loads(e) for e in events[:-1]]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    # the continuation prompt is not understood by the recall mock, so only check the stream completed
    assert events[-1] == "[DONE]" and text.startswith("Your lucky")


def test_health_models_stats_log_and_session_delete(setup):
    client, gw, _ = setup
    post(client, [{"role": "user", "content": "hi"}], headers={"X-Session-Id": "del"})
    health = client.get("/healthz").json()
    assert health["status"] == "ok" and health["prices_verified"] is True
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert ids == ["auto", "p1/a", "p2/c"]
    stats = client.get("/v1/router/stats").json()
    assert stats["chat_ok"] == 1 and "circuits" in stats
    assert client.get("/v1/router/log?limit=5").json()["data"][0]["status"] == "ok"
    assert client.delete("/v1/sessions/del").json() == {"deleted": "del"}
    assert gw.store.messages("del") == []


def test_api_key_protects_the_proxy(monkeypatch):
    monkeypatch.setenv("LLMROUTER_API_KEY", "sekret")
    gw, _ = make_gateway()
    client = TestClient(create_app(gw))
    body = {"messages": [{"role": "user", "content": "hi"}]}
    assert client.post("/v1/chat/completions", json=body).status_code == 401
    ok = client.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer sekret"})
    assert ok.status_code == 200
    assert client.get("/healthz").status_code == 200  # health stays open for probes


# ---------- CLI ----------

def test_load_dotenv_does_not_override_existing_variables(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# comment\nA_KEY=from-file\nB_KEY='quoted'\nEMPTY=\n", encoding="utf-8")
    monkeypatch.setenv("A_KEY", "already")
    monkeypatch.delenv("B_KEY", raising=False)
    load_dotenv(str(env))
    import os
    assert os.environ["A_KEY"] == "already" and os.environ["B_KEY"] == "quoted"
    monkeypatch.delenv("B_KEY")


def test_cli_check_reports_missing_keys(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)  # so a real .env in the project folder cannot leak keys into the test
    config = str(ROOT / "config.example.yaml")
    for k in ("GROQ_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    code = main(["check", "--config", config])
    out = capsys.readouterr().out
    assert code == 1 and "missing GROQ_API_KEY" in out and "prices_verified is false" in out
    monkeypatch.setenv("GROQ_API_KEY", "x")
    assert main(["check", "--config", config]) == 0

ROOT = Path(__file__).resolve().parent.parent
