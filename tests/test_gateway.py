import pytest

from llmrouter.config import parse_config
from llmrouter.errors import AllProvidersFailed, ErrorKind, NoCandidatesError
from llmrouter.gateway import Gateway
from llmrouter.providers import MockProvider
from llmrouter.types import ChatRequest, Message


def make_gateway(router=None, memory=None, failover=None, mode="recall"):
    raw = {
        "log_db": ":memory:",
        "prices_verified": True,
        "providers": {
            "p1": {"type": "mock", "options": {"mode": mode}},
            "p2": {"type": "mock", "options": {"mode": mode}},
        },
        "models": [
            {"id": "p1/a", "provider": "p1", "name": "a", "strength": 0.4, "context_window": 100000,
             "price_in": 1.0, "price_out": 2.0},
            {"id": "p2/c", "provider": "p2", "name": "c", "strength": 0.8, "context_window": 100000,
             "price_in": 4.0, "price_out": 8.0},
        ],
        "router": router or {"strategy": "fixed", "fixed_model": "p1/a"},
        "memory": {"db_path": ":memory:", "max_prompt_tokens": 600, **(memory or {})},
        "failover": failover or {},
    }
    cfg = parse_config(raw)
    providers = {n: MockProvider(p) for n, p in cfg.providers.items()}
    return Gateway(cfg, providers), providers


class Conversation:
    """Plays a client that resends its full history each turn, as OpenAI clients do."""

    def __init__(self, gw, sid="s1", system="You are helpful."):
        self.gw, self.sid = gw, sid
        self.history = [Message("system", system)]

    async def say(self, text, **kw):
        self.history.append(Message("user", text))
        result = await self.gw.chat(ChatRequest(list(self.history), session_id=self.sid, **kw))
        self.history.append(Message("assistant", result.completion.text))
        return result


async def test_stateless_request_works_and_leaves_nothing_behind():
    gw, _ = make_gateway()
    res = await gw.chat(ChatRequest([Message("user", "hello")]))
    assert res.completion.text == "Noted."
    assert gw.log.summary()["chat_ok"] == 1
    assert gw.log.rows()[0]["session_id"] is None
    # the throw-away session was deleted
    assert gw.store._conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 0


async def test_session_keeps_history_and_sends_it_upstream():
    gw, providers = make_gateway()
    conv = Conversation(gw)
    await conv.say("My lucky number is 42.")
    res = await conv.say("What is my lucky number?")
    assert res.completion.text == "Your lucky number is 42."
    assert [m.content for m in gw.store.messages("s1")][-1] == "Your lucky number is 42."
    sent = providers["p1"].seen_prompts[-1]
    assert sent[0] == Message("system", "You are helpful.")
    assert sent[1].content == "My lucky number is 42."


async def test_client_retry_does_not_duplicate_the_user_message():
    gw, providers = make_gateway()
    providers["p1"].down = providers["p2"].down = True
    req = ChatRequest([Message("user", "My lucky number is 42."), Message("user", "What is my lucky number?")],
                      session_id="r")
    with pytest.raises(AllProvidersFailed):
        await gw.chat(req)
    providers["p1"].down = False
    res = await gw.chat(req)
    assert res.completion.text == "Your lucky number is 42."
    contents = [m.content for m in gw.store.messages("r")]
    assert contents.count("What is my lucky number?") == 1
    rows = gw.log.rows()
    assert [r["status"] for r in rows] == ["ok", "error"]


async def test_long_session_is_compressed_but_the_fact_survives():
    gw, providers = make_gateway()
    conv = Conversation(gw)
    await conv.say("My lucky number is 42.")
    for i in range(80):
        await conv.say(f"Tell me something about topic number {i} in a few sentences please.")
    res = await conv.say("What is my lucky number?")
    assert res.completion.text == "Your lucky number is 42."
    assert res.context.compressed
    assert res.context.prompt_tokens <= 600 * 1.1
    assert res.context.prompt_tokens < res.context.full_history_tokens / 3
    assert gw.store.summary("s1") is not None  # turns that fell out of the window were folded in
    row = gw.log.rows()[0]
    assert row["compressed"] == 1 and row["full_history_tokens"] > row["prompt_tokens"]


async def test_outage_mid_conversation_switches_vendor_and_keeps_context():
    gw, providers = make_gateway()
    conv = Conversation(gw)
    await conv.say("My lucky number is 42.")
    for i in range(25):
        await conv.say(f"Tell me something about topic number {i} in a few sentences please.")
    assert providers["p1"].calls > 0 and providers["p2"].calls == 0
    providers["p1"].down = True  # the vendor serving this session goes away
    res = await conv.say("What is my lucky number?")
    assert res.completion.model_id == "p2/c"
    assert res.completion.text == "Your lucky number is 42."
    assert res.failovers == 1
    assert gw.store.last_model("s1") == "p2/c"


async def test_streaming_midstream_cut_is_continued_and_stored_whole():
    gw, providers = make_gateway()
    conv = Conversation(gw, sid="st")
    await conv.say("My lucky number is 42.")
    providers["p1"].cut_next_stream(after_chunks=2)
    conv.history.append(Message("user", "What is my lucky number?"))
    stream = gw.chat_stream(ChatRequest(list(conv.history), session_id="st", stream=True))
    pieces = [e.delta async for e in stream.events()]
    delivered = "".join(pieces)
    assert stream.run.seams == 1 and stream.run.model.id == "p2/c"
    assert delivered.startswith("Your lucky")
    assert gw.store.messages("st")[-1].content == delivered  # exactly what the client saw
    row = gw.log.rows()[0]
    assert row["seams"] == 1 and row["failovers"] == 1


async def test_stream_failure_is_logged_as_an_error():
    gw, providers = make_gateway()
    providers["p1"].down = providers["p2"].down = True
    stream = gw.chat_stream(ChatRequest([Message("user", "hi")], stream=True))
    with pytest.raises(AllProvidersFailed):
        async for _ in stream.events():
            pass
    assert gw.log.rows()[0]["status"] == "error"


async def test_pinned_model_and_unknown_model():
    gw, providers = make_gateway()
    res = await gw.chat(ChatRequest([Message("user", "hi")], model="p2/c"))
    assert res.completion.model_id == "p2/c" and providers["p1"].calls == 0
    with pytest.raises(NoCandidatesError):
        await gw.chat(ChatRequest([Message("user", "hi")], model="nope/x"))


async def test_pinned_model_does_not_fail_over():
    gw, providers = make_gateway()
    providers["p2"].down = True
    with pytest.raises(AllProvidersFailed):
        await gw.chat(ChatRequest([Message("user", "hi")], model="p2/c"))
    assert providers["p1"].calls == 0


async def test_cost_is_list_price_times_tokens():
    gw, _ = make_gateway()
    res = await gw.chat(ChatRequest([Message("user", "hello")], model="p2/c"))
    u = res.completion.usage
    assert res.cost_usd == pytest.approx((u.prompt_tokens * 4.0 + u.completion_tokens * 8.0) / 1e6)


async def test_append_mode_lets_the_proxy_own_the_history():
    gw, providers = make_gateway()
    await gw.chat(ChatRequest([Message("system", "Be brief."), Message("user", "My lucky number is 42.")],
                              session_id="ap", session_mode="append"))
    res = await gw.chat(ChatRequest([Message("user", "What is my lucky number?")],
                                    session_id="ap", session_mode="append"))
    assert res.completion.text == "Your lucky number is 42."
    assert gw.store.system_text("ap") == "Be brief."


async def test_sticky_routing_keeps_the_session_on_its_model():
    gw, providers = make_gateway(router={"strategy": "heuristic", "sticky": True})
    conv = Conversation(gw, sid="sticky")
    first = await conv.say("hi")
    second = await conv.say("hello again")
    assert first.completion.model_id == second.completion.model_id
    assert second.decision.sticky


async def test_llm_summarizer_runs_through_the_gateway_and_is_logged_separately():
    gw, providers = make_gateway(memory={"summarizer": "llm"})
    conv = Conversation(gw, sid="llm")
    await conv.say("My lucky number is 42.")
    for i in range(30):
        await conv.say(f"Tell me something about topic number {i} in a few sentences please.")
    purposes = {r["purpose"] for r in gw.log.rows(limit=500)}
    assert purposes == {"chat", "summary"}
    assert gw.store.summary("llm") is not None
