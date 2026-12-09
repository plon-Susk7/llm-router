import pytest

from llmrouter.config import MemoryConfig, ProviderConfig
from llmrouter.memory import (
    ContextBuilder,
    ExtractiveSummarizer,
    LLMSummarizer,
    SessionStore,
    build_full_history,
    build_truncated,
)
from llmrouter.memory.retrieval import bm25_rank, is_pinned
from llmrouter.providers import MockProvider
from llmrouter.types import Message


def chat(n_filler: int, fact_first: bool = True) -> list[Message]:
    """A conversation with a planted fact, many filler turns, then a question about the fact."""
    msgs: list[Message] = []
    if fact_first:
        msgs += [Message("user", "My lucky number is 42."), Message("assistant", "Noted.")]
    for i in range(n_filler):
        msgs += [
            Message("user", f"Tell me something about topic number {i} in a few sentences please."),
            Message("assistant", f"Here is a long answer about topic {i}. " + "Lorem ipsum dolor sit amet. " * 12),
        ]
    msgs.append(Message("user", "What is my lucky number?"))
    return msgs


def tight(**kw) -> MemoryConfig:
    return MemoryConfig(max_prompt_tokens=kw.pop("max_prompt_tokens", 600), **kw)


# ---------- store ----------

def test_sync_full_appends_only_new_messages():
    s = SessionStore()
    s.ensure_session("a")
    assert s.sync_full("a", [Message("user", "hi")]) == 1
    assert s.sync_full("a", [Message("user", "hi"), Message("assistant", "yo"), Message("user", "q")]) == 2
    assert [m.content for m in s.messages("a")] == ["hi", "yo", "q"]


def test_sync_full_handles_edited_history():
    s = SessionStore()
    s.ensure_session("a")
    s.sync_full("a", [Message("user", "one"), Message("assistant", "two"), Message("user", "three")])
    s.set_summary("a", 3, "old summary")
    s.sync_full("a", [Message("user", "one"), Message("assistant", "TWO EDITED"), Message("user", "three")])
    assert [m.content for m in s.messages("a")] == ["one", "TWO EDITED", "three"]
    assert s.summary("a") is None  # the summary described history that no longer exists


def test_append_mode_and_sessions_are_isolated():
    s = SessionStore()
    for sid in ("a", "b"):
        s.ensure_session(sid)
    s.append("a", [Message("user", "x")])
    s.append("a", [Message("assistant", "y")])
    s.append("b", [Message("user", "other")])
    assert [m.content for m in s.messages("a")] == ["x", "y"]
    assert [m.content for m in s.messages("b")] == ["other"]
    s.delete_session("a")
    assert s.messages("a") == []


def test_last_model_and_system_text():
    s = SessionStore()
    s.ensure_session("a")
    assert s.last_model("a") is None
    s.set_last_model("a", "m/x")
    s.set_system_text("a", "Be nice.")
    assert (s.last_model("a"), s.system_text("a")) == ("m/x", "Be nice.")


# ---------- retrieval ----------

def test_bm25_prefers_the_relevant_document():
    docs = ["we talked about the berlin deadline on friday", "cats are great", "pasta recipes and sauces"]
    ranked = bm25_rank("when is the berlin deadline?", docs)
    assert ranked and ranked[0][1] == 0
    assert bm25_rank("zzz", docs) == []


@pytest.mark.parametrize(
    "role, text, expected",
    [
        ("user", "My lucky number is 42.", True),
        ("user", "Please always answer in French.", True),
        ("user", "Remember that the budget is tight", True),
        ("user", "Tell me about volcanoes", False),
        ("assistant", "My lucky number is 42.", False),
    ],
)
def test_is_pinned(role, text, expected):
    assert is_pinned(role, text) is expected


# ---------- builder ----------

def make(msgs, cfg=None, system="You are helpful."):
    store = SessionStore()
    store.ensure_session("s")
    store.set_system_text("s", system)
    store.sync_full("s", msgs)
    return store, ContextBuilder(store, cfg or tight())


def test_short_conversation_passes_through_untouched():
    msgs = [Message("user", "hi"), Message("assistant", "hello"), Message("user", "how are you?")]
    _, builder = make(msgs, MemoryConfig(max_prompt_tokens=6000))
    built = builder.build("s")
    assert not built.compressed
    assert built.messages[0] == Message("system", "You are helpful.")
    assert built.messages[1:] == msgs


def test_long_conversation_is_compressed_within_budget_and_keeps_latest_turn():
    msgs = chat(40)
    _, builder = make(msgs)
    built = builder.build("s")
    assert built.compressed
    assert built.prompt_tokens < built.full_history_tokens / 4
    assert built.prompt_tokens <= 600 * 1.15
    assert built.messages[-1] == msgs[-1]
    assert built.messages[0].role == "system" and built.messages[0].content.startswith("You are helpful.")


async def recall(messages):
    p = MockProvider(ProviderConfig(name="m", type="mock", options={"mode": "recall"}))
    return (await p.complete("x", messages)).text


async def test_pinned_fact_survives_compression_where_truncation_forgets_it():
    msgs = chat(40)
    store, builder = make(msgs)
    built = builder.build("s")
    assert built.compressed and built.pinned >= 1
    assert await recall(built.messages) == "Your lucky number is 42."
    naive = build_truncated(store, "s", 600)
    assert await recall(naive) == "I don't know."  # the baseline loses it, which is the point
    assert await recall(build_full_history(store, "s")) == "Your lucky number is 42."


async def test_a_corrected_fact_wins():
    msgs = [Message("user", "My lucky number is 42."), Message("assistant", "ok"),
            Message("user", "Actually my lucky number is 7.")]
    msgs += chat(40, fact_first=False)
    _, builder = make(msgs)
    built = builder.build("s")
    assert await recall(built.messages) == "Your lucky number is 7."


def test_retrieval_brings_back_a_relevant_older_turn_that_is_not_a_stated_fact():
    msgs = [Message("user", "Tell me about the Berlin conference schedule."),
            Message("assistant", "The Berlin conference starts Monday and ends Wednesday.")]
    msgs += chat(40, fact_first=False)[:-1]
    msgs.append(Message("user", "Remind me about the Berlin conference?"))
    _, builder = make(msgs)
    built = builder.build("s")
    assert built.retrieved >= 1
    assert "starts Monday" in built.messages[0].content


def test_window_scales_with_the_target_models_context():
    msgs = chat(40)
    _, builder = make(msgs, MemoryConfig(max_prompt_tokens=100_000))
    small = builder.build("s", model_window=1_000)  # 60% of 1000 tokens
    large = builder.build("s", model_window=1_000_000)
    assert small.compressed and small.prompt_tokens < 800
    assert not large.compressed  # fits comfortably, so nothing is dropped


def test_huge_single_message_is_kept_whole():
    big = "word " * 5000
    msgs = [Message("user", "My lucky number is 42."), Message("assistant", "ok"), Message("user", big)]
    _, builder = make(msgs)
    built = builder.build("s")
    assert built.messages[-1].content == big


async def test_extractive_summarizer_keeps_newest_within_budget():
    s = ExtractiveSummarizer()
    dropped = [Message("user", f"Message number {i}. Extra detail.") for i in range(100)]
    text = await s.summarize("", dropped, max_tokens=60)
    assert "Message number 99" in text and "Message number 0:" not in text
    assert "Extra detail" not in text  # only the first sentence is kept


async def test_llm_summarizer_falls_back_when_the_model_fails():
    async def boom(_):
        raise RuntimeError("down")

    text = await LLMSummarizer(boom).summarize("", [Message("user", "Alpha beta.")], 100)
    assert "Alpha beta" in text


async def test_llm_summarizer_uses_model_output():
    async def fake(msgs):
        assert "Current summary" in msgs[0].content
        return "A short summary."

    assert await LLMSummarizer(fake).summarize("", [Message("user", "x")], 100) == "A short summary."


def test_stored_summary_is_used_for_turns_it_covers():
    msgs = chat(40, fact_first=False)
    store, builder = make(msgs)
    start = builder.build("s").recent_start
    # the gateway keeps the summary close to the window edge, so only a short gap is left over
    store.set_summary("s", start - 2, "The user asked about many topics.")
    built = builder.build("s")
    assert "The user asked about many topics." in built.messages[0].content
