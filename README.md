# llm-router

A cost-aware LLM router with cross-vendor failover and portable session memory, served as an
OpenAI-compatible proxy. Point any OpenAI client at it, set `model="auto"`, and it will:

- **route** each request to the cheapest configured model that looks capable of the task,
- **fail over** to another vendor when a call fails, including mid-stream, without the client noticing,
- **keep one vendor-neutral memory per session**, so a switch (planned for cost or forced by an
  outage) does not lose the conversation, and long chats are compressed to fit a token budget.

Version 1 is text only, written in Python, and built for free-tier use: Groq, Google Gemini and
OpenRouter (the adapters cover two wire formats: OpenAI-compatible and Gemini native).

> **Status.** The code is covered by 146 tests and the three benchmarks run end to end. The provider
> adapters are tested against mocked HTTP responses, **not yet against the live vendor APIs**. Nothing in
> this repository reports measured results on real models. See [Limitations](#limitations).

## How a request flows

```
 client ──► proxy (/v1/chat/completions)
              │ 1. ingest history into the session store (vendor-neutral)
              │ 2. router: filter models, estimate difficulty, order candidates
              │ 3. context builder: fit the history to the chosen model's window
              │ 4. failover executor: call, retry elsewhere on failure, continue broken streams
              │ 5. store the reply, refresh the rolling summary, log the decision
              ▼
        provider adapters:  OpenAI-compatible (Groq, OpenRouter)  |  Gemini native  |  mock
```

| Part | What it does | Code |
| --- | --- | --- |
| Canonical types | One message format every adapter translates to and from | `src/llmrouter/types.py` |
| Adapters | OpenAI-compatible, Gemini native, and a fault-injecting mock | `src/llmrouter/providers/` |
| Memory | SQLite session store, BM25 retrieval, fact pinning, rolling summary, context builder | `src/llmrouter/memory/` |
| Router | Difficulty heuristic, learned difficulty model, cost-aware choice, sticky sessions | `src/llmrouter/routing/` |
| Failover | Circuit breakers, ordered fallback, mid-stream continuation | `src/llmrouter/failover.py` |
| Gateway | Ties the above together and logs every decision | `src/llmrouter/gateway.py` |
| Server and CLI | OpenAI-compatible HTTP API, `serve`, `check`, `stats`, `train-router` | `server.py`, `cli.py` |
| Benchmarks | Routing, failover and memory experiments with baselines | `bench/` |

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,bench]"

copy config.example.yaml config.yaml
copy .env.example .env          # then put your free-tier keys in .env
.\.venv\Scripts\python.exe -m llmrouter.cli check
.\.venv\Scripts\python.exe -m llmrouter.cli serve
```

Then use it like any OpenAI endpoint:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
reply = client.chat.completions.create(
    model="auto",                                   # or a configured id such as "groq/llama-3.3-70b-versatile"
    messages=[{"role": "user", "content": "My lucky number is 42."}],
    extra_headers={"X-Session-Id": "demo"},         # turns on portable memory for this session
)
print(reply.choices[0].message.content)
```

Each response carries `X-Router-Model`, `X-Router-Strategy`, `X-Router-Failovers`,
`X-Router-Cost-USD` (list-price cost) and `X-Router-Compressed` headers. Other endpoints:
`GET /healthz`, `GET /v1/models`, `GET /v1/router/stats`, `GET /v1/router/log`,
`DELETE /v1/sessions/{id}`. Set `LLMROUTER_API_KEY` to require a bearer token, because the proxy
spends your provider keys. It binds to `127.0.0.1` by default.

## Design decisions worth knowing

- **Memory is the part vendors do not give you.** Chat APIs are stateless, so a fallback vendor
  already receives the history if you resend it. The problems are narrower: a stream that breaks
  after the user has seen tokens, vendor-specific state that cannot move, and history that no
  longer fits a cheaper model's window. The store keeps messages in one canonical format and the
  context builder rebuilds the prompt for whichever model is chosen.
- **Short sessions are never compressed.** The builder only acts when history exceeds the budget.
  Then the prompt is the system text, a memory block (facts the user stated, older turns retrieved
  by BM25 for the latest question, a rolling summary), and the newest turns verbatim.
- **Mid-stream failures are continued, not restarted.** The half-finished answer is handed to the
  next model with an instruction to continue. A visible seam is possible, so it is counted
  (`seams` in the log and the benchmark). `failover.midstream: error` ends the stream instead.
- **Circuit breakers deprioritise, they do not ban.** The failover benchmark showed that a breaker
  which fully blocks an open provider makes things worse when every provider is flaky, so open
  circuits are tried last, while attempts remain.
- **A rate limit trips one model's breaker, an outage trips the provider's.** Free-tier quotas are
  usually per model.
- **Sticky sessions.** A session stays on its model while that model is still adequate, which keeps
  any warm prompt cache and a consistent style. The router moves only when difficulty exceeds the
  model's strength or a failure forces it. Routing is per task, not per turn.
- **A client that names a model gets exactly that model**, with no silent substitution.

## Configuration

`config.example.yaml` documents every setting. Two things need your attention before any cost
figure is meaningful:

1. `price_in` / `price_out` are **placeholders**. Set them from each provider's pricing page and
   set `prices_verified: true`. Until then every report prints an `UNVERIFIED PRICES` warning.
2. `strength` (0 to 1) is a guess at how hard a task each model can be trusted with. Calibrate it
   with `python -m bench.run_routing --per-model` rather than trusting the defaults.

Free tiers return no bill, so "cost" everywhere means **list-price cost**: published per-token price
times tokens used.

## Benchmarks

```powershell
.\.venv\Scripts\python.exe -m bench.run_routing --sim --per-model     # no network
.\.venv\Scripts\python.exe -m bench.run_failover
.\.venv\Scripts\python.exe -m bench.run_memory --sim
```

See [bench/README.md](bench/README.md) for live runs on free tiers, how the request cap and cache
work, and how to read the output. Runs with `--sim` use a mock provider and are labelled
**SIMULATED** in their output: they validate the pipeline and must not be quoted as results.

## Limitations

- **Not yet run against live vendors.** The adapters are tested with mocked HTTP only. Expect small
  fixes when you first run them: model ids change, and the free-tier limits were not all published
  in a form this project could read.
- **Text only.** No tool calls, images or audio. Tool calls would need id remapping between vendors
  and care that a retry never re-runs a side effect.
- **Token counts are estimates** (about 3.5 characters per token). Providers' reported usage is
  used for cost whenever they return it.
- **Retrieval is lexical (BM25).** It avoids spending free-tier quota on embeddings, but misses
  paraphrases. Embeddings are a natural next step.
- **Difficulty estimation is crude.** The heuristic and the learned router are baselines; the
  benchmark exists to show when they fail. Synthetic tasks are a proxy for real prompts.
- **Prompt-cache effects are not modelled.** Switching models loses a vendor's cache discount; the
  sticky-session rule is a hedge, not a measured optimisation.
- **Single process.** SQLite stores and in-process circuit breakers, with a lock per session.

## Project layout

```
src/llmrouter/   the library and server
bench/           benchmark scripts, task generator, sim config
tests/           146 tests: adapters, memory, routing, failover, gateway, server, benchmarks
config.example.yaml, .env.example
```

## Development

```powershell
.\.venv\Scripts\python.exe -m pytest
```

MIT licensed.
