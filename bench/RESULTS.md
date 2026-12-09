# Live results log

Real runs against real free-tier models, with everything that limits what they show. Newest first.
Raw output stays local (`bench/results/` is git-ignored); the commands to reproduce are below.

## 2026-12-09: second live routing run (harder tasks, 30 test tasks)

**Setup.** `bench/live_free_config.yaml` at commit "Harder benchmark tasks", 60 generated tasks (20 per
level; hard level = 6-person logic puzzles, 5-digit multiplication, date arithmetic, modular powers,
5-step string transforms), 30 train and 30 test, seed 0, `--max-tokens 512`, one attempt per request.
Models: `gemini/flash-lite`, `groq/qwen-27b` (qwen3.8-27b), `groq/gpt-oss-20b`, `groq/gpt-oss-120b`.

```powershell
python -m bench.run_routing --config bench/live_free_config.yaml --n-per-level 20 --per-model --max-requests 220 --min-interval 5 --max-tokens 512
```

**Each model alone on the 30 test tasks**

| model | easy | medium | hard | answered | correct of answered | cost per 1k (placeholder) |
| --- | --- | --- | --- | --- | --- | --- |
| gemini/flash-lite | 9/10 | 9/10 | 4/10 | 30 | 22 (0.73) | 0.0458 |
| groq/qwen-27b | 8/10 | 8/10 | 4/10 | 24 | 20 (0.83) | 0.0596 |
| groq/gpt-oss-20b | 9/10 | 10/10 | 1/10 | 30 | 20 (0.67) | 0.1419 |
| groq/gpt-oss-120b | 9/10 | 10/10 | 6/10 | 30 | 25 (0.83) | 0.1428 |

**Routers** (accuracy over answered tasks, 95% intervals about 0.55 to 0.93)

| setting | correct | cost per 1k (placeholder) | model mix |
| --- | --- | --- | --- |
| always gpt-oss-120b | 25/30 | 0.1428 | 120b 30 |
| always flash-lite | 22/30 | 0.0458 | flash-lite 30 |
| heuristic, best setting (bias +0.3) | 23/30 | 0.1360 | 120b 4, 20b 26 |
| learned, bias -0.2 | 25/30 | 0.0661 | flash-lite 23, 120b 4, 20b 3 |
| learned, bias +0.0 | 23/30 | 0.0812 | flash-lite 17, 120b 7, 20b 6 |
| oracle (cheapest correct model per task) | 30/30 | 0.0838 | n/a |

**What this run supports**

- The hard level now separates the models, which the first run could not do.
- The heuristic router did **not** beat the simple baselines at any bias.
- The learned router at its lowest bias matched always-120b on correct answers (25/30) at about half
  the placeholder cost, and the oracle shows headroom (every task is solved by some model at 59% lower
  cost than always-120b). That is a lead worth testing, **not a result**: it is one setting picked
  after seeing 30 test tasks, among 12, and every interval overlaps.
- `qwen-27b` alone matched always-120b accuracy at 42% of the cost on the tasks it answered, so
  "always use the best cheap model" is a strong competitor that any router must beat, and a router is
  only worth its complexity if it does.

**Problems with this run that must be fixed before quoting anything**

- **Token cap.** `--max-tokens 512` truncated reasoning: 9 of 10 hard answers from `gpt-oss-20b` and 4 of 10
  from `gpt-oss-120b` stopped at exactly the cap. Their hard-level scores measure the cap as much as the
  model. Rerun the hard level with a larger cap (2048 or more).
- **Upstream errors.** 6 of 30 `qwen-27b` requests hit Groq's per-organisation rate limit, and 4 others
  hit Gemini timeouts or "high demand" errors. They are excluded from accuracy, which can bias a model's
  score, and they make per-model sample sizes unequal.
- **Sample size.** 30 test tasks and 15 per hard-level task kind is too few: gaps under about 0.18 are noise.
- **Prices are placeholders**, and the cost of reasoning models depends on hidden reasoning tokens.
- **Selection on the test set.** The settings table above was read after seeing results. Decide the
  comparison and the settings before the next run, and keep a test split that was never looked at.

## 2026-12-09: first live routing run (small, exploratory)

**Setup.** `bench/live_free_config.yaml`, 30 generated tasks (10 per level), split 15 train and 15 test,
seed 0, `--max-tokens 512`, one attempt per request. Four models:
`openrouter/lfm-small` (liquid/lfm-3-1.7b:free), `gemini/flash-lite` (gemini-flash-lite-latest alias),
`groq/gpt-oss-20b`, `groq/gpt-oss-120b`.

```powershell
python -m bench.run_routing --config bench/live_free_config.yaml --n-per-level 10 --per-model --max-requests 60 --min-interval 3 --max-tokens 512
```

**Each model alone on the 15 test tasks**

| model | correct | 95% interval |
| --- | --- | --- |
| openrouter/lfm-small | 12/15 | 0.55 to 0.93 |
| gemini/flash-lite | 14/15 | 0.70 to 0.99 |
| groq/gpt-oss-20b | 14/15 | 0.70 to 0.99 |
| groq/gpt-oss-120b | 15/15 | 0.80 to 1.00 |

**Routers on the same 15 tasks** (list-price cost, placeholder prices, see below)

| setting | correct | cost per 1k tasks | model mix |
| --- | --- | --- | --- |
| always gpt-oss-120b | 15/15 | 0.0727 | 120b 15 |
| always lfm-small | 12/15 | 0.0135 | lfm 15 |
| heuristic, bias +0.3 | 15/15 | 0.0644 | 120b 4, 20b 11 |
| learned, bias -0.2 | 15/15 | 0.0379 | flash-lite 7, 120b 2, 20b 1, lfm 5 |
| learned, bias +0.0 | 15/15 | 0.0511 | flash-lite 2, 120b 7, 20b 1, lfm 5 |

The full table is what `summary.md` prints; the rows above are the informative ones.

**What this does and does not show**

- The pipeline works end to end on real vendors: three wire formats of error (timeout, server error,
  rate limit) were classified correctly, and tasks that hit an upstream error are kept out of accuracy.
- With 15 test tasks every accuracy interval is about 0.2 to 0.3 wide. The gap between always-120b
  (15/15) and always-lfm (12/15) is **not statistically distinguishable**, and neither are the gaps
  between routers and always-120b. **No claim about routing quality should be made from this run.**
- The "cheapest setting that matches always-strongest" line in `summary.md` is chosen after looking
  at test results, among 12 candidate settings. That is selection on the test set, so treat it as a
  lead for a bigger run, not a result.
- The learned router was trained on only 15 examples (labels from `lfm-small` on the train split).
- **Costs use placeholder prices** (`prices_verified: false`). Relative cost between models is
  therefore not meaningful yet. Reasoning models also bill hidden reasoning tokens, which the
  placeholder prices do not reflect.
- The generated tasks are easy for these models: even the smallest got 12/15. A routing benchmark
  needs tasks where cheap models fail often enough to see a difference. Next: harder generators and
  more tasks.

**Operational findings**

- `gemini/flash` (gemini-flash-latest) failed all 15 requests that day: 7 read timeouts, 6 "high demand"
  server errors and 2 quota errors. That is an upstream capacity problem, so it was left out of the
  live config.
- gpt-oss models and some free OpenRouter models spend tokens on reasoning, so a small `max_tokens`
  returns an empty answer. Use 512 or more.
- The Groq models listed in public docs (llama-3.1-8b-instant, llama-3.3-70b-versatile) were not
  available to this free account; the model list differs per account.
- OpenRouter free models were limited to about 50 requests a day, which caps how large a run can be
  in one day. The response cache makes a run resumable across days.

**To get a result worth quoting:** more tasks per level (60 or more), harder tasks, a verified price
list, and a held-out test split decided before looking at any results.
