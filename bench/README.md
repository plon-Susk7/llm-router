# Benchmarks

Three experiments, each with baselines. Only report numbers you measured, and keep the scripts
and the seed with them.

| Script | Question | Baselines | Needs keys |
| --- | --- | --- | --- |
| `run_routing.py` | How much cheaper is routing than always using the strongest model, and what does it cost in accuracy? | always strongest, always cheapest, heuristic sweep, learned sweep, per-model, oracle | live runs only |
| `run_failover.py` | How many requests still succeed when providers fail? | no failover, plain retry on one provider | never (mock providers) |
| `run_memory.py` | Does compressed context keep facts the user stated earlier? | full history, newest-turns truncation | live runs only |

## Simulated runs (no network)

```powershell
python -m bench.run_routing --sim --n-per-level 40 --per-model
python -m bench.run_memory --sim
python -m bench.run_failover --requests 1000
```

`--sim` uses `bench/sim_config.yaml`: a mock provider with invented per-model skills. Output says
**SIMULATED**. These runs prove the harness and the code paths work. They are not evidence about
real models. The failover benchmark is always fault-injected: it measures the failover logic, and
its provider calls are fake.

## Live runs on free tiers

1. Put keys in `.env` and set real prices in `config.yaml` (`prices_verified: true`).
2. Cap the quota you will spend. Free tiers are small: OpenRouter's free models allowed 50
   requests a day without purchased credits when this was checked, and other limits are not all
   published. Check your own dashboards.

```powershell
python -m bench.run_routing --config config.yaml --n-per-level 10 --max-requests 40 --min-interval 3
python -m bench.run_memory --config config.yaml --model groq/llama-3.1-8b-instant --style natural --convos 4 --max-requests 60
```

- Every live response is cached in `bench/cache/responses.db`, keyed by model, messages and
  parameters. Rerunning costs nothing for cached calls, so a run can be spread over several days.
- `--max-requests` caps uncached calls. When it is reached the script writes a **PARTIAL RUN**
  summary and stops; rerun the same command later to continue.
- `--min-interval` paces live calls to stay under per-minute limits.

## Reading the output

- **Accuracy** is graded by programmatic checks on generated tasks (no LLM judge), with a 95%
  Wilson interval. Gaps smaller than the interval are not evidence of a difference.
- **Cost** is list-price cost: published per-token prices times tokens. It is only meaningful when
  `prices_verified: true`, and the summary warns when it is not.
- **Tasks are synthetic** (arithmetic, string manipulation, short deduction) with difficulty set by
  construction. They are a proxy for how hard a prompt looks. Say so when you report results, and
  prefer adding a real dataset (for example the data behind RouterBench) before making claims about
  production traffic.
- **The learned router is trained and tested on different tasks.** Labels come from the cheapest
  model on the train split only; every strategy is compared on the held-out test split.
- **Memory styles.** `recall` facts ("My favorite color is teal.") are pinned by the builder.
  `natural` facts are ordinary sentences the builder must recover by retrieval or summary, which is
  the harder and more realistic case. Use `natural` for live runs.
