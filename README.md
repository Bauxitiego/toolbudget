---
license: apache-2.0
task_categories:
  - question-answering
language:
  - en
tags:
  - agents
  - tool-use
  - benchmark
  - evaluation
  - llm-agents
  - efficiency
pretty_name: "ToolBudget: Cost-Aware Agent Benchmark"
size_categories:
  - n<1K
configs:
  - config_name: default
    data_files:
      - split: seed
        path: data/tasks_hf.jsonl
---

# ToolBudget

**A tool-use benchmark that measures what the answer cost, not just whether it was right.**

Version 0.1, seed release. 67 tasks, a deterministic environment, and a model-agnostic harness.

## Why this exists

Agent benchmarks report accuracy. Almost none report spend. Two agents at 85 percent accuracy can differ by an order of magnitude in tokens, tool calls, and latency, and an accuracy leaderboard tells you nothing about which to deploy.

The accuracy framing also assumes one attempt per task, which is not how anyone runs these systems in production.

## The central claim

**Cost per success beats cost per attempt, and it reorders leaderboards.**

For independent retries, expected attempts to a first success is 1/p, so expected spend is `cost_per_attempt / p`.

| | success rate | cost/attempt | expected cost to first success |
|---|---|---|---|
| Model A | 60% | $0.010 | **$0.0167** |
| Model B | 90% | $0.050 | $0.0556 |

On accuracy B wins comfortably. Per solved task, A is three times cheaper.

The honest caveat, stated up front: retrying only helps when failures are *recognisable*. An agent returning a confidently wrong answer cannot be retried into correctness. ToolBudget therefore reports success rate, cost per success, and expected cost to first success side by side, and never collapses them into one ranking.

## What is measured

Per task: success, tool calls made, **efficiency ratio** (calls divided by the known minimal path), redundant calls, failed calls, prompt and completion tokens, wall clock.

Aggregated: success rate, cost per success, expected cost to first success, median efficiency ratio, redundancy rate, tokens per success, and the Pareto frontier over accuracy and cost.

## The minimal path

Every task ships with a verified minimal tool-call sequence, which is the denominator of the efficiency ratio.

It is correct by construction, not by assertion. Tasks are generated from the environment, and each carries a declarative `derivation`: a recipe for computing the answer from the results of the minimal path. The validator replays the path, applies the derivation, and checks the result equals the stored answer. A task whose path is insufficient fails validation and does not ship.

All 67 tasks pass.

## Environment

A fictional research-funding registry: 12 institutions, 60 researchers, 140 grants, and a collaboration graph. Generated from a fixed seed, so every run sees byte-identical data. Nothing scraped, nothing real, no personal data.

Seven tools: `search_researchers`, `get_researcher`, `get_institution`, `search_grants`, `get_grant`, `list_collaborators`, `sum_values`.

Three properties were designed in on purpose:

- **Name collisions.** Two pairs of researchers share a full name, so search can return more than one id. Agents that grab the first result fail the disambiguation family.
- **Empty results.** Roughly a fifth of researchers hold no grants. An empty list is a correct answer, not an error.
- **Optional arithmetic.** `sum_values` exists so offloading arithmetic costs a round trip while doing it in context costs correctness. Which an agent picks is an efficiency decision worth observing.

The environment is pure, in-process, and free. That is a requirement rather than a convenience: a benchmark whose environment is itself slow or costly would contaminate the measurement it exists to make.

## Composition

| Tier | Minimal calls | n | Purpose |
|---|---|---|---|
| L1 | 1 | 6 | Per-call overhead floor |
| L2 | 2 to 3 | 20 | Simple chaining |
| L3 | 3 to 6 | 36 | Aggregation, disambiguation, dead-end recovery |
| L4 | 6 to 11 | 5 | Fan-out over the collaboration graph |

| Family | n | Minimal calls | What it isolates |
|---|---|---|---|
| `institution_lookup` | 6 | 1 | Baseline overhead |
| `researcher_field` | 6 | 2 | Basic two-hop |
| `affiliation` | 6 | 3 | Resolving an id versus stopping at it |
| `grant_count` | 8 | 2 | Counting a list without fetching each item |
| `grant_total` | 6 | 5 | Aggregation, in-context versus tool arithmetic |
| `disambiguation` | 9 | 3 to 4 | Multiple search hits |
| `dead_end_recovery` | 5 | 5 to 6 | Empty result as signal, not failure |
| `largest_grant` | 5 | 5 | Argmax over fetched records |
| `same_institution` | 5 | 4 | Two independent, parallelisable chains |
| `peer_count` | 6 | 3 | Reusing a filter already in hand |
| `collaborator_richest` | 5 | 6 to 11 | Fan-out, longest paths |

L1 exists mainly to expose planning overhead. A plan-then-execute agent should look *worse* here, and if it does not, the planning step is not doing anything.

## Fields

| Field | Description |
|---|---|
| `task_id` | Stable identifier |
| `tier` | L1 to L4 |
| `family` | One of the 11 families above |
| `prompt` | The question given to the agent |
| `answer` | Ground truth |
| `checker` | `exact_str`, `numeric`, or `set_equal` |
| `minimal_path` | Verified optimal tool-call sequence (JSON string in the HF export) |
| `minimal_calls` | Length of that path, the efficiency denominator |
| `required_tools` | Distinct tools the minimal path uses |
| `derivation` | Declarative recipe proving the path suffices (JSON string in the HF export) |
| `notes` | Why the task is in the set |

`data/tasks.jsonl` keeps the structured form. `data/tasks_hf.jsonl` flattens two columns to JSON strings so `datasets` loads it without an explicit features block.

## Usage

```bash
git clone https://github.com/Bauxitiego/toolbudget && cd toolbudget
python -m toolbudget.build_tasks   # regenerate world and tasks
python -m toolbudget.validate      # prove every minimal path suffices
python -m toolbudget.harness       # run the reference agents, no API key needed
```

Plug in a model:

```python
from toolbudget.harness import evaluate, load_tasks
from toolbudget.metrics import Price
from examples.react_agent import ReActAgent

tasks  = load_tasks()
price  = Price(prompt_per_mtok=..., completion_per_mtok=...)   # your current prices
report = evaluate(ReActAgent(my_chat_fn), tasks, price=price)
print(report.summary())
```

`my_chat_fn(messages, tools)` returns `{"content", "tool_calls", "prompt_tokens", "completion_tokens"}`. No vendor SDK is imported anywhere in the package, so adding a provider is about twenty lines.

## Reference agents

`oracle` replays each minimal path: 100 percent success, efficiency 1.00x, 241 calls across 67 tasks. It is the cost floor, not a realistic agent.

`oracle+redundant` re-reads every record once before answering: same 100 percent success, efficiency 2.00x, 482 calls, 50 percent redundancy. It models an agent that loses track of what it already fetched, which is exactly the failure accuracy-only benchmarks are blind to.

## Limitations

- Synthetic environment. Tool latency and failures are absent by design; that is a separate benchmark.
- Single domain. Generalisation across tool surfaces is untested at v0.1.
- Retry independence is assumed. Real retries correlate, so 1/p is an upper bound on the benefit.
- Prompt caching is not modelled. Providers that cache prefixes will look worse than they are in production.
- No verifier. Retry only helps when a wrong answer is recognisable; the reference `RetryAgent` takes an optional verifier so both regimes can be reported.
- **Prices are not shipped.** Vendor pricing moves, and a benchmark carrying stale prices produces confidently wrong economics. You supply `Price`.

## Roadmap

- **v0.1** environment, 67 seed tasks, harness, reference agents (this release)
- **v0.2** baseline results across several models and four architectures
- **v0.3** roughly 400 tasks, second tool domain
- **v0.4** latency and failure injection, so efficiency can be measured under degradation

See `SPEC.md` for the full design rationale.

## License

Apache 2.0. The environment is synthetic and contains no real or personal data.

## Citation

```bibtex
@misc{toolbudget2026,
  title  = {ToolBudget: A Cost-Aware Benchmark for Tool-Using Agents},
  author = {Martínez-Valencia, Diego F.},
  year   = {2026},
  url    = {https://huggingface.co/datasets/Bauxitiego/toolbudget},
  note   = {ORCID: 0009-0009-7329-9377}
}
```
