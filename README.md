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

ToolBudget is a benchmark for agents that use tools. It measures how much an agent spends to solve a
task, together with the accuracy of its answers. This is version 0.1. It contains 67 tasks, a
simulated environment and an evaluation harness that can be used with any model.

## Motivation

Benchmarks for agents usually report accuracy. However, two agents with the same accuracy can use very
different amounts of tokens, tool calls and time. If an agent can try a task again after a failure, the
expected number of attempts until the first success is 1/p, where p is the success rate and the attempts
are independent. The expected cost is therefore the cost of one attempt divided by p.

The following example uses invented values:

| | Success rate | Cost per attempt | Expected cost to first success |
|---|---|---|---|
| Model A | 60% | $0.010 | $0.0167 |
| Model B | 90% | $0.050 | $0.0556 |

Model B is more accurate, but the expected cost of model A for each solved task is about three times
lower. This calculation is only valid when a wrong answer can be detected. For this reason, ToolBudget
reports the success rate and the costs separately and does not combine them into one score.

## Measures

For each task, the harness records whether the answer is correct, the number of tool calls, the redundant
and failed calls, the tokens and the time. The efficiency ratio is the number of calls divided by the
minimum number of calls needed.

For the complete set, it reports the success rate, the cost per success, the expected cost to first
success, the median efficiency ratio, the proportion of redundant calls, the tokens per success and the
Pareto frontier of accuracy and cost.

Each task includes a minimal sequence of tool calls and the steps to calculate the answer from their
results. A validator runs the sequence, applies the steps and compares the result with the stored
answer. The 67 tasks pass this validation.

## Environment

The environment is a fictional registry of research funding with 12 institutions, 60 researchers, 140
grants and a graph of collaborations. It is generated from a fixed seed and contains no real or personal
data. The tools are `search_researchers`, `get_researcher`, `get_institution`, `search_grants`,
`get_grant`, `list_collaborators` and `sum_values`.

Three characteristics were included in order to test specific behaviours. First, two pairs of researchers
have the same full name, and a search can return more than one identifier. Also, about a fifth of the
researchers have no grants, and an empty list is a correct result for them. Finally, `sum_values` allows
the agent to add numbers with a tool call instead of doing the arithmetic itself.

The environment runs in the same process as the harness and has no cost.

## Tasks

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
| `affiliation` | 6 | 3 | Resolving an identifier |
| `grant_count` | 8 | 2 | Counting a list without fetching each item |
| `grant_total` | 6 | 5 | Aggregation, in context or with a tool |
| `disambiguation` | 9 | 3 to 4 | Multiple search hits |
| `dead_end_recovery` | 5 | 5 to 6 | Continuing after an empty result |
| `largest_grant` | 5 | 5 | Argmax over fetched records |
| `same_institution` | 5 | 4 | Two independent, parallelisable chains |
| `peer_count` | 6 | 3 | Reusing a filter already in hand |
| `collaborator_richest` | 5 | 6 to 11 | Fan-out, longest paths |

The L1 tasks need one call. They measure the overhead of agents that plan before acting.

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
| `derivation` | Steps to calculate the answer from the results of the path (JSON string in the HF export) |
| `notes` | Why the task is in the set |

`data/tasks.jsonl` keeps the nested structure. In `data/tasks_hf.jsonl`, two columns are stored as JSON
strings to load the file directly with `datasets`.

## Usage

```bash
git clone https://github.com/Bauxitiego/toolbudget && cd toolbudget
python -m toolbudget.build_tasks   # regenerate world and tasks
python -m toolbudget.validate      # check every minimal path
python -m toolbudget.harness       # run the reference agents, no API key needed
```

To evaluate a model:

```python
from toolbudget.harness import evaluate, load_tasks
from toolbudget.metrics import Price
from examples.react_agent import ReActAgent

tasks  = load_tasks()
price  = Price(prompt_per_mtok=..., completion_per_mtok=...)   # your current prices
report = evaluate(ReActAgent(my_chat_fn), tasks, price=price)
print(report.summary())
```

`my_chat_fn(messages, tools)` returns `{"content", "tool_calls", "prompt_tokens", "completion_tokens"}`.
The package does not import the SDK of any provider.

## Reference agents

| Agent | Success | Calls | Efficiency ratio | Redundant calls |
|---|---|---|---|---|
| `oracle` | 100% | 241 | 1.00 | 0% |
| `oracle+redundant` | 100% | 482 | 2.00 | 50% |

`oracle` executes the minimal path of each task and gives the lowest possible number of calls.
`oracle+redundant` reads every record twice. Both have the same accuracy, and the difference between them
is only visible in the cost measures.

## Limitations

- No language model has been evaluated yet. The results above come from the reference agents.
- The environment is synthetic and covers one domain. Tool latency and tool failures are not simulated.
- The attempts are assumed to be independent. In practice the errors of a model are correlated, and the
  real cost can be higher than the one estimated with 1/p.
- Prompt caching is not modelled. The cost of providers that use it will be overestimated.
- The harness does not include a verifier for wrong answers. `RetryAgent` accepts one as an option.
- Prices change with time and are not included. They have to be given with `Price`.

## Future work

Version 0.2 will include results for several models. After that, the plan is to increase the set to about
400 tasks with a second domain, and to simulate latency and failures. The design is described in `SPEC.md`.

## License

Apache 2.0.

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
