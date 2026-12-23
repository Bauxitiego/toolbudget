# ToolBudget: design

Version 0.1, August 2026

## Purpose

Benchmarks for agents usually report the proportion of correct answers. ToolBudget also measures the cost of obtaining them, in tool calls, tokens and time. The purpose is to compare
agents that have a similar accuracy but a different cost.

## Cost of a solved task

If the attempts are independent and the success rate is p, the expected number of attempts until the first success is 1/p. The expected cost is `cost_per_attempt / p`. The following
example uses invented values:

| | Success rate | Cost per attempt | Expected cost to first success |
|---|---|---|---|
| Model A | 60% | $0.010 | $0.0167 |
| Model B | 90% | $0.050 | $0.0556 |

Model B has a higher accuracy, and the expected cost of model A is about three times lower. This is only useful when a wrong answer can be detected, because otherwise the task is not tried
again. For this reason, the success rate and the costs are reported separately and are not combined into one score.

## Measures

For each task:

| Measure | Definition |
|---|---|
| `success` | Result of comparing the answer with the known one |
| `n_calls` | Number of tool calls, including the failed ones |
| `efficiency_ratio` | `n_calls / minimal_calls`. The best value is 1.0 |
| `redundant_calls` | Calls repeated with the same name and arguments |
| `failed_calls` | Calls that returned an error |
| `prompt_tokens`, `completion_tokens` | Tokens reported by the model adapter |
| `latency_s` | Total time |

For the complete set:

| Measure | Definition |
|---|---|
| `success_rate` | Proportion of solved tasks |
| `cost_per_success` | Total cost divided by the number of solved tasks |
| `expected_cost_to_first_success` | `cost_per_attempt / p` |
| `median_efficiency_ratio` | Median of the efficiency ratio over the solved tasks |
| `redundancy_rate` | Proportion of calls that are exact repetitions |
| `tokens_per_success` | Tokens for each solved task, which do not depend on the prices of the provider |
| Pareto frontier | Agents for which no other agent is better in both accuracy and cost per success |

## Minimal path

Each task includes a sequence of tool calls with the minimum length. This length is used to calculate the efficiency ratio, so it has to be correct.

The tasks are generated from the data of the environment. Each one includes a `derivation`, which describes how to calculate the answer from the results of the calls. The script
`validate.py` executes the sequence, applies the derivation and compares the result with the stored answer. This verifies that the sequence is sufficient. When several sequences have the
same minimum length, only one of them is stored.

## Environment

The environment is a fictional registry of research funding, with 12 institutions, 60 researchers, 140 grants and a graph of collaborations. It is generated from a fixed seed, and it does
not contain real or personal data.

There are seven tools: `search_researchers`, `get_researcher`, `get_institution`, `search_grants`, `get_grant`, `list_collaborators` and `sum_values`.

Three characteristics were included to test specific behaviours:

- **Repeated names.** Two pairs of researchers have the same name, and `search_researchers` can return more than one identifier. An agent that always uses the first one fails some tasks.
- **Empty results.** About a fifth of the researchers have no grants. In this case an empty list is the correct result.
- **Optional arithmetic.** The agent can add numbers with `sum_values`, which needs one more call, or do it without a tool, which can produce errors.

The environment runs in the same process as the harness. A slow or unstable environment would affect the measures of time and cost.

## Tasks

| Tier | Minimal calls | Purpose |
|---|---|---|
| L1 | 1 | Overhead of a single call |
| L2 | 2 to 3 | Simple sequences |
| L3 | 3 to 6 | Aggregation, repeated names and empty results |
| L4 | 6 to 11 | Search over the graph of collaborations |

There are 67 tasks in 11 families. More than half of them are in tier L3, where larger differences between agents are expected. An agent that plans before acting is expected to have a higher
cost in tier L1, where a plan is not necessary.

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

## Agents to compare

1. **ReAct.** One loop where the model selects a tool in each step. This is the baseline.
2. **Plan and execute.** The model writes a plan first. It uses more tokens at the beginning, and it is expected to need fewer calls in tiers L3 and L4.
3. **Low-cost model with several attempts.**
4. **High-cost model with one attempt.**

These comparisons have not been made yet.

## Limitations

- The environment is synthetic. The latency and the failures of real tools are not included.
- There is only one domain.
- The calculation with 1/p assumes independent attempts. In practice the errors are correlated, and the real cost can be higher.
- Prompt caching is not modelled, so the cost of providers that use it is overestimated.
- There is no verifier of the answers. `RetryAgent` accepts one as an option.
- The prices of the models change often and are not included. The user gives them with `Price`.

## Future versions

- 0.2: results for several models and the four types of agent
- 0.3: about 400 tasks and a second domain
- 0.4: simulation of latency and failures
