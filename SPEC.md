# ToolBudget: design specification

**Version 0.1, August 2026**

## The gap

Agent benchmarks report whether the agent got the right answer. Almost none report what the answer cost.

This matters more than it sounds. Two agents at 85 percent accuracy can differ by an order of magnitude in tokens, tool calls, and wall-clock. A practitioner choosing between them learns nothing from an accuracy leaderboard. Worse, the accuracy framing quietly assumes one attempt per task, which is not how anyone deploys these systems.

## The central claim

**Cost per success beats cost per attempt, and it reorders leaderboards.**

For independent retries, expected attempts to a first success is 1/p, so expected spend is `cost_per_attempt / p`.

Take a concrete case. Model A succeeds 60 percent of the time at $0.010 per attempt. Model B succeeds 90 percent of the time at $0.050. On accuracy, B wins by a wide margin. On expected spend to a solved task:

| | success rate | cost/attempt | expected cost to first success |
|---|---|---|---|
| Model A | 60% | $0.010 | $0.0167 |
| Model B | 90% | $0.050 | $0.0556 |

A is three times cheaper per solved task. Whether that trade is acceptable depends on whether retries are possible and whether wrong answers are detectable, both of which the benchmark is designed to let you reason about explicitly rather than assume away.

The honest caveat, stated up front: retrying only helps when failures are *recognisable*. An agent that returns a confidently wrong answer cannot be retried into correctness. ToolBudget therefore reports success rate, cost per success, and expected cost to first success side by side, and never collapses them into a single ranking.

## What is measured

Per task:

| Metric | Definition |
|---|---|
| `success` | Programmatic checker against a known answer |
| `n_calls` | Tool invocations made, including failed ones |
| `efficiency_ratio` | `n_calls / minimal_calls`. 1.0 is optimal |
| `redundant_calls` | Repeat invocations with identical name and arguments |
| `failed_calls` | Invocations that raised or returned an error |
| `prompt_tokens`, `completion_tokens` | Reported by the model adapter |
| `latency_s` | Wall clock |

Aggregated:

| Metric | Why it is here |
|---|---|
| `success_rate` | The conventional number, kept for comparability |
| `cost_per_success` | Total spend divided by tasks solved. The headline |
| `expected_cost_to_first_success` | `cost_per_attempt / p`. Differs from the above when failures cost more or less than successes, which they usually do |
| `median_efficiency_ratio` | Over successes only. Efficiency on a failed task is meaningless |
| `redundancy_rate` | Fraction of all calls that were exact repeats. A clean waste signal |
| `tokens_per_success` | Provider-independent cost proxy |
| Pareto frontier | Agents not dominated on both accuracy and cost per success |

## The minimal path

Every task ships with a verified minimal tool-call sequence. It is the denominator of the efficiency ratio, so it has to be right.

It is guaranteed by construction rather than by assertion. Tasks are generated from the world, and each carries a declarative `derivation`: a recipe for computing the answer from the results of the minimal path. `validate.py` replays the path and applies the derivation, then checks the result equals the stored answer. A task whose path is insufficient fails validation and does not ship.

Where several equally short paths exist, the recorded one is an arbitrary representative and `minimal_calls` is the length they share.

## Environment

A fictional research-funding registry: 12 institutions, 60 researchers, 140 grants, plus a collaboration graph. Generated from a fixed seed, so every run sees byte-identical data. Nothing scraped, nothing real, no personal data.

Seven tools: `search_researchers`, `get_researcher`, `get_institution`, `search_grants`, `get_grant`, `list_collaborators`, `sum_values`.

Three properties were designed in deliberately:

- **Name collisions.** Two pairs of researchers share a full name, so `search_researchers` can return more than one id. Agents that take the first result fail the disambiguation family.
- **Empty results.** Roughly a fifth of researchers hold no grants. An empty list is a correct answer, not an error, which is what the dead-end family tests.
- **Optional arithmetic.** `sum_values` exists so that offloading arithmetic to a tool costs a round trip while doing it in context costs correctness. Which an agent chooses is an efficiency decision worth observing.

The environment is pure, in-process, and free. That is a requirement, not a convenience: a benchmark whose environment is itself slow, costly, or flaky would contaminate the very measurement it exists to make.

## Task tiers

| Tier | Minimal calls | Purpose |
|---|---|---|
| L1 | 1 | Per-call overhead floor |
| L2 | 2 to 3 | Simple chaining |
| L3 | 3 to 6 | Aggregation, disambiguation, dead-end recovery |
| L4 | 6 to 11 | Fan-out over a collaboration graph |

Seed set: 67 tasks across 11 families. Distribution is deliberately weighted toward L3, where architectural differences show up most clearly. L1 exists mainly to expose planning overhead: a plan-then-execute agent should look *worse* here, and if it does not, the planning step is not doing anything.

## Families

| Family | n | Minimal calls | What it isolates |
|---|---|---|---|
| `institution_lookup` | 6 | 1 | Baseline overhead |
| `researcher_field` | 6 | 2 | Basic two-hop |
| `affiliation` | 6 | 3 | Does the agent resolve an id or stop at it |
| `grant_count` | 8 | 2 | Counting from a list without fetching each item |
| `grant_total` | 6 | 5 | Aggregation, in-context versus tool arithmetic |
| `disambiguation` | 9 | 3 to 4 | Handling multiple search hits |
| `dead_end_recovery` | 5 | 5 to 6 | Empty result as signal, not failure |
| `largest_grant` | 5 | 5 | Argmax over fetched records |
| `same_institution` | 5 | 4 | Two independent chains, parallelisable |
| `peer_count` | 6 | 3 | Reusing a filter already in hand |
| `collaborator_richest` | 5 | 6 to 11 | Fan-out, longest paths |

## Architectures worth comparing

The benchmark is agent-agnostic, but these four make the point:

1. **ReAct.** Single tool-use loop. The baseline.
2. **Plan-then-execute.** More prompt tokens up front, usually fewer calls. Expected to lose at L1 and win at L3 and L4.
3. **Retry-wrapped cheap model.** N independent attempts at a weak model. The economics case.
4. **Expensive model, single attempt.** The default choice most teams make without measuring.

## Known limitations

- **Synthetic environment.** Tool latency and failure modes are absent by design. That is a separate benchmark and arguably a more interesting one.
- **Single domain.** Generalisation across tool surfaces is untested at v0.
- **Retry assumes independence.** Real retries share a cache and correlate. The 1/p figure is an upper bound on the benefit.
- **Prompt caching not modelled.** Providers that cache prompt prefixes will look worse than they are in production. Adapters should report cached and uncached prompt tokens separately once the metric stabilises.
- **No verifier.** Retry only helps when a wrong answer is recognisable. The `RetryAgent` reference implementation takes an optional verifier so both regimes can be reported.
- **Prices are not shipped.** Vendor pricing changes often and a benchmark carrying stale prices produces confidently wrong economics. `Price` is supplied by the caller.

## Roadmap

- v0.1 environment, 67 seed tasks, harness, reference agents (this release)
- v0.2 baseline results across several models and all four architectures
- v0.3 scale to roughly 400 tasks, add a second tool domain
- v0.4 tool latency and failure injection, so efficiency can be measured under degradation

## Citation

To be added on first release.
