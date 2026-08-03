"""Metrics for ToolBudget.

The headline number is cost per success, not cost per attempt. Reporting cost
per attempt flatters expensive models: if a task can be retried, a model that
succeeds 60 percent of the time at one cent per attempt is cheaper per solved
task than one that succeeds 90 percent of the time at five cents.

For independent retries the expected number of attempts to a first success is
1/p, so expected spend to first success is cost_per_attempt / p. That single
transformation reorders most model leaderboards, and it is the argument this
benchmark exists to make.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class Price:
    """USD per million tokens. Supply current numbers yourself.

    Deliberately not hard-coded with real vendor prices: they change often, and a
    benchmark that ships stale prices produces confidently wrong economics.
    """
    prompt_per_mtok: float
    completion_per_mtok: float

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.prompt_per_mtok
                + completion_tokens * self.completion_per_mtok) / 1_000_000


@dataclass
class TaskRun:
    task_id: str
    tier: str
    family: str
    success: bool
    n_calls: int
    minimal_calls: int
    redundant_calls: int
    failed_calls: int
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    answer: Any = None
    expected: Any = None
    error: str | None = None

    @property
    def efficiency_ratio(self) -> float:
        """Calls made divided by calls required. 1.0 is optimal, lower is impossible."""
        return self.n_calls / self.minimal_calls if self.minimal_calls else float("nan")

    @property
    def overshoot(self) -> int:
        return max(0, self.n_calls - self.minimal_calls)


@dataclass
class Report:
    agent: str
    runs: list[TaskRun] = field(default_factory=list)
    price: Price | None = None

    # ------------------------------------------------------------- aggregates

    @property
    def n(self) -> int:
        return len(self.runs)

    @property
    def successes(self) -> list[TaskRun]:
        return [r for r in self.runs if r.success]

    @property
    def success_rate(self) -> float:
        return len(self.successes) / self.n if self.n else 0.0

    def total_cost(self) -> float:
        if self.price is None:
            return float("nan")
        return sum(self.price.cost(r.prompt_tokens, r.completion_tokens) for r in self.runs)

    def cost_per_attempt(self) -> float:
        return self.total_cost() / self.n if self.n else float("nan")

    def cost_per_success(self) -> float:
        """Total spend divided by tasks actually solved. The headline metric."""
        s = len(self.successes)
        return self.total_cost() / s if s else float("inf")

    def expected_cost_to_first_success(self) -> float:
        """cost_per_attempt / p, assuming independent retries.

        Differs from cost_per_success whenever failures are cheaper or dearer
        than successes, which they usually are: failures often burn more tokens
        flailing, or fewer because the agent gave up early.
        """
        p = self.success_rate
        return self.cost_per_attempt() / p if p > 0 else float("inf")

    def median_efficiency(self) -> float:
        """Median over successes only. Efficiency on a failed task is meaningless."""
        vals = [r.efficiency_ratio for r in self.successes]
        return statistics.median(vals) if vals else float("nan")

    def redundancy_rate(self) -> float:
        total = sum(r.n_calls for r in self.runs)
        return sum(r.redundant_calls for r in self.runs) / total if total else 0.0

    def tokens_per_success(self) -> float:
        s = len(self.successes)
        if not s:
            return float("inf")
        return sum(r.prompt_tokens + r.completion_tokens for r in self.runs) / s

    def by_tier(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for tier in sorted({r.tier for r in self.runs}):
            rs = [r for r in self.runs if r.tier == tier]
            ok = [r for r in rs if r.success]
            out[tier] = {
                "n": len(rs),
                "success_rate": len(ok) / len(rs),
                "median_efficiency": statistics.median(
                    [r.efficiency_ratio for r in ok]) if ok else float("nan"),
            }
        return out

    def summary(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "tasks": self.n,
            "success_rate": round(self.success_rate, 4),
            "median_efficiency_ratio": round(self.median_efficiency(), 3),
            "redundancy_rate": round(self.redundancy_rate(), 4),
            "total_calls": sum(r.n_calls for r in self.runs),
            "failed_calls": sum(r.failed_calls for r in self.runs),
            "tokens_per_success": round(self.tokens_per_success(), 1),
            "cost_per_attempt_usd": self.cost_per_attempt(),
            "cost_per_success_usd": self.cost_per_success(),
            "expected_cost_to_first_success_usd": self.expected_cost_to_first_success(),
            "by_tier": self.by_tier(),
        }


def pareto_frontier(reports: list[Report]) -> list[str]:
    """Agents not dominated on both success rate and cost per success.

    An agent is dominated when another is at least as accurate and no more
    expensive per solved task. The survivors are the only defensible choices;
    everything else is strictly worse on both axes.
    """
    pts = [(r.agent, r.success_rate, r.cost_per_success()) for r in reports]
    keep = []
    for name, acc, cost in pts:
        dominated = any(
            other_acc >= acc and other_cost <= cost and (other_acc, other_cost) != (acc, cost)
            for other, other_acc, other_cost in pts if other != name
        )
        if not dominated:
            keep.append(name)
    return keep
