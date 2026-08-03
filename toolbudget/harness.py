"""Runner for ToolBudget.

Model-agnostic by design. An agent is anything with a `name` and a `solve`
method; the harness hands it the task prompt, the tool schemas, and a session
object, then measures what it did. No vendor SDK is imported anywhere in this
package, so nobody needs an API key to run the reference agents or to check that
the benchmark itself behaves.

    python -m toolbudget.harness            # runs the reference agents
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .metrics import Price, Report, TaskRun, pareto_frontier
from .tools import TOOL_SCHEMAS, ToolCall, ToolRegistry
from .validate import check_answer
from .world import build_world


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ToolSession:
    """What an agent is given to interact with the environment."""

    def __init__(self, registry: ToolRegistry, max_calls: int = 60):
        self._reg = registry
        self.max_calls = max_calls

    @property
    def schemas(self) -> list[dict[str, Any]]:
        return TOOL_SCHEMAS

    def call(self, name: str, args: dict[str, Any]) -> Any:
        """Invoke a tool. Returns the result, or an error dict the agent must handle."""
        if len(self._reg.log) >= self.max_calls:
            raise RuntimeError(f"call budget of {self.max_calls} exhausted")
        rec = self._reg.call(name, args)
        return rec.result if rec.ok else {"error": rec.error}

    @property
    def log(self) -> list[ToolCall]:
        return self._reg.log


class Agent(Protocol):
    name: str

    def solve(self, prompt: str, session: ToolSession) -> tuple[Any, Usage]:
        """Return the final answer and token usage for this task."""
        ...


# --------------------------------------------------------------------------
# Reference agents. These exist so the harness is testable without spending a
# cent, and so every real agent has a floor and a ceiling to be compared against.
# --------------------------------------------------------------------------

class OracleAgent:
    """Replays each task's minimal path. Efficiency ratio 1.0 by construction.

    This is the floor on cost, not a realistic agent: it is handed the answer
    path. Its value is as a denominator and as a check that the environment
    behaves identically under the harness and under the validator.
    """

    name = "oracle"

    def __init__(self, tasks: list[dict[str, Any]]):
        self._by_id = {t["task_id"]: t for t in tasks}
        self._current: str | None = None

    def bind(self, task_id: str) -> None:
        self._current = task_id

    def solve(self, prompt: str, session: ToolSession) -> tuple[Any, Usage]:
        from .validate import _apply

        task = self._by_id[self._current]
        results = [session.call(s["tool"], s["args"]) for s in task["minimal_path"]]
        return _apply(task["derivation"], results), Usage(0, 0)


class WastefulOracleAgent(OracleAgent):
    """The oracle, but it re-reads every record once more before answering.

    Models the common real failure of an agent that loses track of what it has
    already fetched. Same success rate as the oracle, roughly double the calls,
    which is exactly the pattern accuracy-only benchmarks are blind to.
    """

    name = "oracle+redundant"

    def solve(self, prompt: str, session: ToolSession) -> tuple[Any, Usage]:
        from .validate import _apply

        task = self._by_id[self._current]
        results = [session.call(s["tool"], s["args"]) for s in task["minimal_path"]]
        for s in task["minimal_path"]:
            session.call(s["tool"], s["args"])
        return _apply(task["derivation"], results), Usage(0, 0)


# --------------------------------------------------------------------------


def run_task(agent: Agent, task: dict[str, Any], max_calls: int = 60) -> TaskRun:
    reg = ToolRegistry(world=build_world())
    session = ToolSession(reg, max_calls=max_calls)
    if hasattr(agent, "bind"):
        agent.bind(task["task_id"])

    started = time.perf_counter()
    answer: Any = None
    err: str | None = None
    usage = Usage()
    try:
        answer, usage = agent.solve(task["prompt"], session)
    except Exception as exc:  # noqa: BLE001 - an agent blowing up is a data point
        err = f"{type(exc).__name__}: {exc}"
    latency = time.perf_counter() - started

    success = err is None and check_answer(task["answer"], answer, task["checker"])

    seen: set[str] = set()
    redundant = 0
    for rec in reg.log:
        sig = rec.signature()
        if sig in seen:
            redundant += 1
        seen.add(sig)

    return TaskRun(
        task_id=task["task_id"], tier=task["tier"], family=task["family"],
        success=success, n_calls=len(reg.log), minimal_calls=task["minimal_calls"],
        redundant_calls=redundant, failed_calls=sum(1 for r in reg.log if not r.ok),
        prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens,
        latency_s=latency, answer=answer, expected=task["answer"], error=err,
    )


def evaluate(agent: Agent, tasks: list[dict[str, Any]], price: Price | None = None,
             max_calls: int = 60) -> Report:
    report = Report(agent=agent.name, price=price)
    for task in tasks:
        report.runs.append(run_task(agent, task, max_calls=max_calls))
    return report


def load_tasks(path: str | Path | None = None) -> list[dict[str, Any]]:
    p = Path(path) if path else Path(__file__).resolve().parent.parent / "data" / "tasks.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def main() -> None:
    tasks = load_tasks()
    # Illustrative prices only. Replace with the numbers your vendor charges today.
    price = Price(prompt_per_mtok=3.0, completion_per_mtok=15.0)

    reports = []
    for agent in (OracleAgent(tasks), WastefulOracleAgent(tasks)):
        rep = evaluate(agent, tasks, price=price)
        reports.append(rep)
        s = rep.summary()
        print(f"\n{'=' * 64}\n{s['agent']}\n{'=' * 64}")
        print(f"  tasks                  {s['tasks']}")
        print(f"  success rate           {s['success_rate']:.1%}")
        print(f"  median efficiency      {s['median_efficiency_ratio']:.2f}x minimal")
        print(f"  total tool calls       {s['total_calls']}")
        print(f"  redundant call rate    {s['redundancy_rate']:.1%}")
        print(f"  failed tool calls      {s['failed_calls']}")
        print("  by tier:")
        for tier, v in s["by_tier"].items():
            print(f"    {tier}  n={int(v['n']):<3} success={v['success_rate']:.0%}  "
                  f"efficiency={v['median_efficiency']:.2f}x")

    print(f"\n{'=' * 64}")
    print("Pareto frontier (success rate vs cost per success):",
          ", ".join(pareto_frontier(reports)) or "none")
    print("Token counts are zero for reference agents, so cost columns are omitted.")
    print("Plug in a real model adapter to populate them. See examples/.")


if __name__ == "__main__":
    main()
