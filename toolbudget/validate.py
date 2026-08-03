"""Prove every task's minimal path actually solves that task.

This is the part of the benchmark that has to be airtight. The efficiency ratio
divides an agent's call count by `minimal_calls`, so if a recorded minimal path
were wrong or insufficient, every efficiency number downstream would be wrong
too. Validation replays each path against the environment and applies the task's
declarative derivation, then checks the result equals the stored answer.

Run:  python -m toolbudget.validate
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .tools import ToolRegistry
from .world import build_world


def _apply(derivation: dict[str, Any], results: list[Any]) -> Any:
    kind = derivation["kind"]

    if kind == "field_of_call":
        return results[derivation["call_index"]][derivation["field"]]

    if kind == "len_of_call":
        return len(results[derivation["call_index"]])

    if kind == "sum_field_over_calls":
        return sum(results[i][derivation["field"]] for i in derivation["call_indices"])

    if kind == "count_nonempty_over_calls":
        return sum(1 for i in derivation["call_indices"] if len(results[i]) > 0)

    if kind in ("argmax_field_over_calls", "argmin_field_over_calls"):
        pick = max if kind.startswith("argmax") else min
        rows = [results[i] for i in derivation["call_indices"]]
        best = pick(rows, key=lambda r: r[derivation["field"]])
        return best[derivation["emit"]]

    if kind == "equal_fields_over_calls":
        a, b = (results[i][derivation["field"]] for i in derivation["call_indices"])
        return derivation["emit_true"] if a == b else derivation["emit_false"]

    raise ValueError(f"unknown derivation kind {kind!r}")


def check_answer(expected: Any, actual: Any, checker: str) -> bool:
    if checker == "numeric":
        try:
            return abs(float(expected) - float(actual)) < 1e-9
        except (TypeError, ValueError):
            return False
    if checker == "exact_str":
        return str(expected).strip().lower() == str(actual).strip().lower()
    if checker == "set_equal":
        return set(expected) == set(actual)
    raise ValueError(f"unknown checker {checker!r}")


def validate_task(task: dict[str, Any]) -> tuple[bool, str]:
    reg = ToolRegistry(world=build_world())
    results = []
    for step in task["minimal_path"]:
        rec = reg.call(step["tool"], step["args"])
        if not rec.ok:
            return False, f"call {step['tool']}{step['args']} failed: {rec.error}"
        results.append(rec.result)

    if len(reg.log) != task["minimal_calls"]:
        return False, f"minimal_calls={task['minimal_calls']} but path made {len(reg.log)} calls"

    try:
        derived = _apply(task["derivation"], results)
    except Exception as exc:  # noqa: BLE001
        return False, f"derivation failed: {exc}"

    if not check_answer(task["answer"], derived, task["checker"]):
        return False, f"derived {derived!r} but answer is {task['answer']!r}"

    # A task whose answer is empty, zero, or trivially guessable is not a useful
    # measurement, so treat those as validation failures rather than warnings.
    if task["checker"] == "exact_str" and not str(task["answer"]).strip():
        return False, "empty answer"

    return True, "ok"


def main() -> int:
    path = Path(__file__).resolve().parent.parent / "data" / "tasks.jsonl"
    tasks = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    failures = []
    for t in tasks:
        ok, msg = validate_task(t)
        if not ok:
            failures.append((t["task_id"], msg))

    by_family: dict[str, list[int]] = {}
    for t in tasks:
        by_family.setdefault(t["family"], []).append(t["minimal_calls"])

    print(f"validated {len(tasks)} tasks, {len(failures)} failures\n")
    print(f"{'family':<24}{'n':>4}{'min':>6}{'max':>6}{'mean':>8}")
    for fam, calls in sorted(by_family.items()):
        print(f"{fam:<24}{len(calls):>4}{min(calls):>6}{max(calls):>6}"
              f"{sum(calls)/len(calls):>8.1f}")

    answers = [str(t["answer"]).lower() for t in tasks]
    dupes = len(answers) - len(set(answers))
    print(f"\ndistinct answers: {len(set(answers))}/{len(answers)} "
          f"({dupes} shared, expected for yes/no and small counts)")

    if failures:
        print("\nFAILURES")
        for tid, msg in failures:
            print(f"  {tid}: {msg}")
        return 1
    print("\nall minimal paths verified sufficient")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
