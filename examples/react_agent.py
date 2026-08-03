"""Reference ReAct agent showing how to plug a real model into ToolBudget.

No vendor SDK is imported here. You supply `chat_fn`, a callable that takes
messages plus tool schemas and returns a reply, and this file adapts it to the
harness. That keeps the benchmark neutral: adding a provider means writing about
twenty lines, not patching the package.

The three architectures below are the ones the benchmark is most useful for
comparing, because they trade accuracy against spend in opposite directions:

  ReActAgent          one loop, tools available, stop when the model stops
  PlanThenExecute     force a plan first, then execute it without replanning
  RetryAgent          wrap a cheap agent in N independent retries

RetryAgent is the interesting one. If a cheap model at 60 percent success is run
twice, its effective success rate is 1 - 0.4^2 = 84 percent, often for less money
than one call to an expensive model at 90 percent. Cost per success is the metric
that makes that visible; accuracy alone hides it.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from toolbudget.harness import ToolSession, Usage

# chat_fn(messages, tools) -> {"content": str|None,
#                              "tool_calls": [{"name":..., "args":{...}}],
#                              "prompt_tokens": int, "completion_tokens": int}
ChatFn = Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]]

SYSTEM = (
    "You answer questions using the provided tools. Call tools only when you need "
    "information you do not already have. When you can answer, reply with the final "
    "answer alone: no explanation, no units, no restatement of the question. "
    "For numeric answers give digits only."
)


class ReActAgent:
    """Single tool-use loop. The baseline every other architecture is measured against."""

    def __init__(self, chat_fn: ChatFn, name: str = "react", max_steps: int = 20):
        self.chat_fn = chat_fn
        self.name = name
        self.max_steps = max_steps

    def solve(self, prompt: str, session: ToolSession) -> tuple[Any, Usage]:
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt}]
        usage = Usage()

        for _ in range(self.max_steps):
            reply = self.chat_fn(messages, session.schemas)
            usage.prompt_tokens += reply.get("prompt_tokens", 0)
            usage.completion_tokens += reply.get("completion_tokens", 0)

            calls = reply.get("tool_calls") or []
            if not calls:
                return (reply.get("content") or "").strip(), usage

            messages.append({"role": "assistant", "content": reply.get("content"),
                             "tool_calls": calls})
            for call in calls:
                result = session.call(call["name"], call["args"])
                messages.append({"role": "tool", "name": call["name"],
                                 "content": json.dumps(result)})

        return None, usage


class PlanThenExecuteAgent(ReActAgent):
    """Ask for a plan first, then execute without replanning.

    Usually spends more prompt tokens up front and fewer tool calls overall.
    Whether that trade is worth it is precisely what the benchmark measures, and
    the answer differs by tier: planning tends to pay off at L3 and L4 and to be
    pure overhead at L1.
    """

    def __init__(self, chat_fn: ChatFn, name: str = "plan-execute", max_steps: int = 20):
        super().__init__(chat_fn, name=name, max_steps=max_steps)

    def solve(self, prompt: str, session: ToolSession) -> tuple[Any, Usage]:
        usage = Usage()
        planning = [
            {"role": "system", "content":
                "List the minimum sequence of tool calls needed to answer the question. "
                "Do not call any tools yet. Be terse."},
            {"role": "user", "content": prompt},
        ]
        plan = self.chat_fn(planning, session.schemas)
        usage.prompt_tokens += plan.get("prompt_tokens", 0)
        usage.completion_tokens += plan.get("completion_tokens", 0)

        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": f"Plan:\n{plan.get('content', '')}"},
        ]
        for _ in range(self.max_steps):
            reply = self.chat_fn(messages, session.schemas)
            usage.prompt_tokens += reply.get("prompt_tokens", 0)
            usage.completion_tokens += reply.get("completion_tokens", 0)
            calls = reply.get("tool_calls") or []
            if not calls:
                return (reply.get("content") or "").strip(), usage
            messages.append({"role": "assistant", "content": reply.get("content"),
                             "tool_calls": calls})
            for call in calls:
                messages.append({"role": "tool", "name": call["name"],
                                 "content": json.dumps(session.call(call["name"], call["args"]))})
        return None, usage


class RetryAgent:
    """Run an inner agent up to `attempts` times, keeping the first non-empty answer.

    Note the honest limitation: without a verifier the agent cannot tell a wrong
    answer from a right one, so this only helps when failures are empty or throw
    rather than confidently wrong. Report both variants when you use it. Pass a
    `verifier` to model the case where cheap checking is available.
    """

    def __init__(self, inner, attempts: int = 3, verifier: Callable[[Any], bool] | None = None):
        self.inner = inner
        self.attempts = attempts
        self.verifier = verifier
        self.name = f"{inner.name}-retry{attempts}"

    def bind(self, task_id: str) -> None:
        if hasattr(self.inner, "bind"):
            self.inner.bind(task_id)

    def solve(self, prompt: str, session: ToolSession) -> tuple[Any, Usage]:
        total = Usage()
        last: Any = None
        for _ in range(self.attempts):
            answer, usage = self.inner.solve(prompt, session)
            total.prompt_tokens += usage.prompt_tokens
            total.completion_tokens += usage.completion_tokens
            last = answer
            if answer is None or answer == "":
                continue
            if self.verifier is None or self.verifier(answer):
                return answer, total
        return last, total


if __name__ == "__main__":
    print(__doc__)
    print("Wire chat_fn to your provider, then:\n")
    print("    from toolbudget.harness import evaluate, load_tasks")
    print("    from toolbudget.metrics import Price")
    print("    tasks  = load_tasks()")
    print("    price  = Price(prompt_per_mtok=..., completion_per_mtok=...)")
    print("    report = evaluate(ReActAgent(my_chat_fn), tasks, price=price)")
    print("    print(report.summary())")
