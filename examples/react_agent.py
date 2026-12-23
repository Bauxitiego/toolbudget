"""Example agents for ToolBudget.

The SDK of a provider is not imported. The user gives `chat_fn`, a function that receives
the messages and the tool schemas and returns a reply, and this file adapts it to the
harness.

  ReActAgent          one loop, which stops when the model does not call more tools
  PlanThenExecute     writes a plan first and then executes it
  RetryAgent          runs another agent up to N times

If a model has a success rate of 60 percent and is run twice, the success rate with
independent attempts is 1 - 0.4^2 = 84 percent. The cost per success allows comparing this
option with one call to a more expensive model.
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
    """One loop with tools. The other agents are compared with this one."""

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
    """Ask for a plan first and then execute it.

    It uses more prompt tokens at the beginning and is expected to need fewer tool calls. In
    the L1 tasks, the plan is only an additional cost.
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
    """Run an agent up to `attempts` times and return the first answer that is not empty.

    Without a `verifier`, a wrong answer cannot be detected, and the retries only help when
    the answer is empty or there is an error. The results with and without a verifier should
    be reported separately.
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
