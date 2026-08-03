"""Tool surface for ToolBudget.

Every tool is pure and in-process. Running the environment costs nothing and
takes microseconds, so the only money a benchmark run spends is model inference.
That matters: the whole point is measuring inference economics, and a benchmark
whose environment is itself expensive or flaky would contaminate the measurement.

`ToolRegistry` records every invocation. The harness reads that log to compute
call counts, redundancy, and the efficiency ratio against each task's minimal
path.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from .world import World, build_world


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    ok: bool
    result: Any = None
    error: str | None = None

    def signature(self) -> str:
        """Identity used for duplicate detection."""
        return self.name + "|" + json.dumps(self.args, sort_keys=True)


class ToolError(Exception):
    pass


@dataclass
class ToolRegistry:
    world: World
    log: list[ToolCall] = field(default_factory=list)

    # ---------------------------------------------------------------- helpers

    def _researcher(self, rid: str):
        r = self.world.researchers.get(rid)
        if r is None:
            raise ToolError(f"no researcher with id {rid!r}")
        return r

    # ------------------------------------------------------------------ tools

    def search_researchers(self, name: str | None = None, institution_id: str | None = None,
                           field_: str | None = None) -> list[str]:
        """Return researcher ids matching every supplied filter.

        Name matching is case-insensitive substring. A search on a name shared by
        two people returns both ids, which is what forces disambiguation.
        """
        out = []
        for r in self.world.researchers.values():
            if name and name.lower() not in r.name.lower():
                continue
            if institution_id and r.institution_id != institution_id:
                continue
            if field_ and r.field != field_:
                continue
            out.append(r.id)
        return sorted(out)

    def get_researcher(self, researcher_id: str) -> dict[str, Any]:
        r = self._researcher(researcher_id)
        return {
            "id": r.id, "name": r.name, "institution_id": r.institution_id,
            "field": r.field, "start_year": r.start_year,
            "collaborator_ids": r.collaborator_ids,
        }

    def get_institution(self, institution_id: str) -> dict[str, Any]:
        inst = self.world.institutions.get(institution_id)
        if inst is None:
            raise ToolError(f"no institution with id {institution_id!r}")
        return {"id": inst.id, "name": inst.name, "city": inst.city,
                "country": inst.country, "founded": inst.founded}

    def search_grants(self, researcher_id: str | None = None, year: int | None = None,
                      min_amount_usd: int | None = None, funder: str | None = None,
                      field_: str | None = None) -> list[str]:
        """Return grant ids matching every supplied filter. Empty list is a valid answer."""
        out = []
        for g in self.world.grants.values():
            if researcher_id and g.researcher_id != researcher_id:
                continue
            if year is not None and g.year != year:
                continue
            if min_amount_usd is not None and g.amount_usd < min_amount_usd:
                continue
            if funder and g.funder != funder:
                continue
            if field_ and g.field != field_:
                continue
            out.append(g.id)
        return sorted(out)

    def get_grant(self, grant_id: str) -> dict[str, Any]:
        g = self.world.grants.get(grant_id)
        if g is None:
            raise ToolError(f"no grant with id {grant_id!r}")
        return {"id": g.id, "title": g.title, "researcher_id": g.researcher_id,
                "funder": g.funder, "year": g.year, "amount_usd": g.amount_usd,
                "field": g.field, "duration_months": g.duration_months}

    def list_collaborators(self, researcher_id: str) -> list[str]:
        return list(self._researcher(researcher_id).collaborator_ids)

    def sum_values(self, values: list[float]) -> float:
        """Deliberately provided.

        Whether an agent offloads arithmetic to a tool or does it in-context is
        one of the efficiency trade-offs the benchmark is designed to expose: the
        tool call costs a round trip, the in-context version costs correctness.
        """
        return float(sum(values))

    # --------------------------------------------------------------- dispatch

    _EXPOSED = {
        "search_researchers", "get_researcher", "get_institution",
        "search_grants", "get_grant", "list_collaborators", "sum_values",
    }

    def call(self, name: str, args: dict[str, Any]) -> ToolCall:
        """Invoke a tool by name and record the attempt, successful or not."""
        if name not in self._EXPOSED:
            rec = ToolCall(name=name, args=args, ok=False,
                           error=f"unknown tool {name!r}")
            self.log.append(rec)
            return rec
        try:
            result = getattr(self, name)(**args)
            rec = ToolCall(name=name, args=args, ok=True, result=result)
        except TypeError as exc:
            rec = ToolCall(name=name, args=args, ok=False, error=f"bad arguments: {exc}")
        except ToolError as exc:
            rec = ToolCall(name=name, args=args, ok=False, error=str(exc))
        self.log.append(rec)
        return rec

    def reset(self) -> None:
        self.log = []


def fresh_registry(seed: int | None = None) -> ToolRegistry:
    return ToolRegistry(world=build_world() if seed is None else build_world(seed))


# JSON schemas handed to the model. Kept close to the OpenAI/Anthropic tool
# format so adapters are thin.
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "search_researchers",
        "description": "Find researcher ids by name substring, institution, or field. "
                       "Returns a list of ids, possibly empty, possibly more than one.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "case-insensitive substring of the full name"},
                "institution_id": {"type": "string"},
                "field_": {"type": "string", "description": "research field, exact match"},
            },
        },
    },
    {
        "name": "get_researcher",
        "description": "Full record for one researcher, including institution_id and collaborator_ids.",
        "input_schema": {
            "type": "object",
            "properties": {"researcher_id": {"type": "string"}},
            "required": ["researcher_id"],
        },
    },
    {
        "name": "get_institution",
        "description": "Full record for one institution: name, city, country, founding year.",
        "input_schema": {
            "type": "object",
            "properties": {"institution_id": {"type": "string"}},
            "required": ["institution_id"],
        },
    },
    {
        "name": "search_grants",
        "description": "Find grant ids by researcher, year, minimum amount, funder, or field.",
        "input_schema": {
            "type": "object",
            "properties": {
                "researcher_id": {"type": "string"},
                "year": {"type": "integer"},
                "min_amount_usd": {"type": "integer"},
                "funder": {"type": "string"},
                "field_": {"type": "string"},
            },
        },
    },
    {
        "name": "get_grant",
        "description": "Full record for one grant: title, funder, year, amount_usd, duration_months.",
        "input_schema": {
            "type": "object",
            "properties": {"grant_id": {"type": "string"}},
            "required": ["grant_id"],
        },
    },
    {
        "name": "list_collaborators",
        "description": "Researcher ids this researcher has collaborated with.",
        "input_schema": {
            "type": "object",
            "properties": {"researcher_id": {"type": "string"}},
            "required": ["researcher_id"],
        },
    },
    {
        "name": "sum_values",
        "description": "Add a list of numbers. Using this costs a round trip; "
                       "doing the arithmetic yourself costs nothing but may be wrong.",
        "input_schema": {
            "type": "object",
            "properties": {"values": {"type": "array", "items": {"type": "number"}}},
            "required": ["values"],
        },
    },
]
