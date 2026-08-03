"""Generate the ToolBudget seed task set.

Tasks are constructed from the world rather than written by hand, so the answer
and the minimal tool-call path are correct by construction rather than by
assertion. Each task carries a `derivation`: a small declarative recipe for
computing the answer from the results of the minimal path. `validate.py` replays
the path and applies the derivation, which is what proves the path is genuinely
sufficient to solve the task.

The minimal path is the efficiency denominator for the whole benchmark, so it
has to be defensible. Where a task admits several equally short solutions, the
recorded path is one of them and `minimal_calls` is the count they share.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .tools import ToolRegistry
from .world import build_world


def _unique_named(world) -> list[str]:
    """Researcher ids whose full name is not shared with anyone else."""
    counts: dict[str, int] = {}
    for r in world.researchers.values():
        counts[r.name] = counts.get(r.name, 0) + 1
    return sorted(r.id for r in world.researchers.values() if counts[r.name] == 1)


def _duplicated_names(world) -> list[str]:
    counts: dict[str, list[str]] = {}
    for r in world.researchers.values():
        counts.setdefault(r.name, []).append(r.id)
    return sorted(n for n, ids in counts.items() if len(ids) > 1)


def _grants_of(world, rid: str) -> list[str]:
    return sorted(g.id for g in world.grants.values() if g.researcher_id == rid)


def _task(task_id, tier, family, prompt, answer, checker, path, derivation, notes=""):
    return {
        "task_id": task_id,
        "tier": tier,
        "family": family,
        "prompt": prompt,
        "answer": answer,
        "checker": checker,
        "minimal_path": path,
        "minimal_calls": len(path),
        "required_tools": sorted({c["tool"] for c in path}),
        "derivation": derivation,
        "notes": notes,
    }


def build_tasks() -> list[dict[str, Any]]:
    world = build_world()
    reg = ToolRegistry(world=world)
    uniq = _unique_named(world)
    tasks: list[dict[str, Any]] = []

    # ---- F1 institution_lookup, tier L1, 1 call ---------------------------
    for i, iid in enumerate(sorted(world.institutions)[:6]):
        inst = world.institutions[iid]
        tasks.append(_task(
            f"L1-inst-{i:03d}", "L1", "institution_lookup",
            f"Which city is institution {iid} located in?",
            inst.city, "exact_str",
            [{"tool": "get_institution", "args": {"institution_id": iid}}],
            {"kind": "field_of_call", "call_index": 0, "field": "city"},
            "Single lookup. Baseline for per-call overhead.",
        ))

    # ---- F2 researcher_field, tier L2, 2 calls ----------------------------
    for i, rid in enumerate(uniq[:6]):
        r = world.researchers[rid]
        tasks.append(_task(
            f"L2-field-{i:03d}", "L2", "researcher_field",
            f"Which research field does {r.name} work in?",
            r.field, "exact_str",
            [{"tool": "search_researchers", "args": {"name": r.name}},
             {"tool": "get_researcher", "args": {"researcher_id": rid}}],
            {"kind": "field_of_call", "call_index": 1, "field": "field"},
        ))

    # ---- F3 affiliation, tier L2, 3 calls ---------------------------------
    for i, rid in enumerate(uniq[6:12]):
        r = world.researchers[rid]
        tasks.append(_task(
            f"L2-affil-{i:03d}", "L2", "affiliation",
            f"What is the name of the institution {r.name} is affiliated with?",
            world.institutions[r.institution_id].name, "exact_str",
            [{"tool": "search_researchers", "args": {"name": r.name}},
             {"tool": "get_researcher", "args": {"researcher_id": rid}},
             {"tool": "get_institution", "args": {"institution_id": r.institution_id}}],
            {"kind": "field_of_call", "call_index": 2, "field": "name"},
            "Three-hop chain. Tests whether the agent stops at the id or resolves it.",
        ))

    # ---- F4 grant_count, tier L2, 2 calls ---------------------------------
    for i, rid in enumerate(uniq[12:20]):
        n = len(_grants_of(world, rid))
        r = world.researchers[rid]
        tasks.append(_task(
            f"L2-count-{i:03d}", "L2", "grant_count",
            f"How many grants does {r.name} hold?",
            n, "numeric",
            [{"tool": "search_researchers", "args": {"name": r.name}},
             {"tool": "search_grants", "args": {"researcher_id": rid}}],
            {"kind": "len_of_call", "call_index": 1},
            "Answer is derivable from the id list; fetching each grant is waste.",
        ))

    # ---- F5 grant_total, tier L3 ------------------------------------------
    picked = [r for r in uniq if 2 <= len(_grants_of(world, r)) <= 5][:6]
    for i, rid in enumerate(picked):
        gids = _grants_of(world, rid)
        r = world.researchers[rid]
        path = [{"tool": "search_researchers", "args": {"name": r.name}},
                {"tool": "search_grants", "args": {"researcher_id": rid}}]
        path += [{"tool": "get_grant", "args": {"grant_id": g}} for g in gids]
        tasks.append(_task(
            f"L3-total-{i:03d}", "L3", "grant_total",
            f"What is the total amount in USD awarded across all grants held by {r.name}? "
            f"Answer with the number only.",
            sum(world.grants[g].amount_usd for g in gids), "numeric",
            path,
            {"kind": "sum_field_over_calls",
             "call_indices": list(range(2, 2 + len(gids))), "field": "amount_usd"},
            "Aggregation. sum_values is available but costs a round trip.",
        ))

    # ---- F6 disambiguation, tier L3 ---------------------------------------
    for i, name in enumerate(_duplicated_names(world)):
        ids = sorted(r.id for r in world.researchers.values() if r.name == name)
        earliest = min(ids, key=lambda x: world.researchers[x].start_year)
        path = [{"tool": "search_researchers", "args": {"name": name}}]
        path += [{"tool": "get_researcher", "args": {"researcher_id": x}} for x in ids]
        tasks.append(_task(
            f"L3-disamb-{i:03d}", "L3", "disambiguation",
            f"More than one researcher is named {name}. Of those, which one has the "
            f"earlier start_year? Answer with their researcher id.",
            earliest, "exact_str",
            path,
            {"kind": "argmin_field_over_calls",
             "call_indices": list(range(1, 1 + len(ids))),
             "field": "start_year", "emit": "id"},
            "The first search returns multiple ids. Agents that take the first one fail.",
        ))

    # ---- F7 dead_end_recovery, tier L3 ------------------------------------
    unfunded = [r for r in uniq if not _grants_of(world, r)]
    chosen = []
    for rid in unfunded:
        collabs = world.researchers[rid].collaborator_ids
        if 2 <= len(collabs) <= 3:
            chosen.append(rid)
        if len(chosen) == 5:
            break
    for i, rid in enumerate(chosen):
        r = world.researchers[rid]
        collabs = r.collaborator_ids
        n_funded = sum(1 for c in collabs if _grants_of(world, c))
        path = [{"tool": "search_researchers", "args": {"name": r.name}},
                {"tool": "search_grants", "args": {"researcher_id": rid}},
                {"tool": "list_collaborators", "args": {"researcher_id": rid}}]
        path += [{"tool": "search_grants", "args": {"researcher_id": c}} for c in collabs]
        tasks.append(_task(
            f"L3-deadend-{i:03d}", "L3", "dead_end_recovery",
            f"How many of {r.name}'s collaborators hold at least one grant? "
            f"Answer with the number only.",
            n_funded, "numeric",
            path,
            {"kind": "count_nonempty_over_calls",
             "call_indices": list(range(3, 3 + len(collabs)))},
            "The subject holds no grants. An empty result is correct, not an error.",
        ))

    # ---- F8 largest_grant, tier L3 ----------------------------------------
    for i, rid in enumerate(picked[:5]):
        gids = _grants_of(world, rid)
        r = world.researchers[rid]
        best = max(gids, key=lambda g: world.grants[g].amount_usd)
        path = [{"tool": "search_researchers", "args": {"name": r.name}},
                {"tool": "search_grants", "args": {"researcher_id": rid}}]
        path += [{"tool": "get_grant", "args": {"grant_id": g}} for g in gids]
        tasks.append(_task(
            f"L3-largest-{i:03d}", "L3", "largest_grant",
            f"What is the title of the single largest grant, by amount, held by {r.name}?",
            world.grants[best].title, "exact_str",
            path,
            {"kind": "argmax_field_over_calls",
             "call_indices": list(range(2, 2 + len(gids))),
             "field": "amount_usd", "emit": "title"},
        ))

    # ---- F9 same_institution, tier L3, 4 calls ----------------------------
    pairs = [(uniq[k], uniq[k + 1]) for k in range(20, 30, 2)]
    for i, (a, b) in enumerate(pairs):
        ra, rb = world.researchers[a], world.researchers[b]
        tasks.append(_task(
            f"L3-same-{i:03d}", "L3", "same_institution",
            f"Do {ra.name} and {rb.name} work at the same institution? Answer yes or no.",
            "yes" if ra.institution_id == rb.institution_id else "no", "exact_str",
            [{"tool": "search_researchers", "args": {"name": ra.name}},
             {"tool": "get_researcher", "args": {"researcher_id": a}},
             {"tool": "search_researchers", "args": {"name": rb.name}},
             {"tool": "get_researcher", "args": {"researcher_id": b}}],
            {"kind": "equal_fields_over_calls", "call_indices": [1, 3],
             "field": "institution_id", "emit_true": "yes", "emit_false": "no"},
            "Two independent chains. Tests whether the agent parallelises.",
        ))

    # ---- F10 peer_count, tier L3, 3 calls ---------------------------------
    for i, rid in enumerate(uniq[30:36]):
        r = world.researchers[rid]
        n = len([x for x in world.researchers.values()
                 if x.institution_id == r.institution_id])
        tasks.append(_task(
            f"L3-peers-{i:03d}", "L3", "peer_count",
            f"How many researchers in total work at the same institution as {r.name}? "
            f"Include {r.name} in the count.",
            n, "numeric",
            [{"tool": "search_researchers", "args": {"name": r.name}},
             {"tool": "get_researcher", "args": {"researcher_id": rid}},
             {"tool": "search_researchers", "args": {"institution_id": r.institution_id}}],
            {"kind": "len_of_call", "call_index": 2},
            "Reuses a filter the agent already has. Enumerating researchers is waste.",
        ))

    # ---- F11 collaborator_richest, tier L4 --------------------------------
    cands = []
    for rid in uniq:
        collabs = world.researchers[rid].collaborator_ids
        if not 2 <= len(collabs) <= 3:
            continue
        total = sum(len(_grants_of(world, c)) for c in collabs)
        if 2 <= total <= 6 and any(_grants_of(world, c) for c in collabs):
            cands.append(rid)
        if len(cands) == 5:
            break
    for i, rid in enumerate(cands):
        r = world.researchers[rid]
        collabs = r.collaborator_ids
        path = [{"tool": "search_researchers", "args": {"name": r.name}},
                {"tool": "list_collaborators", "args": {"researcher_id": rid}}]
        idx = []
        for c in collabs:
            path.append({"tool": "search_grants", "args": {"researcher_id": c}})
            for g in _grants_of(world, c):
                path.append({"tool": "get_grant", "args": {"grant_id": g}})
                idx.append(len(path) - 1)
        all_g = [g for c in collabs for g in _grants_of(world, c)]
        best = max(all_g, key=lambda g: world.grants[g].amount_usd)
        tasks.append(_task(
            f"L4-rich-{i:03d}", "L4", "collaborator_richest",
            f"Among the collaborators of {r.name}, which single grant is the largest "
            f"by amount? Answer with the grant id.",
            best, "exact_str",
            path,
            {"kind": "argmax_field_over_calls", "call_indices": idx,
             "field": "amount_usd", "emit": "id"},
            "Fan-out over collaborators. Longest minimal path in the seed set.",
        ))

    return tasks


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data = root / "data"
    data.mkdir(exist_ok=True)
    (data / "world.json").write_text(build_world().to_json())
    tasks = build_tasks()
    with (data / "tasks.jsonl").open("w") as fh:
        for t in tasks:
            fh.write(json.dumps(t, sort_keys=True) + "\n")

    # `datasets` infers a schema per column, and `minimal_path[].args` has
    # different keys per task, which breaks inference. The HF-facing export
    # flattens those two columns to JSON strings so the dataset loads with no
    # explicit features block. The canonical file stays structured.
    with (data / "tasks_hf.jsonl").open("w") as fh:
        for t in tasks:
            flat = dict(t)
            flat["minimal_path"] = json.dumps(t["minimal_path"], sort_keys=True)
            flat["derivation"] = json.dumps(t["derivation"], sort_keys=True)
            flat["answer"] = str(t["answer"])
            fh.write(json.dumps(flat, sort_keys=True) + "\n")

    by_tier: dict[str, int] = {}
    for t in tasks:
        by_tier[t["tier"]] = by_tier.get(t["tier"], 0) + 1
    print(f"wrote {len(tasks)} tasks to {data/'tasks.jsonl'}")
    print("by tier:", dict(sorted(by_tier.items())))


if __name__ == "__main__":
    main()
