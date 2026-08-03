"""Deterministic synthetic world for ToolBudget.

The world is a fictional research-funding registry: researchers, the institutions
they belong to, the grants they hold, and their collaboration graph. It is
generated from a fixed seed so every run of the benchmark sees byte-identical
data. Nothing here is scraped, real, or personal.

The domain was chosen because it supports the access patterns the benchmark
needs: multi-hop lookups, aggregation over retrieved records, name collisions
that force disambiguation, and entities with no results so an agent has to
recover from a dead end.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict, field
from typing import Any

SEED = 20260802
N_INSTITUTIONS = 12
N_RESEARCHERS = 60
N_GRANTS = 140

FIELDS = [
    "computational biology",
    "materials science",
    "climate modeling",
    "network theory",
    "cryptography",
    "neuroscience",
]

FUNDERS = ["Halden Foundation", "Public Science Council", "Merrow Trust", "Civic Research Fund"]

_FIRST = [
    "Elena", "Marcus", "Priya", "Tomas", "Ingrid", "Rafael", "Yuki", "Omar",
    "Clara", "Dimitri", "Amara", "Soren", "Nadia", "Felix", "Rosa", "Kwame",
    "Lena", "Hugo", "Mei", "Anton",
]
_LAST = [
    "Vargas", "Okonkwo", "Lindqvist", "Reyes", "Haddad", "Novak", "Tanaka",
    "Bauer", "Moreau", "Silva", "Kaur", "Petrov", "Ellis", "Nakamura", "Duarte",
]

_INST_A = ["Northgate", "Ashford", "Verity", "Kestrel", "Brightwater", "Lowell",
           "Halloway", "Ridgemont", "Calder", "Wexford", "Pinehurst", "Thornbury"]
_INST_B = ["Institute", "University", "Research Center", "Polytechnic"]


@dataclass
class Institution:
    id: str
    name: str
    city: str
    country: str
    founded: int


@dataclass
class Researcher:
    id: str
    name: str
    institution_id: str
    field: str
    start_year: int
    collaborator_ids: list[str] = field(default_factory=list)


@dataclass
class Grant:
    id: str
    title: str
    researcher_id: str
    funder: str
    year: int
    amount_usd: int
    field: str
    duration_months: int


@dataclass
class World:
    institutions: dict[str, Institution]
    researchers: dict[str, Researcher]
    grants: dict[str, Grant]

    def to_json(self) -> str:
        return json.dumps(
            {
                "institutions": {k: asdict(v) for k, v in self.institutions.items()},
                "researchers": {k: asdict(v) for k, v in self.researchers.items()},
                "grants": {k: asdict(v) for k, v in self.grants.items()},
            },
            indent=2,
            sort_keys=True,
        )

    @staticmethod
    def from_json(text: str) -> "World":
        raw = json.loads(text)
        return World(
            institutions={k: Institution(**v) for k, v in raw["institutions"].items()},
            researchers={k: Researcher(**v) for k, v in raw["researchers"].items()},
            grants={k: Grant(**v) for k, v in raw["grants"].items()},
        )


def build_world(seed: int = SEED) -> World:
    rng = random.Random(seed)

    cities = [
        ("Aveiro", "Portugal"), ("Trondheim", "Norway"), ("Rosario", "Argentina"),
        ("Leuven", "Belgium"), ("Dunedin", "New Zealand"), ("Utrecht", "Netherlands"),
        ("Galway", "Ireland"), ("Malmo", "Sweden"), ("Ljubljana", "Slovenia"),
        ("Tampere", "Finland"), ("Graz", "Austria"), ("Bergen", "Norway"),
    ]

    institutions: dict[str, Institution] = {}
    for i in range(N_INSTITUTIONS):
        iid = f"I{i + 1:03d}"
        city, country = cities[i % len(cities)]
        institutions[iid] = Institution(
            id=iid,
            name=f"{_INST_A[i % len(_INST_A)]} {_INST_B[i % len(_INST_B)]}",
            city=city,
            country=country,
            founded=rng.choice(range(1850, 1990, 5)),
        )

    # Names are drawn so that a small number of collisions occur on purpose.
    # Tasks in the "disambiguation" family depend on those collisions existing.
    researchers: dict[str, Researcher] = {}
    used_names: list[str] = []
    for i in range(N_RESEARCHERS):
        rid = f"R{i + 1:03d}"
        if i in (17, 41) and used_names:
            # Deliberate duplicate of an earlier full name.
            name = used_names[3] if i == 17 else used_names[9]
        else:
            name = f"{rng.choice(_FIRST)} {rng.choice(_LAST)}"
        used_names.append(name)
        researchers[rid] = Researcher(
            id=rid,
            name=name,
            institution_id=f"I{rng.randint(1, N_INSTITUTIONS):03d}",
            field=rng.choice(FIELDS),
            start_year=rng.randint(1998, 2022),
        )

    ids = list(researchers)
    for rid in ids:
        n = rng.choice([0, 1, 2, 2, 3, 3, 4])
        peers = rng.sample([x for x in ids if x != rid], n)
        researchers[rid].collaborator_ids = sorted(peers)

    grants: dict[str, Grant] = {}
    # Roughly a fifth of researchers deliberately hold no grants, so that
    # dead-end recovery tasks have somewhere to dead-end.
    funded = rng.sample(ids, int(N_RESEARCHERS * 0.8))
    topics = ["Scaling", "Foundations of", "Adaptive", "Distributed", "Robust",
              "Longitudinal", "Comparative", "Open"]
    for i in range(N_GRANTS):
        gid = f"G{i + 1:04d}"
        rid = rng.choice(funded)
        grants[gid] = Grant(
            id=gid,
            title=f"{rng.choice(topics)} {researchers[rid].field}",
            researcher_id=rid,
            funder=rng.choice(FUNDERS),
            year=rng.randint(2015, 2025),
            amount_usd=rng.randrange(25_000, 1_400_000, 5_000),
            field=researchers[rid].field,
            duration_months=rng.choice([12, 18, 24, 36, 48]),
        )

    return World(institutions=institutions, researchers=researchers, grants=grants)


if __name__ == "__main__":
    print(build_world().to_json())
