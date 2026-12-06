#!/usr/bin/env python3
"""Aggregate complete independent blind Village seen-C ratings without imputation."""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from village_001c_seen import ARMS, MEMBERS, dump, read, sha_file

METRICS = ("task_fit_0_to_4", "grounding_0_to_4", "repetition_0_to_4")
SOURCES = (*ARMS, "TARGET")
STRATA = ("all", "ancestral_copy", "cloud_expansion")


def map_rows(rows):
    indexed = {r["id"]: r for r in rows}
    if len(rows) != 72 or len(indexed) != 72:
        raise ValueError("Exactly 72 unique blind IDs required")
    return indexed


def mean_record(values):
    values = list(values)
    if not values:
        return {"count": 0, "mean": None, "exact_mean": None}
    exact = sum(values, Fraction()) / len(values)
    return {"count": len(values), "mean": float(exact), "exact_mean": str(exact)}


def evaluate(packet, ratings, key):
    p, r, k = map(map_rows, (packet, ratings, key))
    if p.keys() != r.keys() or p.keys() != k.keys():
        raise ValueError("IDs do not match the fixed review packet")
    groups = defaultdict(dict)
    for aid, row in p.items():
        label, expected = k[aid], r[aid]
        for field in ("prompt", "response", "missing"):
            if expected.get(field) != row[field]:
                raise ValueError(f"Review content changed: {aid}/{field}")
        source, member = label["source"], label["member_id"]
        example = label["example_id"]
        expected_kind = {"E001": "ancestral_copy", "E101": "cloud_expansion"}.get(example[-4:])
        if (source not in SOURCES or member not in MEMBERS or
                not example.startswith(member + "-") or len(example) != len(member) + 5 or
                expected_kind is None or expected_kind != label["source_kind"]):
            raise ValueError(f"Unexpected source mapping: {aid}")
        vals = [expected.get(m) for m in METRICS]
        if row["missing"]:
            if any(v is not None for v in vals):
                raise ValueError(f"Missing response must not be scored: {aid}")
            vals = None
        elif any(type(v) is not int or not 0 <= v <= 4 for v in vals):
            raise ValueError(f"Missing or invalid blind rating: {aid}")
        triple = groups[(member, expected_kind)]
        if source in triple:
            raise ValueError(f"Duplicate source mapping: {aid}")
        triple[source] = vals
    if len(groups) != 24 or any(set(g) != set(SOURCES) for g in groups.values()):
        raise ValueError("Every member and stratum requires a full candidate triple")
    summary = {}
    for stratum in STRATA:
        report = {"individual": {}, "paired_C_minus_BASE": {}}
        for index, metric in enumerate(METRICS):
            values = defaultdict(lambda: defaultdict(list))
            delta = defaultdict(list)
            for (member, kind), g in groups.items():
                if stratum != "all" and stratum != kind:
                    continue
                for source, v in g.items():
                    if v is not None:
                        values[source][member].append(v[index])
                if g["BASE"] is not None and g["C"] is not None:
                    delta[member].append(g["C"][index] - g["BASE"][index])
            report["individual"][metric] = {
                source: {"per_member": {m: mean_record(values[source][m]) for m in MEMBERS},
                         "equal_member": mean_record(Fraction(sum(xs), len(xs)) for xs in values[source].values() if xs)}
                for source in SOURCES
            }
            report["paired_C_minus_BASE"][metric] = {
                "per_member": {m: mean_record(delta[m]) for m in MEMBERS},
                "equal_member": mean_record(Fraction(sum(xs), len(xs)) for xs in delta.values() if xs),
                "tasks": sum(len(xs) for xs in delta.values()),
            }
        summary[stratum] = report
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("packet", "ratings", "key", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    args = p.parse_args()
    result = evaluate(read(args.packet), read(args.ratings), read(args.key))
    dump(args.out, {"semantic_result": "one external blind seen-example assessment; not an admission",
                    "packet_sha256": sha_file(args.packet), "ratings_sha256": sha_file(args.ratings),
                    "key_sha256": sha_file(args.key), "strata": result})


if __name__ == "__main__":
    main()
