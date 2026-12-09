"""Append-only, provenance-labelled individual memory for synthetic societies.

The store records evidence. Retrieval is a deterministic lexical scaffold, not
model learning, and testimony never becomes ground truth through retrieval.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Any, Iterable

MEMORY_KINDS = frozenset({"observation", "testimony", "inference", "unsupported_assertion"})
ZERO_HASH = "0" * 64


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


class MemoryStore:
    """An agent can retrieve only its own immutable episodic records."""

    def __init__(self, agent_ids: Iterable[str] = ()) -> None:
        self._records: dict[str, list[dict]] = {str(a): [] for a in agent_ids}
        self._heads: dict[str, str] = {str(a): ZERO_HASH for a in agent_ids}

    def append(self, actor_id: str, *, tick: int, kind: str, source: str,
               content: str, provenance: dict | None = None, claim: dict | None = None) -> dict:
        if actor_id not in self._records:
            raise ValueError("unknown memory owner")
        if kind not in MEMORY_KINDS:
            raise ValueError("unrecognised epistemic kind")
        if type(tick) is not int or tick < 0:
            raise ValueError("memory tick must be a nonnegative integer")
        if not isinstance(source, str) or not source or len(source) > 256:
            raise ValueError("memory source must be bounded nonempty text")
        if not isinstance(content, str) or not content or len(content) > 12000:
            raise ValueError("memory content must be bounded nonempty text")
        records = self._records[actor_id]
        if records and tick < records[-1]["tick"]:
            raise ValueError("memory cannot move backwards in time")
        record = {
            "id": f"{actor_id}:m{len(records) + 1:06d}",
            "actor_id": actor_id,
            "tick": tick,
            "kind": kind,
            "source": source,
            "content": content,
            "provenance": copy.deepcopy(provenance or {}),
            "previous_sha256": self._heads[actor_id],
        }
        if claim is not None:
            record["claim"] = copy.deepcopy(claim)
        record["sha256"] = digest(record)
        records.append(record)
        self._heads[actor_id] = record["sha256"]
        return copy.deepcopy(record)

    def records(self, actor_id: str) -> list[dict]:
        if actor_id not in self._records:
            raise ValueError("unknown memory owner")
        return copy.deepcopy(self._records[actor_id])

    def get(self, actor_id: str, memory_id: str) -> dict | None:
        if actor_id not in self._records:
            raise ValueError("unknown memory owner")
        for record in self._records[actor_id]:
            if record["id"] == memory_id:
                return copy.deepcopy(record)
        return None

    def summary(self, actor_id: str) -> dict:
        return {"memory_count": len(self._records[actor_id]), "memory_sha256": self._heads[actor_id]}

    def retrieve(self, actor_id: str, query: str = "", *, limit: int = 6,
                 max_chars: int = 2400, kinds: Iterable[str] | None = None,
                 current_tick: int | None = None) -> list[dict]:
        """Rank by lexical overlap then recency; retain provenance in the budget.

        ``max_chars`` counts canonical JSON of returned records, including the
        derived score. No record is silently clipped into a different claim.
        An over-budget record is skipped, leaving its original in the store.
        """
        if actor_id not in self._records:
            raise ValueError("unknown memory owner")
        if type(limit) is not int or limit < 0 or type(max_chars) is not int or max_chars < 0:
            raise ValueError("nonnegative integer retrieval bounds required")
        if not isinstance(query, str):
            raise ValueError("memory query must be text")
        allowed = set(MEMORY_KINDS if kinds is None else kinds)
        if not allowed <= MEMORY_KINDS:
            raise ValueError("unknown retrieval memory kind")
        query_words = _words(query)
        records = self._records[actor_id]
        now = current_tick if current_tick is not None else (records[-1]["tick"] if records else 0)
        ranked = []
        for index, record in enumerate(records):
            if record["kind"] not in allowed or record["tick"] > now:
                continue
            overlap = len(query_words & _words(record["content"]))
            age = max(0, now - record["tick"])
            # Kinds are deliberately not ranked by truth: trustworthy wording is
            # not evidence that an unsupported assertion is true.
            score = overlap * 10 + 1 / (1 + age)
            ranked.append((score, index, record))
        ranked.sort(key=lambda item: (-item[0], -item[1]))
        selected, used = [], 0
        for score, _, record in ranked:
            candidate = copy.deepcopy(record)
            candidate["retrieval_score"] = round(score, 8)
            cost = len(canonical_json(candidate))
            if used + cost <= max_chars and len(selected) < limit:
                selected.append(candidate)
                used += cost
        return selected

    def export(self) -> dict[str, list[dict]]:
        return copy.deepcopy(self._records)

    @classmethod
    def from_records(cls, records: dict[str, list[dict]]) -> "MemoryStore":
        if not isinstance(records, dict):
            raise ValueError("invalid memory archive")
        result = cls(records)
        for actor_id, values in records.items():
            if not isinstance(values, list):
                raise ValueError("invalid memory records")
            for raw in values:
                required = {"id", "actor_id", "tick", "kind", "source", "content", "provenance", "previous_sha256", "sha256"}
                if not isinstance(raw, dict) or not required <= set(raw) or set(raw) - required - {"claim"}:
                    raise ValueError("invalid memory fields")
                restored = result.append(actor_id, tick=raw["tick"], kind=raw["kind"], source=raw["source"],
                                         content=raw["content"], provenance=raw["provenance"], claim=raw.get("claim"))
                if restored != raw:
                    raise ValueError("memory identity/hash/chain mismatch")
        return result
