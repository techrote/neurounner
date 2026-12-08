"""Bounded syntax handling for untrusted society action proposals.

This module never chooses a replacement action. The world owns vocabulary,
field, visibility and physical validation. A fenced JSON reply can be preserved
as an explicit syntactic repair; it never becomes a strict raw-format pass.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

MAX_REPLY_BYTES = 16_384
_FENCE = re.compile(r"\A```(?:json)?[ \t]*\n(.*?)\n```\Z", re.DOTALL | re.IGNORECASE)


def _pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate JSON key: " + key)
        result[key] = value
    return result


def _constant(value: str) -> None:
    raise ValueError("non-finite JSON literal: " + value)


def _decode(text: str) -> dict[str, Any]:
    value = json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant)
    if not isinstance(value, dict):
        raise ValueError("action must be one JSON object")
    if not isinstance(value.get("action"), str) or not value["action"]:
        raise ValueError("action must contain a nonempty string field named action")
    # A finite JSON numeric literal can overflow the Python float decoder.
    def finite(item: Any) -> None:
        if isinstance(item, str):
            try:
                item.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError("unpaired Unicode surrogate in JSON string") from exc
        elif isinstance(item, float):
            import math
            if not math.isfinite(item):
                raise ValueError("non-finite JSON number")
        elif isinstance(item, dict):
            for key, child in item.items():
                finite(key)
                finite(child)
        elif isinstance(item, list):
            for child in item:
                finite(child)
    finite(value)
    return value


def parse_action(raw: str, *, allow_fenced: bool = True) -> dict[str, Any]:
    """Parse one proposal, preserving syntax failure and repair provenance.

    ``raw_valid`` means strict single-object syntax with an action string; it
    does not imply that the world will accept the action. No key aliases,
    missing values, argument types or semantic action choices are repaired.
    """
    result: dict[str, Any] = {
        "action": None, "raw_valid": False, "repaired": False,
        "error": None, "repair": None, "raw_sha256": None,
    }
    if not isinstance(raw, str):
        result["error"] = "response is not text"
        return result
    try:
        encoded = raw.encode("utf-8")
    except UnicodeEncodeError:
        result["error"] = "response contains unpaired Unicode surrogate"
        return result
    result["raw_sha256"] = hashlib.sha256(encoded).hexdigest()
    if len(encoded) > MAX_REPLY_BYTES:
        result["error"] = "response exceeds syntax byte budget"
        return result
    stripped = raw.strip()
    try:
        result["action"] = _decode(stripped)
        result["raw_valid"] = True
        return result
    except (ValueError, TypeError, RecursionError) as exc:
        result["error"] = str(exc)[:300]
    if allow_fenced:
        matched = _FENCE.fullmatch(stripped)
        if matched:
            try:
                normalized = matched.group(1).strip()
                result["action"] = _decode(normalized)
                result["repaired"] = True
                result["repair"] = {
                    "method": "strip_single_whole_reply_markdown_fence",
                    "normalized_text": normalized,
                    "normalized_sha256": hashlib.sha256(normalized.encode()).hexdigest(),
                    "semantic_changes": False,
                }
            except (ValueError, TypeError, RecursionError):
                pass
    return result
