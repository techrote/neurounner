"""Optional shape-only action grammar; the world still validates every choice.

The schema constrains JSON syntax, argument names and scalar types. It does not
enumerate legal targets, inspect inventory, choose an action or guarantee a
feasible transition. Experiments must label grammar use separately from free
generation; it is disabled by default in the resident adapter.
"""
from __future__ import annotations

import copy


def action_json_schema() -> dict:
    resource = {"type": "string", "enum": ["food", "water", "wood", "stone"]}
    amount = {"type": "integer", "minimum": 1, "maximum": 3}
    identifier = {"type": "string", "minLength": 1, "maxLength": 96}
    scalar = {"anyOf": [{"type": "string", "maxLength": 240}, {"type": "number"},
                         {"type": "boolean"}, {"type": "null"}]}
    claim = {"type": "object", "properties": {"key": identifier, "value": scalar},
             "required": ["key", "value"], "additionalProperties": False}

    def action(name, properties=None, optional=()):
        properties = {"action": {"const": name}, **(properties or {})}
        return {"type": "object", "properties": properties,
                "required": [key for key in properties if key not in optional],
                "additionalProperties": False}

    return copy.deepcopy({
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": "Society action shape only; physical validation remains authoritative",
        "oneOf": [
            action("wait"), action("move", {"target": identifier}),
            action("gather", {"resource": resource, "amount": amount}),
            action("consume", {"resource": {"type": "string", "enum": ["food", "water"]}, "amount": amount}),
            action("give", {"target": identifier, "resource": resource, "amount": amount}),
            action("build", {"target": identifier, "resource": {"type": "string", "enum": ["wood", "stone"]}, "amount": amount}),
            action("say", {"target": identifier, "text": {"type": "string", "minLength": 1, "maxLength": 240}, "claim": claim}, optional=("claim",)),
            action("promise", {"target": identifier, "resource": resource, "amount": amount, "deadline": {"type": "integer", "minimum": 0}}),
            action("believe", {"key": identifier, "value": scalar, "source": identifier}, optional=("source",)),
        ],
    })


ACTION_JSON_SCHEMA = action_json_schema()
