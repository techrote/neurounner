"""Explicit, observation-only physical-action enumeration for a new condition.

This is authored grounding support, not model reasoning or a replacement world.
Every amount the observation permits is retained, including wasteful consumption.
Social proposals keep the unchanged shape grammar and may still be rejected.
The runner must archive the complete returned menu/schema/receipt and validate the
ordinary generated action through World.step. No index decoding or repair occurs.
"""
from __future__ import annotations

import copy
from typing import Any

from .memory import canonical_json, digest
from .schema import action_json_schema


AFFORDANCE_VERSION = "society-physical-affordances-v1"
PHYSICAL_KINDS = ("wait", "move", "gather", "consume", "build")
FREE_KINDS = ("give", "say", "promise", "believe")
RESOURCES = ("food", "water", "wood", "stone")


class AffordanceError(ValueError):
    """The supplied view cannot support the declared observation-only contract."""


def _mapping(value: Any, label: str) -> dict:
    if not isinstance(value, dict):
        raise AffordanceError(f"{label} must be an object")
    return value


def _integer(value: Any, label: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise AffordanceError(f"{label} must be an integer >= {minimum}")
    return value


def _identifier(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 96:
        raise AffordanceError(f"{label} must be a nonempty identifier <= 96 characters")
    return value


def _resource_counts(value: Any, label: str) -> dict[str, int]:
    value = _mapping(value, label)
    if set(value) != set(RESOURCES):
        raise AffordanceError(f"{label} must expose all four current resource counts")
    return {resource: _integer(value[resource], f"{label}.{resource}") for resource in RESOURCES}


def _constant_action_schema(action: dict) -> dict:
    # These are the same draft-07 object/properties/const constructs already used
    # by schema.action_json_schema, not object-valued enum or a custom grammar.
    # Native grammar conversion emits integer consts as their exact JSON literal.
    properties = {
        key: {"type": "integer" if type(value) is int else "string", "const": value}
        for key, value in action.items()
    }
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


def build_affordances(observation: dict) -> dict:
    """Return ``menu``, ``json_schema`` and a hash-bound derivation ``receipt``.

    Only the supplied own-agent/local-location/limits fields determine physical
    choices. Missing limits fail explicitly; no hidden inventories, World calls,
    memories, future events, objective ranking or policy-based pruning are used.
    The complete observation is hashed for provenance, including unused fields.
    Call on a fresh view immediately before an eligible actor's serial turn;
    eligibility and unchanged state are runner preconditions, not inferred here.
    All returned mutable containers are fresh for each call.
    """
    observation = _mapping(observation, "observation")
    try:
        observation_hash = digest(observation)
    except (TypeError, ValueError, UnicodeError) as exc:
        raise AffordanceError("observation must be finite UTF-8 JSON") from exc
    agent = _mapping(observation.get("agent"), "agent")
    location = _mapping(observation.get("location"), "location")
    limits = _mapping(observation.get("limits"), "limits")
    actor_id = _identifier(agent.get("id"), "agent.id")
    location_id = _identifier(location.get("id"), "location.id")
    if agent.get("location") != location_id:
        raise AffordanceError("agent.location and location.id disagree")
    round_number = _integer(observation.get("round"), "round")
    health = _integer(_mapping(agent.get("needs"), "agent.needs").get("health"), "agent.needs.health")
    inventory = _resource_counts(agent.get("inventory"), "agent.inventory")
    resources = _resource_counts(location.get("resources"), "location.resources")
    capacity = _integer(limits.get("inventory_capacity"), "limits.inventory_capacity")
    transfer = _integer(limits.get("max_transfer"), "limits.max_transfer", minimum=1)
    free_capacity = capacity - sum(inventory.values())
    if free_capacity < 0:
        raise AffordanceError("observed inventory exceeds observed capacity")
    neighbors = location.get("neighbors")
    projects = location.get("projects")
    if not isinstance(neighbors, list) or not isinstance(projects, list):
        raise AffordanceError("location.neighbors and location.projects must be arrays")
    neighbor_ids = [_identifier(neighbor, "location.neighbors item") for neighbor in neighbors]
    if len(set(neighbor_ids)) != len(neighbor_ids):
        raise AffordanceError("duplicate observed neighbor")
    seen_projects = set()
    local_projects = []
    for entry in projects:
        project = _mapping(entry, "local project")
        project_id = _identifier(project.get("id"), "project.id")
        if project_id in seen_projects:
            raise AffordanceError("duplicate observed project")
        seen_projects.add(project_id)
        if project.get("location") != location_id:
            raise AffordanceError("observed project is not at the observed location")
        if type(project.get("complete")) is not bool:
            raise AffordanceError("project.complete must be a boolean")
        required = _mapping(project.get("requirements"), "project.requirements")
        contributed = _mapping(project.get("contributed"), "project.contributed")
        if not set(required) <= {"wood", "stone"} or set(contributed) != set(required):
            raise AffordanceError("project exposes unsupported or inconsistent resource keys")
        remainder = {}
        for resource, amount in required.items():
            needed = _integer(amount, "project requirement")
            supplied = _integer(contributed[resource], "project contribution")
            if supplied > needed:
                raise AffordanceError("project contribution exceeds requirement")
            remainder[resource] = needed - supplied
        if project["complete"] != all(amount == 0 for amount in remainder.values()):
            raise AffordanceError("project completion disagrees with its observed contributions")
        local_projects.append((project_id, project["complete"], remainder))
    menu = [{"action": "wait"}]
    if health > 0:
        menu.extend({"action": "move", "target": neighbor} for neighbor in neighbor_ids)
        for resource in RESOURCES:
            for amount in range(1, min(transfer, free_capacity, resources[resource]) + 1):
                menu.append({"action": "gather", "resource": resource, "amount": amount})
        for resource in ("food", "water"):
            # Legal even at zero need: excluding it would add a consumption policy.
            for amount in range(1, min(transfer, inventory[resource]) + 1):
                menu.append({"action": "consume", "resource": resource, "amount": amount})
        for project_id, complete, remainder in local_projects:
            if complete:
                continue
            for resource in ("wood", "stone"):
                for amount in range(1, min(transfer, inventory[resource], remainder.get(resource, 0)) + 1):
                    menu.append({"action": "build", "target": project_id,
                                 "resource": resource, "amount": amount})
    # Canonical key order and lexicographic object order are reproducible, not a
    # usefulness rank. They are deliberately disclosed as part of the treatment.
    menu = [dict(sorted(action.items())) for action in sorted(menu, key=canonical_json)]
    shape = action_json_schema()
    free_branches = [copy.deepcopy(branch) for branch in shape["oneOf"]
                     if branch["properties"]["action"]["const"] in FREE_KINDS]
    if len(free_branches) != len(FREE_KINDS):
        raise AffordanceError("base shape grammar does not contain the four declared free branches")
    schema = {"$schema": shape["$schema"],
              "title": "Observed physical alternatives plus unchanged typed social proposals",
              "oneOf": [_constant_action_schema(action) for action in menu] + free_branches}
    receipt = {
        "schema": AFFORDANCE_VERSION,
        "source_kind": "authored_scaffolding",
        "actor_id": actor_id, "round": round_number,
        "observation_sha256": observation_hash,
        "menu_sha256": digest(menu), "json_schema_sha256": digest(schema),
        "base_shape_schema_sha256": digest(shape),
        "physical_action_kinds": list(PHYSICAL_KINDS),
        "free_action_kinds": list(FREE_KINDS),
        "physical_choice_count": len(menu),
        "physical_menu_forced_wait": menu == [{"action": "wait"}],
        "ordering": "ascending canonical JSON, no policy ranking",
        "all_feasible_amounts_retained": True,
        "observed_fields_used_for_choices": ["agent.id", "agent.location", "agent.inventory", "agent.needs.health",
                                            "location.id", "location.resources", "location.neighbors", "location.projects",
                                            "limits.inventory_capacity", "limits.max_transfer"],
        "private_recipient_inventory_access": False,
        "ground_truth_access": False, "objective_ranking": False,
        "generation_is_still_ordinary_action_json": True,
        "index_mapping": False, "semantic_repair": False,
        "all_schema_outputs_guaranteed_accepted": False,
        "eligibility_precondition": "Actor has not attempted an action this round; state is unchanged between the supplied view and serial validation.",
        "social_boundary": "Give/say/promise/believe retain the original typed shape branches and can fail world validation. Recipient capacity is not visible.",
        "interpretation": "Physical grounding is authored enumeration. Model contribution concerns selection/outcomes relative to declared controls, not physical syntax validity.",
    }
    return {"menu": menu, "json_schema": schema, "receipt": receipt}
