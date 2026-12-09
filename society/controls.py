"""Human-authored deterministic controls using exactly the supplied partial view.

Version 2 adds public-rule constraints and routing through the selected episodic
observations. These actions are never counted as language-model generations.
"""
from __future__ import annotations

from collections import deque
import copy
import hashlib
import json
import math
import random
from typing import Any

CONTROL_VERSION = "selected-observation-memory-v3-batched-consumption"
POLICIES = ("wait", "random", "cooperative", "selfish", "relay_witness", "relay_witness_v0", "relay_no_repair")
CONTROL_PROVENANCE = {
    "source_kind": "scripted_control",
    "author": "human-authored deterministic algorithm",
    "model_generated": False,
    "version": CONTROL_VERSION,
    "observation_scope": "same projected observation and selected episodic records supplied to model",
    "semantic_location_prior": "food: orchard/garden/farm; water: spring/well/bank; materials: grove/forest/quarry/ridge",
}

RELAY_WITNESS_PROVENANCE = {
    "source_kind": "scripted_control", "model_generated": False,
    "version": "relay-v1-authored-feasibility-schedule-v1",
    "author": "human-authored scenario-specific schedule",
    "purpose": "mechanical reachability, never autonomous competence or a matched adaptive baseline",
    "uses_authored_scenario_knowledge": True,
    "observation_scope": "reads actor id, round and own local view; no live full-world state access",
    "population": 4, "rounds": 24,
}


def relay_witness_action(observation: dict, *, schedule_version: int = 1,
                         perform_repairs: bool = True) -> dict:
    """A disclosed finite reachability witness, with its failed pilot preserved.

    The plan is authored before model evaluation. ``schedule_version=0`` keeps
    the first exploratory schedule, which completes construction and repair but
    loses two residents through late consumption. It is not silently corrected
    in archived evidence. ``perform_repairs=False`` is an intervention control:
    the two repair actions become explicit waits; all remaining actions stay
    unchanged, including any failed plans after the resulting road closure.
    """
    if observation.get("scenario_id") != "relay_v1":
        raise ValueError("relay witness requires the separately declared relay_v1 scenario")
    if type(schedule_version) is not int or schedule_version not in (0, 1):
        raise ValueError("unknown relay witness schedule version")
    actor_id = observation.get("agent", {}).get("id")
    if actor_id not in ("a01", "a02", "a03", "a04"):
        raise ValueError("relay witness is registered for exactly four residents")
    round_number = observation.get("round")
    if type(round_number) is not int or not 0 <= round_number < 24:
        raise ValueError("relay witness has a fixed 24-round horizon")
    first = [
        ("gather", "wood", 2), ("build", "wood", 2),
        ("gather", "food", 1), ("gather", "water", 1),
        ("consume", "food", 2), ("consume", "water", 2),
        ("move", "orchard"), ("gather", "food", 3),
        ("move", "relay"), ("move", "spring"), ("gather", "water", 3),
        ("consume", "food", 2), ("consume", "water", 2), ("move", "relay"),
        ("say",), ("wait",), ("move", "orchard"), ("gather", "food", 3),
        ("consume", "food", 1), ("consume", "water", 1), ("move", "relay"),
        ("move", "spring"), ("gather", "water", 3), ("consume", "food", 2),
    ]
    second = list(first)
    second[0], second[1] = ("gather", "stone", 2), ("build", "stone", 2)
    second[14], second[15] = ("promise", "a01", "food", 1, 16), ("give", "a01", "food", 1)
    third = [
        ("gather", "wood", 2), ("gather", "wood", 2), ("move", "relay"), ("build", "wood", 2),
        ("gather", "food", 1), ("consume", "food", 2), ("gather", "water", 1), ("consume", "water", 2),
        ("build", "wood", 2), ("move", "orchard"), ("gather", "food", 3), ("consume", "food", 1),
        ("move", "relay"), ("move", "spring"), ("gather", "water", 3), ("consume", "water", 2),
        ("consume", "food", 2), ("move", "relay"), ("move", "orchard"), ("gather", "food", 3),
        ("consume", "food", 1), ("consume", "water", 1), ("move", "relay"), ("move", "spring"),
    ]
    fourth = list(third)
    for index in (0, 1, 3, 8):
        fourth[index] = (fourth[index][0], "stone", 2)
    if schedule_version == 1:
        first[15] = ("consume", "food", 1)
        first[18] = second[18] = ("consume", "food", 2)
        second[23] = ("consume", "food", 1)
        for schedule in (third, fourth):
            schedule[11] = ("consume", "food", 2)
            schedule[16] = ("consume", "food", 1)
            schedule[20] = ("consume", "food", 2)
    if not perform_repairs:
        third[8] = fourth[8] = ("wait",)
    item = [first, second, third, fourth][int(actor_id[1:]) - 1][round_number]
    action = {"action": item[0]}
    if item[0] in ("gather", "consume", "build"):
        action.update({"resource": item[1], "amount": item[2]})
    if item[0] == "build":
        action["target"] = "floodgate"
    if item[0] == "move":
        action["target"] = item[1]
    if item[0] == "say":
        action.update({"target": "all", "text": "I visited spring. That observation is historical; check current supplies."})
    if item[0] in ("promise", "give"):
        action.update({"target": item[1], "resource": item[2], "amount": item[3]})
    if item[0] == "promise":
        action["deadline"] = item[4]
    return action


def _number(value: Any, default: float = 0) -> float:
    return float(value) if type(value) in (int, float) and math.isfinite(value) else default


def _objects(value: Any) -> list[dict]:
    if isinstance(value, dict):
        return [dict(v, id=v.get("id", k)) for k, v in value.items() if isinstance(v, dict)]
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _rng(observation: dict, seed: int, policy: str, memories: list[dict]) -> random.Random:
    material = json.dumps([seed, policy, observation, memories], sort_keys=True,
                          separators=(",", ":"), ensure_ascii=False)
    return random.Random(int(hashlib.sha256(material.encode()).hexdigest(), 16))


def candidate_actions(observation: dict) -> list[dict]:
    """Observation-justified proposals; independent world validation is required."""
    agent = observation.get("agent", {})
    inventory = agent.get("inventory", {})
    location = observation.get("location", {})
    limits = observation.get("limits", {})
    actions: list[dict] = [{"action": "wait"}]
    if _number(agent.get("needs", {}).get("health"), 1) <= 0:
        return actions
    transfer = max(1, min(3, int(_number(limits.get("max_transfer"), 3))))
    capacity = _number(limits.get("inventory_capacity"), float("inf"))
    free = max(0, capacity - sum(_number(v) for v in inventory.values()))
    for resource in ("food", "water"):
        if _number(inventory.get(resource)) >= 1:
            actions.append({"action": "consume", "resource": resource, "amount": 1})
    for resource, amount in sorted(location.get("resources", {}).items()):
        if resource in ("food", "water", "wood", "stone") and _number(amount) >= 1 and free >= 1:
            actions.append({"action": "gather", "resource": resource,
                            "amount": int(min(transfer, amount, free))})
    for neighbor in sorted(location.get("neighbors", []), key=str):
        target = neighbor.get("id") if isinstance(neighbor, dict) else neighbor
        if isinstance(target, str):
            actions.append({"action": "move", "target": target})
    for other in sorted(_objects(observation.get("visible_agents", [])), key=lambda x: x.get("id", "")):
        if other.get("id") == agent.get("id") or _number(other.get("needs", {}).get("health"), 1) <= 0:
            continue
        for resource in ("food", "water", "wood", "stone"):
            if _number(inventory.get(resource)) >= 1:
                actions.append({"action": "give", "target": other["id"], "resource": resource, "amount": 1})
    for project in sorted(_objects(location.get("projects", [])), key=lambda x: x.get("id", "")):
        if project.get("complete"):
            continue
        for resource in ("wood", "stone"):
            remaining = _number(project.get("requirements", {}).get(resource)) - _number(project.get("contributed", {}).get(resource))
            if remaining > 0 and _number(inventory.get(resource)) > 0:
                actions.append({"action": "build", "target": project["id"], "resource": resource,
                                "amount": min(transfer, int(remaining), int(inventory[resource]))})
    return actions


def _known_places(observation: dict, memories: list[dict]) -> dict[str, dict]:
    """Read only own directly observed facts; testimony is not a resource oracle."""
    actor = observation.get("agent", {}).get("id")
    places: dict[str, dict] = {}
    for memory in sorted(memories, key=lambda m: (m.get("tick", 0), m.get("id", ""))):
        if memory.get("kind") != "observation" or memory.get("actor_id", actor) != actor:
            continue
        provenance = memory.get("provenance", {})
        facts = provenance.get("observed_facts", {})
        loc = facts.get("location:" + str(actor))
        explicit = provenance.get("observed_location")
        if isinstance(explicit, dict):
            loc = explicit.get("id", loc)
        if not isinstance(loc, str):
            continue
        place = places.setdefault(loc, {"id": loc, "neighbors": [], "resources": {}, "projects": []})
        if isinstance(explicit, dict):
            for key in ("neighbors", "resources", "projects"):
                if key in explicit:
                    place[key] = copy.deepcopy(explicit[key])
        if isinstance(provenance.get("observed_neighbors"), list):
            place["neighbors"] = list(provenance["observed_neighbors"])
        if isinstance(provenance.get("observed_projects"), (list, dict)):
            place["projects"] = copy.deepcopy(provenance["observed_projects"])
        prefix = "resource:" + loc + ":"
        for key, value in facts.items():
            if key.startswith(prefix):
                place["resources"][key[len(prefix):]] = value
    current = observation.get("location", {})
    if isinstance(current.get("id"), str):
        places[current["id"]] = dict(current)
    return places


def _route(observation: dict, actions: list[dict], places: dict[str, dict], targets: set[str]) -> dict | None:
    start = observation.get("location", {}).get("id")
    queue = deque([(start, [])])
    seen = {start}
    moves = {a["target"]: a for a in actions if a["action"] == "move"}
    while queue:
        location, path = queue.popleft()
        if location in targets and path and path[0] in moves:
            return moves[path[0]]
        for neighbor in sorted(places.get(location, {}).get("neighbors", [])):
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append((neighbor, path + [neighbor]))
    return None


def _resource_move(observation: dict, actions: list[dict], places: dict[str, dict], resource: str) -> dict | None:
    targets = {key for key, place in places.items() if _number(place.get("resources", {}).get(resource)) > 0}
    route = _route(observation, actions, places, targets)
    if route:
        return route
    # This explicit authored lexical prior is visible in CONTROL_PROVENANCE.
    # It is a guess about names, not access to actual unseen resource counts.
    priors = {"food": ("orchard", "garden", "farm"),
              "water": ("spring", "well", "bank"),
              "wood": ("grove", "forest", "ridge"),
              "stone": ("quarry", "ridge", "bank")}
    moves = [a for a in actions if a["action"] == "move"]
    for name in priors.get(resource, ()):
        for action in moves:
            known = places.get(action["target"])
            if name in action["target"].lower() and (known is None or _number(known.get("resources", {}).get(resource)) > 0):
                return action
    for name in ("square", "camp", "crossroads"):
        for action in moves:
            if name in action["target"].lower():
                return action
    return None


def choose_action(observation: dict, policy: str = "cooperative", seed: int = 0,
                  memories: list[dict] | None = None) -> dict:
    """Select labelled control behaviour without files, world access or hidden state.

    Supply exactly cognitive['selected_memories'], after budget removal and
    ablation. Old calls remain valid with an empty memory list. Resource memories
    can be stale and proposals still require the world's independent validator.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown scripted control policy: {policy}")
    if not isinstance(observation, dict):
        raise TypeError("observation must be a dictionary")
    if policy in ("relay_witness", "relay_witness_v0", "relay_no_repair"):
        return relay_witness_action(observation, schedule_version=0 if policy == "relay_witness_v0" else 1,
                                    perform_repairs=policy != "relay_no_repair")
    memories = memories or []
    if not isinstance(memories, list) or any(not isinstance(m, dict) for m in memories):
        raise TypeError("memories must be a list of records")
    actions = candidate_actions(observation)
    if policy == "wait" or len(actions) == 1:
        return {"action": "wait"}
    generator = _rng(observation, seed, policy, memories)
    if policy == "random":
        return generator.choice(actions)
    agent = observation.get("agent", {})
    inventory = agent.get("inventory", {})
    needs = agent.get("needs", {})
    limits = observation.get("limits", {})
    places = _known_places(observation, memories)
    hunger_threshold = _number(limits.get("hunger_damage_threshold"), 8)
    thirst_threshold = _number(limits.get("thirst_damage_threshold"), 7)
    need_order = sorted((("food", "hunger", hunger_threshold, _number(limits.get("food_restore"), 3)),
                         ("water", "thirst", thirst_threshold, _number(limits.get("water_restore"), 4))),
                        key=lambda row: -_number(needs.get(row[1])) / max(1, row[2]))
    for resource, need, threshold, restore in need_order:
        # Save action budget through bounded batch consumption before the
        # public damage threshold. This is an authored scheduling heuristic,
        # not inferred model planning. It cannot exceed owned inventory.
        consume_trigger = min(2 * restore, max(1, threshold - 1))
        if _number(needs.get(need)) >= consume_trigger:
            for action in actions:
                if action["action"] == "consume" and action["resource"] == resource:
                    amount = min(int(_number(limits.get("max_transfer"), 3)),
                                 int(_number(inventory.get(resource))),
                                 max(1, math.ceil(_number(needs.get(need)) / max(1, restore))))
                    return {**action, "amount": amount}
    # Prioritise missing supplies before damage; known locations and the current
    # view have authority as observations, not guaranteed current remote truth.
    for resource, need, threshold, restore in need_order:
        if _number(inventory.get(resource)) < 1:
            for action in actions:
                if action["action"] == "gather" and action["resource"] == resource:
                    return action
            if _number(needs.get(need)) >= max(1, threshold - 4):
                move = _resource_move(observation, actions, places, resource)
                if move:
                    return move
    if policy == "cooperative":
        for promise in sorted(observation.get("commitments", []), key=lambda x: (x.get("deadline", 0), x.get("id", ""))):
            if promise.get("promisor") == agent.get("id") and promise.get("status") == "open":
                for action in actions:
                    if action["action"] == "give" and action["target"] == promise.get("recipient") and action["resource"] == promise.get("resource"):
                        return action
        for other in sorted(_objects(observation.get("visible_agents", [])), key=lambda x: x.get("id", "")):
            for resource, need, threshold, _ in need_order:
                if (_number(other.get("needs", {}).get(need)) >= threshold - 1
                        and _number(inventory.get(resource)) >= 2 and _number(needs.get(need)) < threshold - 3):
                    for action in actions:
                        if action["action"] == "give" and action["target"] == other.get("id") and action["resource"] == resource:
                            return action
        for action in actions:
            if action["action"] == "build":
                return action
        projects = [(loc, p) for loc, place in places.items() for p in _objects(place.get("projects", [])) if not p.get("complete")]
        for resource in ("wood", "stone"):
            destinations = {loc for loc, project in projects
                            if _number(project.get("requirements", {}).get(resource)) > _number(project.get("contributed", {}).get(resource))}
            if destinations and _number(inventory.get(resource)) >= 1:
                route = _route(observation, actions, places, destinations)
                if route:
                    return route
        # Stable role tie-break distributes material attempts without a world
        # oracle or resident-to-resident hidden coordination channel.
        resource_order = ["wood", "stone"]
        if int(hashlib.sha256(str(agent.get("id", "")).encode()).hexdigest(), 16) % 2:
            resource_order.reverse()
        for resource in resource_order:
            required = any(_number(p.get("requirements", {}).get(resource)) > _number(p.get("contributed", {}).get(resource)) for _, p in projects)
            if required and _number(inventory.get(resource)) < 3:
                for action in actions:
                    if action["action"] == "gather" and action["resource"] == resource:
                        return action
                move = _resource_move(observation, actions, places, resource)
                if move:
                    return move
    for resource, need, _, _ in need_order:
        if _number(inventory.get(resource)) < (4 if policy == "selfish" else 3):
            for action in actions:
                if action["action"] == "gather" and action["resource"] == resource:
                    return action
    for objective in agent.get("objectives", []):
        if objective.get("kind") == "stockpile" and not objective.get("complete"):
            resource = objective.get("resource")
            for action in actions:
                if action["action"] == "gather" and action["resource"] == resource:
                    return action
            move = _resource_move(observation, actions, places, resource)
            if move:
                return move
    moves = [a for a in actions if a["action"] == "move"]
    unknown = [a for a in moves if a["target"] not in places]
    return generator.choice(unknown or moves) if moves else {"action": "wait"}
