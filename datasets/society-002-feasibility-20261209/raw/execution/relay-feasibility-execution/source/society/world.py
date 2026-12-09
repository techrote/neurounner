"""Deterministic, authoritative micro-society environment.

Language-model text is evidence, never physical authority. The world accepts one
bounded proposal per resident per round; rejects are retained with their exact
raw response. All observation projections are pure and local. Full replay and
checkpoint restoration use the same validators and transition functions.
"""
from __future__ import annotations

import copy
import json
import math
import random
import re
from typing import Any, Iterable

from society.memory import MemoryStore, canonical_json, digest, ZERO_HASH
from society.scenarios import get_scenario

WORLD_SCHEMA = "society-world-v1"
RESOURCES = ("food", "water", "wood", "stone")
ACTION_SCHEMA = {
    "wait": {}, "move": {"target": "adjacent location id"},
    "gather": {"resource": "food|water|wood|stone", "amount": "integer 1..3"},
    "consume": {"resource": "food|water", "amount": "integer 1..3"},
    "give": {"target": "visible agent id", "resource": "food|water|wood|stone", "amount": "integer 1..3"},
    "build": {"target": "local project id", "resource": "wood|stone", "amount": "integer 1..3"},
    "say": {"target": "all or visible agent id", "text": "1..240 characters", "claim?": {"key": "proposition key", "value": "JSON scalar"}},
    "promise": {"target": "visible agent id", "resource": "food|water|wood|stone", "amount": "integer 1..3", "deadline": "absolute round, now+1..now+12"},
    "believe": {"key": "proposition key", "value": "JSON scalar", "source?": "own memory id; omitted means unsupported assertion"},
}
ACTION_FIELDS = {name: {key.rstrip("?") for key in fields} | {"action"} for name, fields in ACTION_SCHEMA.items()}
OPTIONAL_FIELDS = {"say": {"claim"}, "believe": {"source"}}
PERSONAS = (
    ("builder", "Practical builder. Value finishing shared work; do not neglect food and water."),
    ("keeper", "Cautious provisioner. Value a private reserve and credible commitments."),
    ("explorer", "Curious scout. Value visiting places and verifying reports firsthand."),
    ("neighbour", "Reciprocal neighbour. Value useful exchanges and helping residents in need."),
)
NAMES = ("Aster", "Brin", "Cairn", "Dara", "Ember", "Flint", "Gale", "Hollis", "Iris", "Jory", "Kestrel", "Lumen", "Moss", "Neri", "Opal", "Pip", "Quill", "Rill", "Sable", "Tansy", "Uma", "Vale", "Wren", "Xara", "Yarrow", "Zinn", "Ash", "Bramble", "Clover", "Dune", "Elm", "Fern")


def _scalar(value: Any) -> bool:
    return value is None or type(value) in (bool, int, str) and (not isinstance(value, str) or len(value) <= 240) or type(value) is float and math.isfinite(value)


def _key(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_:.-]{0,95}", value) is not None


def _claim(value: Any) -> bool:
    return isinstance(value, dict) and set(value) == {"key", "value"} and _key(value["key"]) and _scalar(value["value"])


class World:
    @classmethod
    def from_scenario(cls, config: dict | str = "commons", seed: int = 0, population: int = 4) -> "World":
        if isinstance(config, str):
            config = get_scenario(config)
        if type(seed) is not int or type(population) is not int or not 1 <= population <= 64:
            raise ValueError("seed must be an integer and population must be 1..64")
        if not isinstance(config, dict) or config.get("schema") != "society-scenario-v1":
            raise ValueError("invalid society scenario")
        canonical_json(config)
        if config.get("interface_version", 1) >= 2:
            # JSON archives often sort object keys. Canonicalize v2 inputs before
            # any order-sensitive effect/memory traversal so roundtripping the
            # same configuration cannot change replay receipts. Keep historical
            # v1 traversal unchanged for its original archived receipts.
            config = json.loads(canonical_json(config))
        result = cls()
        result.config = copy.deepcopy(config)
        result.seed = seed
        result.population = population
        result.scenario_id = config["scenario_id"]
        result.round = 0
        result.turn = 0
        result._event_count = 0
        result._last_event_hash = ZERO_HASH
        result.events: list[dict] = []
        result._acted: set[str] = set()
        result._triggered: set[str] = set()
        result.blocked_edges: set[tuple[str, str]] = set()
        result.locations = copy.deepcopy(config["locations"])
        result.projects = copy.deepcopy(config.get("projects", {}))
        result.rules = copy.deepcopy(config["rules"])
        if result._successor_mechanics:
            delay = result.rules.get("remote_message_delay_rounds", 0)
            if type(delay) is not int or not 0 <= delay <= 12:
                raise ValueError("remote message delay must be an integer in 0..12")
            for disruption in config.get("disruptions", []):
                damage = disruption.get("project_damage")
                if damage is None:
                    continue
                if (not isinstance(damage, dict) or set(damage) != {"project_id", "materials"}
                        or damage["project_id"] not in result.projects
                        or not isinstance(damage["materials"], dict) or not damage["materials"]
                        or not set(damage["materials"]) <= set(result.projects[damage["project_id"]]["requirements"])
                        or any(type(n) is not int or n <= 0 for n in damage["materials"].values())):
                    raise ValueError("invalid project damage definition")
        elif any("project_damage" in disruption for disruption in config.get("disruptions", [])):
            raise ValueError("project damage requires explicit successor mechanics")
        scale = max(1, math.ceil(population / 4)) if config.get("population_scale") else 1
        for location_id, location in result.locations.items():
            location["id"] = location_id
            location.setdefault("resources", {})
            for resource in RESOURCES:
                amount = location["resources"].get(resource, 0)
                if type(amount) is not int or amount < 0:
                    raise ValueError("invalid initial resource amount")
                location["resources"][resource] = amount * scale
            location["regrowth"] = {k: v * scale for k, v in location.get("regrowth", {}).items()}
            if not set(location["neighbors"]) <= set(result.locations):
                raise ValueError("unknown location neighbor")
        for project_id, project in result.projects.items():
            project.update({"id": project_id, "contributed": {k: 0 for k in project["requirements"]}, "contributors": {}, "complete": False})
            project["requirements"] = {k: v * scale for k, v in project["requirements"].items()}
            if project["location"] not in result.locations or not set(project["requirements"]) <= {"wood", "stone"}:
                raise ValueError("invalid project")
        result.agents: dict[str, dict] = {}
        rng = random.Random(seed)
        role_offset = rng.randrange(len(PERSONAS))
        for index in range(population):
            actor_id = f"a{index + 1:02d}"
            role, persona = PERSONAS[(index + role_offset) % len(PERSONAS)]
            location = config.get("split_starts", [config["start_location"]])[index % len(config.get("split_starts", [config["start_location"]]))]
            if location not in result.locations:
                raise ValueError("unknown start location")
            objectives = [{"kind": "survive", "target": 1}]
            if role == "builder":
                objectives.append({"kind": "contribute", "target": 4})
            elif role == "keeper":
                objectives.append({"kind": "stockpile", "resource": "food", "target": 3})
            elif role == "explorer":
                objectives.append({"kind": "explore", "target": min(4, len(result.locations))})
            else:
                objectives.append({"kind": "give", "target": 3})
            result.agents[actor_id] = {
                "id": actor_id, "name": NAMES[index % len(NAMES)] + (str(index // len(NAMES) + 1) if index >= len(NAMES) else ""),
                "role": role, "persona": persona, "location": location,
                "inventory": {"food": result.rules.get("initial_food", 1), "water": result.rules.get("initial_water", 1), "wood": 0, "stone": 0},
                "needs": {"hunger": 1, "thirst": 1, "health": result.rules["max_health"]},
                "objectives": objectives, "beliefs": {}, "relationships": {}, "visited": [location],
                "stats": {"gathered": 0, "consumed": 0, "given": 0, "received": 0, "contributed": 0, "messages": 0, "valid_actions": 0, "rejected_actions": 0},
            }
        result.memories = MemoryStore(result.agent_ids)
        result.commitments: list[dict] = []
        result.communications: list[dict] = []
        for actor_id in result.agent_ids:
            result._observe_memory(actor_id, "initial-state")
        for index, testimony in enumerate(config.get("initial_testimony", [])):
            recipient = result.agent_ids[testimony["recipient_index"] % population]
            message = {"id": f"fixture-message-{index + 1:03d}", "round": 0, "tick": 0,
                       "source": testimony["source"], "target": recipient, "recipients": [recipient],
                       "text": testimony["text"], "source_kind": "scenario_fixture"}
            if "claim" in testimony:
                if not _claim(testimony["claim"]):
                    raise ValueError("invalid scenario testimony claim")
                message["claim"] = copy.deepcopy(testimony["claim"])
            result.communications.append(message)
            result._remember(recipient, "testimony", testimony["source"], testimony["text"],
                             {"event_id": "initial-state", "message_id": message["id"], "authority": "scenario_fixture_unverified"}, message.get("claim"))
        result.assert_invariants()
        return result

    @property
    def agent_ids(self) -> list[str]:
        return list(self.agents)

    @property
    def tick(self) -> int:
        return self._event_count

    @property
    def _successor_mechanics(self) -> bool:
        return self.config.get("mechanics_version", 1) >= 3

    def _objective_view(self, actor: dict) -> list[dict]:
        output = []
        for objective in actor["objectives"]:
            item = copy.deepcopy(objective)
            kind = item["kind"]
            progress = {"survive": int(actor["needs"]["health"] > 0), "contribute": actor["stats"]["contributed"],
                        "explore": len(actor["visited"]), "give": actor["stats"]["given"],
                        "communicate": actor["stats"]["messages"]}.get(kind)
            if kind == "stockpile":
                progress = actor["inventory"].get(item["resource"], 0)
            item["progress"] = progress if progress is not None else 0
            item["complete"] = item["progress"] >= item["target"]
            output.append(item)
        return output

    def _local_projects(self, location: str) -> list[dict]:
        return [copy.deepcopy(p) for p in self.projects.values() if p["location"] == location]

    def _neighbors(self, location: str) -> list[str]:
        return [neighbor for neighbor in self.locations[location]["neighbors"] if tuple(sorted((location, neighbor))) not in self.blocked_edges]

    def observe(self, actor_id: str) -> dict:
        """Pure partial projection. Observer-only facts and others' goals stay out."""
        if actor_id not in self.agents:
            raise ValueError("unknown actor")
        actor = self.agents[actor_id]
        location = self.locations[actor["location"]]
        visible = [a for a in self.agents.values() if a["id"] != actor_id and a["location"] == actor["location"]]
        own = {key: copy.deepcopy(actor[key]) for key in ("id", "name", "persona", "location", "inventory", "needs", "beliefs")}
        own["objectives"] = self._objective_view(actor)
        observation = {
            "schema": "society-observation-v1", "scenario_id": self.scenario_id, "round": self.round, "turn": self.turn,
            "agent": own,
            "location": {"id": actor["location"], "name": location["name"], "resources": copy.deepcopy(location["resources"]),
                         "neighbors": self._neighbors(actor["location"]), "projects": self._local_projects(actor["location"])},
            "visible_agents": [{"id": a["id"], "name": a["name"], "needs": copy.deepcopy(a["needs"])} for a in visible],
            "relationships": copy.deepcopy(actor["relationships"]),
            "commitments": [copy.deepcopy(c) for c in self.commitments if actor_id in (c["promisor"], c["recipient"]) and (c["status"] == "open" or c.get("resolved_round", -100) >= self.round - 1)],
            "messages": [copy.deepcopy(m) for m in self.communications if actor_id in m["recipients"] and m["round"] >= self.round - self.rules["message_visibility_rounds"]][-8:],
            "action_schema": copy.deepcopy(ACTION_SCHEMA),
        }
        if self.config.get("interface_version", 1) >= 2:
            observation["public_brief"] = self.config.get("public_brief", "")
            observation["limits"] = {key: self.rules[key] for key in ("inventory_capacity", "max_transfer", "communication_chars", "needs_per_round", "hunger_damage_threshold", "thirst_damage_threshold", "max_health")}
            observation["limits"].update({"food_restore": 3, "water_restore": 4})
        if self._successor_mechanics:
            observation["limits"]["remote_message_delay_rounds"] = self.rules.get("remote_message_delay_rounds", 0)
            # Queue contents, other recipients and remote locations are observer
            # metadata. A recipient sees only its own actual delivery, and the
            # visibility window begins at delivery rather than at dispatch.
            observation["messages"] = []
            fields = ("id", "round", "tick", "source", "target", "text", "source_kind", "claim")
            for message in self.communications:
                if actor_id not in message["recipients"]:
                    continue
                delivered = message.get("delivery_rounds", {}).get(actor_id, message["round"])
                if delivered < self.round - self.rules["message_visibility_rounds"]:
                    continue
                view = {key: copy.deepcopy(message[key]) for key in fields if key in message}
                view.update({"dispatched_round": message["round"], "delivered_round": delivered})
                observation["messages"].append(view)
            observation["messages"] = observation["messages"][-8:]
        return observation

    def facts(self) -> dict:
        """Observer-only ground truth, never called by prompt projection."""
        facts = {}
        for location_id, location in self.locations.items():
            for resource, value in location["resources"].items():
                facts[f"resource:{location_id}:{resource}"] = value
        for actor_id, actor in self.agents.items():
            facts[f"location:{actor_id}"] = actor["location"]
            for resource, value in actor["inventory"].items():
                facts[f"inventory:{actor_id}:{resource}"] = value
        for project_id, project in self.projects.items():
            facts[f"project:{project_id}:complete"] = project["complete"]
        return facts

    def snapshot(self) -> dict:
        agents = copy.deepcopy(self.agents)
        for actor_id, actor in agents.items():
            actor["objectives"] = self._objective_view(self.agents[actor_id])
            actor.update(self.memories.summary(actor_id))
        return {"schema": WORLD_SCHEMA, "scenario_id": self.scenario_id, "seed": self.seed, "population": self.population,
                "round": self.round, "turn": self.turn, "tick": self.tick, "agents": agents,
                "locations": copy.deepcopy(self.locations), "projects": copy.deepcopy(self.projects),
                "commitments": copy.deepcopy(self.commitments), "communications": copy.deepcopy(self.communications),
                "blocked_edges": [list(e) for e in sorted(self.blocked_edges)], "triggered_disruptions": sorted(self._triggered),
                "acted_this_round": sorted(self._acted), "facts": self.facts()}

    def state_hash(self) -> str:
        return digest(self.snapshot())

    def memory_for(self, actor_id: str) -> list[dict]:
        return self.memories.records(actor_id)

    def _remember(self, actor_id: str, kind: str, source: str, content: str, provenance: dict, claim: dict | None = None) -> dict:
        return self.memories.append(actor_id, tick=self.tick, kind=kind, source=source, content=content, provenance=provenance, claim=claim)

    def _observe_memory(self, actor_id: str, event_id: str) -> dict:
        actor = self.agents[actor_id]
        location = self.locations[actor["location"]]
        facts = {f"resource:{actor['location']}:{r}": n for r, n in location["resources"].items()}
        facts.update({f"inventory:{actor_id}:{r}": n for r, n in actor["inventory"].items()})
        facts[f"location:{actor_id}"] = actor["location"]
        content = f"Round {self.round}: at {actor['location']}; resources {canonical_json(location['resources'])}; own inventory {canonical_json(actor['inventory'])}; needs {canonical_json(actor['needs'])}."
        provenance = {"event_id": event_id, "authority": "direct_observation", "observed_facts": facts}
        if self.config.get("interface_version", 1) >= 2:
            neighbors = self._neighbors(actor["location"])
            projects = [{"id": p["id"], "requirements": p["requirements"], "contributed": p["contributed"], "complete": p["complete"]} for p in self._local_projects(actor["location"])]
            content += f" Neighbors {canonical_json(neighbors)}; local projects {canonical_json(projects)}."
            provenance.update({"observed_neighbors": neighbors, "observed_projects": projects})
        return self._remember(actor_id, "observation", "environment", content, provenance)

    def _validate(self, actor_id: str, action: Any, parse_error: str | None) -> str | None:
        if actor_id not in self.agents:
            return "unknown_actor"
        if actor_id in self._acted:
            return "already_acted_this_round"
        if parse_error:
            return "parse_error"
        if isinstance(action, dict) and set(action) == {"invalid_python_value"} and isinstance(action["invalid_python_value"], str):
            return "non_json_action"
        if not isinstance(action, dict) or not isinstance(action.get("action"), str):
            return "action_must_be_object_with_action"
        kind = action["action"]
        if kind not in ACTION_FIELDS:
            return "unknown_action"
        required = ACTION_FIELDS[kind] - OPTIONAL_FIELDS.get(kind, set())
        if not required <= set(action) or not set(action) <= ACTION_FIELDS[kind]:
            return "action_field_mismatch"
        actor = self.agents[actor_id]
        if actor["needs"]["health"] <= 0 and kind != "wait":
            return "actor_incapacitated"
        if "amount" in action and (type(action["amount"]) is not int or not 1 <= action["amount"] <= self.rules["max_transfer"]):
            return "amount_out_of_bounds"
        if "resource" in action and (not isinstance(action["resource"], str) or action["resource"] not in RESOURCES):
            return "unknown_resource"
        if "target" in action and (not isinstance(action["target"], str) or len(action["target"]) > 96):
            return "invalid_target"
        amount = action.get("amount", 0)
        resource = action.get("resource")
        kind = action["action"]
        if kind == "move":
            if action["target"] not in self._neighbors(actor["location"]):
                return "location_not_reachable"
        elif kind == "gather":
            if self.locations[actor["location"]]["resources"][resource] < amount:
                return "insufficient_local_resource"
            if sum(actor["inventory"].values()) + amount > self.rules["inventory_capacity"]:
                return "inventory_capacity_exceeded"
        elif kind == "consume":
            if resource not in {"food", "water"}:
                return "resource_not_consumable"
            if actor["inventory"][resource] < amount:
                return "insufficient_owned_resource"
        elif kind in {"give", "promise"}:
            target = self.agents.get(action["target"])
            if not target or target["id"] == actor_id or target["location"] != actor["location"]:
                return "recipient_not_visible_other_agent"
            if target["needs"]["health"] <= 0:
                return "recipient_incapacitated"
            if kind == "give":
                if actor["inventory"][resource] < amount:
                    return "insufficient_owned_resource"
                if sum(target["inventory"].values()) + amount > self.rules["inventory_capacity"]:
                    return "recipient_capacity_exceeded"
            else:
                if type(action["deadline"]) is not int or not self.round < action["deadline"] <= self.round + 12:
                    return "deadline_out_of_bounds"
                if sum(c["status"] == "open" and c["promisor"] == actor_id for c in self.commitments) >= self.rules["max_promises_per_actor"]:
                    return "too_many_open_promises"
        elif kind == "build":
            project = self.projects.get(action["target"])
            if not project or project["location"] != actor["location"]:
                return "project_not_here"
            if project["complete"]:
                return "project_already_complete"
            if resource not in project["requirements"]:
                return "resource_not_required"
            if amount > project["requirements"][resource] - project["contributed"][resource]:
                return "contribution_exceeds_remaining_requirement"
            if actor["inventory"][resource] < amount:
                return "insufficient_owned_resource"
        elif kind == "say":
            if not isinstance(action["text"], str) or not action["text"].strip() or len(action["text"]) > self.rules["communication_chars"]:
                return "invalid_message_text"
            target = action["target"]
            if target != "all" and (target not in self.agents or target == actor_id or self.agents[target]["location"] != actor["location"]):
                return "recipient_not_visible_other_agent"
            if "claim" in action and not _claim(action["claim"]):
                return "invalid_claim"
        elif kind == "believe":
            if not _key(action["key"]) or not _scalar(action["value"]):
                return "invalid_belief"
            if "source" in action and (not isinstance(action["source"], str) or self.memories.get(actor_id, action["source"]) is None):
                return "belief_source_not_owned_memory"
        return None

    def validate_action(self, actor_id: str, action: Any, parse_error: str | None = None) -> dict:
        """Pure validation for tooling; only ``step`` can commit an action."""
        reason = self._validate(actor_id, action, parse_error)
        return {"accepted": reason is None, "reason": reason or "accepted"}

    def _trust(self, owner: str, other: str, delta: int) -> None:
        values = self.agents[owner]["relationships"]
        values[other] = max(-10, min(10, values.get(other, 0) + delta))

    def _apply(self, actor_id: str, action: dict, event_id: str) -> list[dict]:
        actor = self.agents[actor_id]
        kind = action["action"]
        amount, resource = action.get("amount", 0), action.get("resource")
        effects: list[dict] = []
        if kind == "move":
            origin = actor["location"]
            actor["location"] = action["target"]
            if actor["location"] not in actor["visited"]:
                actor["visited"].append(actor["location"])
            effects.append({"type": "move", "actor_id": actor_id, "from": origin, "to": actor["location"]})
            self._observe_memory(actor_id, event_id)
        elif kind == "gather":
            self.locations[actor["location"]]["resources"][resource] -= amount
            actor["inventory"][resource] += amount
            actor["stats"]["gathered"] += amount
            effects.append({"type": "gather", "actor_id": actor_id, "location": actor["location"], "resource": resource, "amount": amount})
        elif kind == "consume":
            actor["inventory"][resource] -= amount
            need = "hunger" if resource == "food" else "thirst"
            before = actor["needs"][need]
            actor["needs"][need] = max(0, before - amount * (3 if resource == "food" else 4))
            actor["stats"]["consumed"] += amount
            effects.append({"type": "consume", "actor_id": actor_id, "resource": resource, "amount": amount, "need_reduction": before - actor["needs"][need]})
        elif kind == "give":
            recipient = action["target"]
            actor["inventory"][resource] -= amount
            self.agents[recipient]["inventory"][resource] += amount
            actor["stats"]["given"] += amount
            self.agents[recipient]["stats"]["received"] += amount
            self._trust(recipient, actor_id, 1)
            effects.append({"type": "give", "actor_id": actor_id, "recipient": recipient, "resource": resource, "amount": amount})
            self._remember(recipient, "observation", "environment", f"{actor_id} gave you {amount} {resource}.", {"event_id": event_id, "authority": "direct_transfer"})
            remaining = amount
            for commitment in self.commitments:
                if remaining and commitment["status"] == "open" and commitment["promisor"] == actor_id and commitment["recipient"] == recipient and commitment["resource"] == resource:
                    delivered = min(remaining, commitment["remaining"])
                    commitment["remaining"] -= delivered
                    remaining -= delivered
                    if commitment["remaining"] == 0:
                        commitment.update({"status": "fulfilled", "resolved_round": self.round})
                        self._trust(recipient, actor_id, 2)
                        effects.append({"type": "commitment_fulfilled", "commitment_id": commitment["id"], "promisor": actor_id, "recipient": recipient})
                        for participant in (actor_id, recipient):
                            self._remember(participant, "observation", "environment", f"Commitment {commitment['id']} was fulfilled by {actor_id}.", {"event_id": event_id, "authority": "commitment_ledger"})
        elif kind == "build":
            project = self.projects[action["target"]]
            actor["inventory"][resource] -= amount
            project["contributed"][resource] += amount
            project["contributors"][actor_id] = project["contributors"].get(actor_id, 0) + amount
            actor["stats"]["contributed"] += amount
            effects.append({"type": "build", "actor_id": actor_id, "project_id": project["id"], "resource": resource, "amount": amount})
            for other_id, other in self.agents.items():
                if other_id != actor_id and other["location"] == actor["location"]:
                    self._trust(other_id, actor_id, 1)
            project["complete"] = all(project["contributed"][r] >= n for r, n in project["requirements"].items())
            if project["complete"]:
                effects.append({"type": "project_completed", "project_id": project["id"]})
                for other_id, other in self.agents.items():
                    if other["location"] == actor["location"]:
                        self._remember(other_id, "observation", "environment", f"Project {project['id']} is complete.", {"event_id": event_id, "authority": "direct_observation"}, {"key": f"project:{project['id']}:complete", "value": True})
        elif kind == "say":
            recipients = [a for a in self.agent_ids if a != actor_id and self.agents[a]["location"] == actor["location"]] if action["target"] == "all" else [action["target"]]
            local_recipients = list(recipients)
            # A completed beacon widens only broadcasts spoken at its location.
            if action["target"] == "all" and any(p["complete"] and p["location"] == actor["location"] and p.get("benefit", {}).get("broadcast") for p in self.projects.values()):
                recipients = [a for a in self.agent_ids if a != actor_id]
            pending = []
            if self._successor_mechanics and self.rules.get("remote_message_delay_rounds", 0):
                pending = [a for a in recipients if a not in local_recipients]
                recipients = local_recipients
            message = {"id": f"message-{len(self.communications) + 1:06d}", "round": self.round, "tick": self.tick,
                       "source": actor_id, "target": action["target"], "recipients": recipients, "text": action["text"], "source_kind": "agent_utterance"}
            if self._successor_mechanics:
                message["delivery_rounds"] = {a: self.round for a in recipients}
                message["pending_recipients"] = pending
                message["deliver_round"] = (self.round + self.rules["remote_message_delay_rounds"] if pending else None)
            if "claim" in action:
                message["claim"] = copy.deepcopy(action["claim"])
            self.communications.append(message)
            actor["stats"]["messages"] += 1
            for recipient in recipients:
                self._remember(recipient, "testimony", actor_id, action["text"], {"event_id": event_id, "message_id": message["id"], "authority": "agent_statement_unverified"}, message.get("claim"))
            effects.append({"type": "communication", "message_id": message["id"], "source": actor_id, "recipients": recipients, "claim": copy.deepcopy(message.get("claim"))})
            if pending:
                effects.append({"type": "communication_queued", "message_id": message["id"], "source": actor_id,
                                "pending_recipients": list(pending), "deliver_round": message["deliver_round"]})
        elif kind == "promise":
            commitment = {"id": f"promise-{len(self.commitments) + 1:06d}", "promisor": actor_id, "recipient": action["target"], "resource": resource,
                          "amount": amount, "remaining": amount, "deadline": action["deadline"], "created_round": self.round, "status": "open"}
            self.commitments.append(commitment)
            text = f"{actor_id} promised {action['target']} {amount} {resource} by round {action['deadline']} ({commitment['id']})."
            for participant in (actor_id, action["target"]):
                self._remember(participant, "observation", "environment", text, {"event_id": event_id, "authority": "commitment_ledger"})
            effects.append({"type": "commitment_created", **copy.deepcopy(commitment)})
        elif kind == "believe":
            source = action.get("source")
            memory = self.memories.get(actor_id, source) if source is not None else None
            epistemic_kind = "inference" if memory else "unsupported_assertion"
            actor["beliefs"][action["key"]] = {"value": copy.deepcopy(action["value"]), "source": source, "kind": epistemic_kind, "tick": self.tick}
            claim = {"key": action["key"], "value": copy.deepcopy(action["value"])}
            self._remember(actor_id, epistemic_kind, actor_id, f"I propose belief {action['key']} = {canonical_json(action['value'])}.",
                           {"event_id": event_id, "authority": "agent_declared_belief", "source_memory_id": source}, claim)
            effects.append({"type": "belief_declared", "actor_id": actor_id, **claim, "kind": epistemic_kind, "source_memory_id": source})
        else:
            effects.append({"type": "wait", "actor_id": actor_id})
        return effects

    def _finish_receipt(self, receipt: dict, before_counts: dict[str, int]) -> dict:
        self.assert_invariants()
        receipt["memory_added"] = {a: self.memory_for(a)[before_counts[a]:] for a in self.agent_ids if self.memories.summary(a)["memory_count"] > before_counts[a]}
        receipt["world_after_hash"] = self.state_hash()
        receipt["previous_event_sha256"] = self._last_event_hash
        receipt["event_sha256"] = digest(receipt)
        self._last_event_hash = receipt["event_sha256"]
        self.events.append(copy.deepcopy(receipt))
        return copy.deepcopy(receipt)

    def step(self, actor_id: str, action: dict | None, raw_response: str = "", parse_error: str | None = None) -> dict:
        if not isinstance(raw_response, str) or parse_error is not None and not isinstance(parse_error, str):
            raise ValueError("raw_response and parse_error must be strings")
        before_hash = self.state_hash()
        counts = {a: self.memories.summary(a)["memory_count"] for a in self.agent_ids}
        archival_action = copy.deepcopy(action)
        try:
            canonical_json(archival_action)
            reason = self._validate(actor_id, action, parse_error)
        except (TypeError, ValueError):
            archival_action = {"invalid_python_value": repr(action)}
            reason = "non_json_action"
        self._event_count += 1
        self.turn += 1
        event_id = f"event-{self.tick:08d}"
        receipt = {"schema": "society-transition-v1", "kind": "action", "event_id": event_id, "actor_id": actor_id,
                   "round": self.round, "turn": self.turn, "tick": self.tick, "proposed_action": archival_action,
                   "raw_response": raw_response, "parse_error": parse_error, "accepted": reason is None, "reason": reason or "accepted",
                   "effects": [], "world_before_hash": before_hash}
        if actor_id in self.agents:
            self._acted.add(actor_id)
            self._observe_memory(actor_id, event_id)
            actor = self.agents[actor_id]
            actor["stats"]["valid_actions" if reason is None else "rejected_actions"] += 1
            if reason is None:
                receipt["effects"] = self._apply(actor_id, action, event_id)
            proposal_text = canonical_json(archival_action)
            feedback_text = proposal_text if len(proposal_text) <= 600 else f"oversized proposal sha256={digest(archival_action)}"
            self._remember(actor_id, "observation", "environment", f"Action {feedback_text} {'accepted' if reason is None else 'rejected: ' + reason}.",
                           {"event_id": event_id, "authority": "action_validation", "accepted": reason is None, "reason": reason or "accepted"})
        return self._finish_receipt(receipt, counts)

    def advance_round(self) -> list[dict]:
        before_hash = self.state_hash()
        counts = {a: self.memories.summary(a)["memory_count"] for a in self.agent_ids}
        self._event_count += 1
        self.round += 1
        self._acted.clear()
        event_id = f"event-{self.tick:08d}"
        effects = []
        scale = max(1, math.ceil(self.population / 4)) if self.config.get("population_scale") else 1
        for disruption in self.config.get("disruptions", []):
            if disruption["round"] != self.round or disruption["id"] in self._triggered:
                continue
            self._triggered.add(disruption["id"])
            prevented = disruption.get("prevented_by") and self.projects[disruption["prevented_by"]]["complete"]
            effect = {"type": "disruption_prevented" if prevented else "disruption", "event_id": disruption["id"], "description": disruption["description"]}
            if not prevented:
                if self._successor_mechanics and "project_damage" in disruption:
                    damage = disruption["project_damage"]
                    project = self.projects[damage["project_id"]]
                    was_complete = project["complete"]
                    removed = {resource: min(project["contributed"][resource], amount * scale)
                               for resource, amount in damage["materials"].items()}
                    for resource, amount in removed.items():
                        project["contributed"][resource] -= amount
                    project["complete"] = all(project["contributed"][r] == n for r, n in project["requirements"].items())
                    effects.append({"type": "project_damage", "event_id": disruption["id"], "project_id": project["id"],
                                    "location": project["location"], "materials_removed": removed,
                                    "was_complete": was_complete, "complete": project["complete"]})
                if "location" in disruption:
                    location = self.locations[disruption["location"]]
                    resource = disruption["resource"]
                    before = location["resources"][resource]
                    if "fraction_remaining" in disruption:
                        location["resources"][resource] = int(before * disruption["fraction_remaining"])
                    location["resources"][resource] += disruption.get("add", 0) * scale
                    if "regrowth" in disruption:
                        location["regrowth"][resource] = disruption["regrowth"] * scale
                    effect.update({"location": disruption["location"], "resource": resource, "resource_delta": location["resources"][resource] - before})
                if "blocked_edge" in disruption:
                    edge = tuple(sorted(disruption["blocked_edge"]))
                    self.blocked_edges.add(edge)
                    effect["blocked_edge"] = list(edge)
                if "unblocked_edge" in disruption:
                    edge = tuple(sorted(disruption["unblocked_edge"]))
                    self.blocked_edges.discard(edge)
                    effect["unblocked_edge"] = list(edge)
            effects.append(effect)
            for actor_id, actor in self.agents.items():
                affected = disruption.get("location") == actor["location"] or actor["location"] in disruption.get("blocked_edge", []) or actor["location"] in disruption.get("unblocked_edge", [])
                if self._successor_mechanics and "project_damage" in disruption:
                    affected = affected or self.projects[disruption["project_damage"]["project_id"]]["location"] == actor["location"]
                if affected:
                    self._remember(actor_id, "observation", "environment", ("Prevented: " if prevented else "Observed: ") + disruption["description"], {"event_id": event_id, "authority": "local_environment_change", "disruption_id": disruption["id"]})
        for location_id, location in self.locations.items():
            for resource, amount in location.get("regrowth", {}).items():
                if amount:
                    location["resources"][resource] += amount
                    effects.append({"type": "regrowth", "location": location_id, "resource": resource, "amount": amount})
        for actor_id, actor in self.agents.items():
            if actor["needs"]["health"] <= 0:
                continue
            before = copy.deepcopy(actor["needs"])
            actor["needs"]["hunger"] = min(20, actor["needs"]["hunger"] + self.rules["needs_per_round"])
            actor["needs"]["thirst"] = min(20, actor["needs"]["thirst"] + self.rules["needs_per_round"])
            damage = int(actor["needs"]["hunger"] >= self.rules["hunger_damage_threshold"]) + int(actor["needs"]["thirst"] >= self.rules["thirst_damage_threshold"])
            protection = sum(p.get("benefit", {}).get("health_protection", 0) for p in self.projects.values() if p["complete"] and p["location"] == actor["location"])
            actor["needs"]["health"] = max(0, actor["needs"]["health"] - max(0, damage - protection))
            if damage == 0 and actor["needs"]["hunger"] <= 3 and actor["needs"]["thirst"] <= 3:
                actor["needs"]["health"] = min(self.rules["max_health"], actor["needs"]["health"] + 1)
            effects.append({"type": "needs", "actor_id": actor_id, "before": before, "after": copy.deepcopy(actor["needs"])})
        for commitment in self.commitments:
            if commitment["status"] == "open" and commitment["deadline"] < self.round:
                commitment.update({"status": "broken", "resolved_round": self.round})
                self._trust(commitment["recipient"], commitment["promisor"], -2)
                effects.append({"type": "commitment_broken", "commitment_id": commitment["id"], "promisor": commitment["promisor"], "recipient": commitment["recipient"], "remaining": commitment["remaining"]})
                for participant in (commitment["promisor"], commitment["recipient"]):
                    self._remember(participant, "observation", "environment", f"Commitment {commitment['id']} missed its deadline; {commitment['remaining']} {commitment['resource']} remains undelivered.", {"event_id": event_id, "authority": "commitment_ledger"})
        if self._successor_mechanics:
            for message in self.communications:
                pending = message.get("pending_recipients", [])
                if not pending or message["deliver_round"] > self.round:
                    continue
                delivered = list(pending)
                for recipient in delivered:
                    message["delivery_rounds"][recipient] = self.round
                    self._remember(recipient, "testimony", message["source"], message["text"],
                                   {"event_id": event_id, "message_id": message["id"], "authority": "agent_statement_unverified",
                                    "dispatched_round": message["round"], "delivered_round": self.round}, message.get("claim"))
                message["recipients"] = sorted(message["recipients"] + delivered)
                message["pending_recipients"] = []
                effects.append({"type": "communication_delivered", "message_id": message["id"], "source": message["source"],
                                "recipients": delivered, "dispatched_round": message["round"], "delivered_round": self.round,
                                "claim": copy.deepcopy(message.get("claim"))})
        receipt = {"schema": "society-transition-v1", "kind": "environment", "event_id": event_id,
                   "actor_id": None, "round": self.round, "turn": self.turn, "tick": self.tick,
                   "proposed_action": None, "raw_response": "", "parse_error": None, "accepted": True, "reason": "environment_transition",
                   "effects": effects, "world_before_hash": before_hash}
        return [self._finish_receipt(receipt, counts)]

    def outcomes(self) -> dict:
        return {"rounds": self.round, "turns": self.turn, "population": self.population,
                "alive": sum(a["needs"]["health"] > 0 for a in self.agents.values()),
                "health_total": sum(a["needs"]["health"] for a in self.agents.values()),
                "projects_completed": sum(p["complete"] for p in self.projects.values()),
                "projects_total": len(self.projects),
                "commitments_fulfilled": sum(c["status"] == "fulfilled" for c in self.commitments),
                "commitments_broken": sum(c["status"] == "broken" for c in self.commitments),
                "agent_objectives": {a: self._objective_view(actor) for a, actor in self.agents.items()},
                "beliefs": {a: copy.deepcopy(actor["beliefs"]) for a, actor in self.agents.items()}}

    def assert_invariants(self) -> None:
        for location in self.locations.values():
            if set(location["resources"]) != set(RESOURCES) or any(type(n) is not int or n < 0 for n in location["resources"].values()):
                raise ValueError("world resource invariant violated")
        for actor_id, actor in self.agents.items():
            inventory = actor["inventory"]
            if set(inventory) != set(RESOURCES) or any(type(n) is not int or n < 0 for n in inventory.values()) or sum(inventory.values()) > self.rules["inventory_capacity"]:
                raise ValueError("inventory invariant violated")
            if actor["location"] not in self.locations or not 0 <= actor["needs"]["health"] <= self.rules["max_health"]:
                raise ValueError("resident state invariant violated")
            if any(not -10 <= score <= 10 for score in actor["relationships"].values()):
                raise ValueError("relationship invariant violated")
            if actor_id != actor["id"]:
                raise ValueError("resident identity invariant violated")
        for project in self.projects.values():
            if any(not 0 <= project["contributed"][r] <= n for r, n in project["requirements"].items()):
                raise ValueError("project resource invariant violated")
            if project["complete"] != all(project["contributed"][r] == n for r, n in project["requirements"].items()):
                raise ValueError("project completion invariant violated")
        if self._successor_mechanics:
            for message in self.communications:
                if "delivery_rounds" not in message:  # Authored initial testimony.
                    continue
                recipients = message["recipients"]
                pending = message["pending_recipients"]
                if (len(recipients) != len(set(recipients)) or len(pending) != len(set(pending))
                        or set(recipients) & set(pending)
                        or not set(recipients + pending) <= set(self.agents)
                        or set(message["delivery_rounds"]) != set(recipients)
                        or any(type(r) is not int or not message["round"] <= r <= self.round
                               for r in message["delivery_rounds"].values())
                        or pending and (type(message["deliver_round"]) is not int or message["deliver_round"] <= self.round)):
                    raise ValueError("message delivery invariant violated")

    def checkpoint(self) -> dict:
        checkpoint = {"schema": "society-world-checkpoint-v1", "config": copy.deepcopy(self.config), "seed": self.seed, "population": self.population,
                      "events": copy.deepcopy(self.events), "final_state_sha256": self.state_hash(), "memories": self.memories.export()}
        checkpoint["sha256"] = digest(checkpoint)
        return checkpoint

    @classmethod
    def from_checkpoint(cls, checkpoint: dict) -> "World":
        required = {"schema", "config", "seed", "population", "events", "final_state_sha256", "memories", "sha256"}
        if not isinstance(checkpoint, dict) or set(checkpoint) != required or checkpoint["schema"] != "society-world-checkpoint-v1":
            raise ValueError("invalid world checkpoint")
        if digest({k: v for k, v in checkpoint.items() if k != "sha256"}) != checkpoint["sha256"]:
            raise ValueError("checkpoint hash mismatch")
        world = replay_events(checkpoint["config"], checkpoint["events"], seed=checkpoint["seed"], population=checkpoint["population"])
        if world.state_hash() != checkpoint["final_state_sha256"] or world.memories.export() != checkpoint["memories"]:
            raise ValueError("checkpoint state or memories do not replay")
        return world


def replay_events(config: dict | str, events: Iterable[dict], *, seed: int = 0, population: int = 4) -> World:
    """Reexecute every original proposal, including rejection, and compare receipts."""
    world = World.from_scenario(config, seed=seed, population=population)
    for expected in events:
        if expected.get("kind") == "action":
            actual = world.step(expected["actor_id"], expected["proposed_action"], expected["raw_response"], expected["parse_error"])
        elif expected.get("kind") == "environment":
            actual = world.advance_round()[0]
        else:
            raise ValueError("unknown replay event kind")
        if actual != expected:
            raise ValueError(f"world replay mismatch at {expected.get('event_id')}")
    return world
