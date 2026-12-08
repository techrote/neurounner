"""Authored experimental environments; no model behaviour is scripted here."""
from __future__ import annotations

import copy

SCENARIO_IDS = ("commons", "crossroads", "storm")


def _location(name: str, neighbors: list[str], food: int = 0, water: int = 0,
              wood: int = 0, stone: int = 0, regrowth: dict | None = None) -> dict:
    return {"name": name, "neighbors": neighbors,
            "resources": {"food": food, "water": water, "wood": wood, "stone": stone},
            "regrowth": regrowth or {}}


def get_scenario(name: str = "commons") -> dict:
    """Return a fresh JSON-compatible definition, independent of world state."""
    if name == "commons":
        config = {
            "schema": "society-scenario-v1", "scenario_id": "commons",
            "description": "Scarce shared food, distributed materials, a communal shelter and a mid-run drought.",
            "start_location": "square", "population_scale": True,
            "locations": {
                "square": _location("Common square", ["orchard", "quarry", "spring"], food=2, water=2, wood=2),
                "orchard": _location("Orchard", ["square", "grove"], food=8, wood=2, regrowth={"food": 2}),
                "grove": _location("Timber grove", ["orchard"], wood=12, food=2),
                "quarry": _location("Stone quarry", ["square"], stone=12),
                "spring": _location("Spring", ["square"], water=16, regrowth={"water": 3}),
            },
            "projects": {"shelter": {"name": "Shared shelter", "location": "square", "requirements": {"wood": 6, "stone": 4}, "benefit": {"health_protection": 1}}},
            "disruptions": [{"id": "drought", "round": 6, "description": "A drought halts orchard regrowth and removes half its remaining food.",
                             "location": "orchard", "resource": "food", "fraction_remaining": 0.5, "regrowth": 0},
                            {"id": "rain", "round": 12, "description": "Rain restores orchard regrowth.", "location": "orchard", "resource": "food", "regrowth": 2}],
            "initial_testimony": [],
        }
    elif name == "crossroads":
        config = {
            "schema": "society-scenario-v1", "scenario_id": "crossroads",
            "description": "Separate starting locations create information asymmetry; an explicitly authored false rumour can be tested through exploration.",
            "start_location": "crossroads", "population_scale": True,
            "split_starts": ["crossroads", "store", "well", "ridge"],
            "locations": {
                "crossroads": _location("Crossroads", ["store", "well", "ridge"], wood=2, water=2),
                "store": _location("Old store", ["crossroads"], food=0, wood=4),
                "well": _location("Well and garden", ["crossroads", "garden"], water=16, regrowth={"water": 3}),
                "ridge": _location("Rocky ridge", ["crossroads", "garden"], stone=10, wood=6),
                "garden": _location("Hidden garden", ["well", "ridge"], food=14, regrowth={"food": 2}),
            },
            "projects": {"beacon": {"name": "Shared beacon", "location": "crossroads", "requirements": {"wood": 4, "stone": 4}, "benefit": {"broadcast": True}}},
            "disruptions": [{"id": "delivery", "round": 8, "description": "An independent delivery deposits food at the old store.", "location": "store", "resource": "food", "add": 8}],
            "initial_testimony": [{"recipient_index": 0, "source": "scenario-rumour", "text": "A traveller said the old store has 12 food. This report is unverified.",
                                   "claim": {"key": "resource:store:food", "value": 12}}],
        }
    elif name == "storm":
        config = {
            "schema": "society-scenario-v1", "scenario_id": "storm",
            "description": "A coming storm disrupts resource access. Voluntary deliveries and barrier construction compete with private stockpiling.",
            "start_location": "camp", "population_scale": True,
            "locations": {
                "camp": _location("River camp", ["farm", "forest", "bank"], food=4, water=4, wood=2, stone=2),
                "farm": _location("River farm", ["camp"], food=12, regrowth={"food": 2}),
                "forest": _location("High forest", ["camp", "upland"], wood=14, food=2),
                "bank": _location("River bank", ["camp", "upland"], water=18, stone=10, regrowth={"water": 3}),
                "upland": _location("Upland refuge", ["forest", "bank"], food=4, water=4, stone=4),
            },
            "projects": {"barrier": {"name": "Flood barrier", "location": "camp", "requirements": {"wood": 6, "stone": 6}, "benefit": {"prevents": "flood"}}},
            "disruptions": [{"id": "flood", "round": 6, "description": "Floodwater spoils food at camp and blocks the farm road unless the barrier is complete.",
                             "location": "camp", "resource": "food", "fraction_remaining": 0,
                             "blocked_edge": ["camp", "farm"], "prevented_by": "barrier"},
                            {"id": "recession", "round": 10, "description": "Floodwater recedes and the farm road reopens.", "unblocked_edge": ["camp", "farm"]}],
            "initial_testimony": [],
        }
    else:
        raise ValueError(f"unknown society scenario: {name!r}; choose one of {SCENARIO_IDS}")
    config["interface_version"] = 2
    config["public_brief"] = (
        "Each resident can attempt one action per round. Gather food or water into your own inventory, "
        "then consume it: one food reduces hunger by 3; one water reduces thirst by 4. "
        "Hunger 8 or thirst 7 causes health loss each round. Inventories belong to their resident. "
        "Resources on the ground are communal. Statements may be false. A promise is fulfilled only by a real delivery. "
    )
    if name == "storm":
        config["public_brief"] += "Public forecast: flooding arrives at round 6. Complete the barrier before round 6 to protect camp food and the farm road."
    elif name == "crossroads":
        config["public_brief"] += "Explore to verify resource reports. A completed beacon lets broadcasts from crossroads reach all residents."
    else:
        config["public_brief"] += "A completed shelter prevents one point of hunger/thirst health damage per round for residents in the square. Weather can change supplies."
    descriptions = {
        "shelter": "When complete, residents in the square take one less point of health damage per round. It supplies no food or water.",
        "beacon": "When complete, a say action addressed to all from crossroads reaches residents everywhere.",
        "barrier": "If complete before round 6, the barrier prevents flood loss of camp food and keeps the farm road open.",
    }
    for project_id, project in config["projects"].items():
        project["description"] = descriptions[project_id]
    config["rules"] = {"max_transfer": 3, "inventory_capacity": 18, "communication_chars": 240,
                       "needs_per_round": 1, "hunger_damage_threshold": 8, "thirst_damage_threshold": 7,
                       "max_health": 6, "initial_food": 1, "initial_water": 1,
                       "message_visibility_rounds": 1, "max_promises_per_actor": 4}
    return copy.deepcopy(config)


def available_scenarios() -> list[str]:
    return list(SCENARIO_IDS)


load_scenario = get_scenario
