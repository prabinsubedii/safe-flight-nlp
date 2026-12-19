import json
from pathlib import Path

from safe_flight.demo import PLANNING_MESSAGES, run_mission
from safe_flight.planning import check_route


def classroom_maps():
    return {
        "ridge_survey": {
            "width": 10, "height": 7, "home": [1, 1],
            "targets": [
                {"id": "tower_a", "name": "tower A", "position": [7, 1]},
                {"id": "tower_b", "name": "tower B", "position": [7, 5]},
                {"id": "tower_c", "name": "tower C", "position": [2, 5]},
            ],
            "restricted_zones": [{"id": "ridge", "min": [4, 0], "max": [4, 3]}],
            "battery": {"available": 48, "minimum_reserve": 8, "move_cost": 1, "inspection_cost": 2},
        },
        "split_valley": {
            "width": 9, "height": 6, "home": [1, 1],
            "targets": [
                {"id": "tower_a", "name": "tower A", "position": [2, 3]},
                {"id": "tower_b", "name": "tower B", "position": [7, 3]},
            ],
            "restricted_zones": [{"id": "divide", "min": [4, 0], "max": [4, 5]}],
            "battery": {"available": 36, "minimum_reserve": 6, "move_cost": 1, "inspection_cost": 2},
        },
    }


def check_distance(safety, route, maximum_moves):
    if maximum_moves is None or not safety["checks"].get("route_shape"):
        return
    passes = len(route) - 1 <= maximum_moves
    safety["checks"]["within_distance_limit"] = passes
    if not passes:
        safety["errors"].append(f"Route takes {len(route) - 1} moves. The limit is {maximum_moves}.")
        safety["passed"] = False


def run_classroom_mission(scenario, request, interpreter, maximum_moves=None):
    result = run_mission(scenario, request, interpreter)
    planning = result["planning"]
    safety = result["safety"]
    if maximum_moves is not None:
        result["policy"]["maximum_moves"] = maximum_moves
        shortest_moves = planning.get("shortest_moves")
        if planning["status"] != "error" and shortest_moves is not None and shortest_moves > maximum_moves:
            planning.update(status="infeasible", reason_code="distance_limit", route=None)
            result["safety"] = {"status": "not_run"}
        elif safety["status"] == "passed":
            check_distance(safety, planning["route"], maximum_moves)

    reason = planning["reason_code"]
    if reason == "distance_limit":
        message = f"The shortest allowed round trip takes {planning['shortest_moves']} moves. The limit is {maximum_moves}."
    elif planning["status"] == "error":
        message = "The route did not pass the checker."
    else:
        message = PLANNING_MESSAGES.get(reason, "")
    return {"result": result, "planning_message": message}


def load_checker_examples():
    path = Path(__file__).resolve().parents[1] / "data" / "checker_examples.json"
    catalog = json.loads(path.read_text(encoding="utf-8"))
    if catalog["schema_version"] != 1:
        raise ValueError("Unsupported checker example format.")
    return catalog


def checker_example(scenario, case, catalog=None):
    if catalog is None:
        catalog = load_checker_examples()
    if not isinstance(case, str) or case not in catalog["cases"]:
        raise ValueError("Choose one of the checker examples.")
    example = catalog["cases"][case]
    route = catalog["routes"][example["route"]]
    mission = {
        "action": "inspect",
        "target_ids": [catalog["target_id"]],
        "return_to_home": True,
        "minimum_battery_reserve": example.get("minimum_battery_reserve", scenario["battery"]["minimum_reserve"]),
    }
    maximum_moves = example.get("maximum_moves")
    safety = check_route(scenario, mission, route)
    check_distance(safety, route, maximum_moves)
    return {
        "route": route, "mission": mission, "safety": safety, "maximum_moves": maximum_moves,
        "reference": {**example["expected"], "reason": example["reason"]},
    }
