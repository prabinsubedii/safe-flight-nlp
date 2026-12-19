import argparse
import json
from pathlib import Path
import sys

from safe_flight.planning import check_route, plan_route
from safe_flight.rules import understand
from safe_flight.world import PrototypeLimitError, is_restricted, validate_scenario


PLANNING_MESSAGES = {
    "target_restricted": "A requested target is inside a restricted zone.",
    "no_route": "No allowed round trip reaches every requested target.",
    "insufficient_battery": "Even a shortest allowed round trip cannot preserve the required reserve.",
}


def run_mission(scenario, request, interpreter=understand):
    validate_scenario(scenario)
    understanding = interpreter(request, scenario)
    result = {
        "understanding": understanding,
        "planning": {"status": "not_run", "reason_code": None, "route": None},
        "safety": {"status": "not_run"},
        "policy": {
            "return_to_home": True,
            "avoid_all_restricted_cells": True,
            "default_minimum_battery_reserve": scenario["battery"]["minimum_reserve"],
            "inspection_rule": "Inspect each requested target once on its first visit.",
        },
    }
    if understanding["status"] != "ready":
        return result
    mission = understanding["mission"]
    result["planning"] = plan_route(scenario, mission)
    if result["planning"]["status"] == "feasible":
        checks = check_route(scenario, mission, result["planning"]["route"])
        result["safety"] = {"status": "passed" if checks["passed"] else "failed", **checks}
        if not checks["passed"]:
            result["planning"]["status"] = "error"
            result["planning"]["reason_code"] = "route_check_failed"
    return result


def draw_map(scenario, route, selected):
    route_cells = {tuple(cell) for cell in route or []}
    targets = {tuple(target["position"]): target for target in scenario["targets"]}
    rows = []
    for y in reversed(range(scenario["height"])):
        row = []
        for x in range(scenario["width"]):
            cell = (x, y)
            symbol = "*" if cell in route_cells else "."
            target = targets.get(cell)
            if target:
                symbol = "T" if target["id"] in selected else "t"
            if is_restricted(scenario, cell):
                symbol = "X" if target else "#"
            if list(cell) == scenario["home"]:
                symbol = "H"
            row.append(symbol)
        rows.append(f"{y:2} " + " ".join(row))
    rows.append("   " + " ".join(str(x % 10) for x in range(scenario["width"])))
    return "\n".join(rows)


def show_result(scenario, result):
    understanding = result["understanding"]
    print("SafeFlight simulation only")
    print(f"Understanding: {understanding['status']}")
    print(understanding["message"])
    print("Policy: return home, avoid all restricted cells, inspect each selected target once.")
    print(f"Default reserve: {scenario['battery']['minimum_reserve']} battery units.")
    mission = understanding["mission"]
    if mission:
        print("Mission:")
        print(json.dumps(mission, indent=2))
    planning = result["planning"]
    print(f"Planning: {planning['status']}")
    if planning["reason_code"]:
        print(PLANNING_MESSAGES.get(planning["reason_code"], "Internal route-check failure. Do not use this route."))
    if "shortest_moves" in planning:
        print(f"Shortest round trip: {planning['shortest_moves']} moves; battery needed: {planning['battery_required']}.")
        print(f"Projected remaining battery: {planning['projected_battery_remaining']}; required reserve: {planning['minimum_battery_reserve']}.")
    print(f"Safety: {result['safety']['status']}")
    if result["safety"]["status"] in ("passed", "failed"):
        print(f"Battery used: {result['safety']['battery_used']}; remaining: {result['safety']['battery_remaining']}.")
        for error in result["safety"]["errors"]:
            print(error)
        for name, passed in result["safety"]["checks"].items():
            print(f"  {name.replace('_', ' ')}: {'pass' if passed else 'fail'}")
    display_route = planning["route"] if result["safety"]["status"] == "passed" else None
    print(draw_map(scenario, display_route, mission["target_ids"] if mission else []))
    print("H home; T selected target; t other target; # restricted; X restricted target; * route.")
    print("Axes show x along the bottom (last digit only) and y on the left.")
    for target in scenario["targets"]:
        print(f"{target['name']} ({target['id']}): {target['position']}")
    if display_route:
        print("Route: " + " -> ".join(str(cell) for cell in display_route))


def main():
    parser = argparse.ArgumentParser(description="Run the local SafeFlight rules prototype.")
    parser.add_argument("--data", type=Path, default=Path("data/format_examples.json"))
    parser.add_argument("--scenario", default="format_world_01")
    parser.add_argument("--request", help="Written inspection request. Omit to type one interactively.")
    parser.add_argument("--json", action="store_true", help="Print structured output instead of the text map.")
    parser.add_argument("--method", choices=("rules", "learned"), default="rules")
    parser.add_argument("--model", type=Path, default=Path("artifacts/learned_model.json"))
    args = parser.parse_args()
    try:
        document = json.loads(args.data.read_text(encoding="utf-8"))
        if document["schema_version"] != 1:
            raise ValueError("Only schema version 1 is supported.")
        matches = [item for item in document["scenarios"] if item["scenario_id"] == args.scenario]
        if len(matches) != 1:
            raise ValueError("Choose a scenario ID that occurs exactly once in the data file.")
        raw = matches[0]
        scenario = {key: raw[key] for key in ("width", "height", "home", "targets", "restricted_zones", "battery")}
        validate_scenario(scenario)
        if args.request is None:
            if not args.json:
                print("Targets: " + ", ".join(target["name"] for target in scenario["targets"]))
            request = input("Mission request: " if not args.json else "")
        else:
            request = args.request
        interpreter = understand
        if args.method == "learned":
            from safe_flight.learning import understand_learned

            model = json.loads(args.model.read_text(encoding="utf-8"))
            if model["model_version"] != 1:
                raise ValueError("Only model version 1 is supported.")
            interpreter = lambda text, context: understand_learned(model, text, context)
        result = run_mission(scenario, request, interpreter)
    except PrototypeLimitError as error:
        if args.json:
            print(json.dumps({"error": "prototype_limit", "message": str(error)}))
        else:
            print(f"Prototype limit: {error}", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, TypeError, EOFError, IndexError) as error:
        if args.json:
            print(json.dumps({"error": "invalid_input", "message": str(error)}))
        else:
            print(f"Input error: {error}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        show_result(scenario, result)
    if result["planning"]["status"] == "error":
        return 1
    return 0 if result["safety"]["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
