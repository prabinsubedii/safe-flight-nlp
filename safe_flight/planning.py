from collections import deque

from safe_flight.world import PrototypeLimitError, in_bounds, is_restricted, validate_mission, validate_scenario


def plan_route(scenario, mission):
    validate_scenario(scenario)
    validate_mission(scenario, mission)
    ids = mission["target_ids"]
    if len(ids) > 6:
        raise PrototypeLimitError("Prototype limit: six requested targets. This is not an infeasibility result.")
    positions = {target["id"]: tuple(target["position"]) for target in scenario["targets"]}
    if any(is_restricted(scenario, positions[target_id]) for target_id in ids):
        return {"status": "infeasible", "reason_code": "target_restricted", "route": None}

    target_bits = {positions[target_id]: 1 << index for index, target_id in enumerate(ids)}
    home = tuple(scenario["home"])
    complete = (1 << len(ids)) - 1
    start = (home, target_bits.get(home, 0))
    queue = deque([start])
    parents = {start: None}
    finish = None
    # Visited-target bits make this a shortest-path search over complete missions.
    while queue:
        state = queue.popleft()
        cell, visited = state
        if cell == home and visited == complete:
            finish = state
            break
        x, y = cell
        for neighbor in ((x + 1, y), (x, y + 1), (x - 1, y), (x, y - 1)):
            if not in_bounds(scenario, neighbor) or is_restricted(scenario, neighbor):
                continue
            next_state = (neighbor, visited | target_bits.get(neighbor, 0))
            if next_state not in parents:
                parents[next_state] = state
                queue.append(next_state)
    if finish is None:
        return {"status": "infeasible", "reason_code": "no_route", "route": None}

    route = []
    state = finish
    while state is not None:
        route.append(list(state[0]))
        state = parents[state]
    route.reverse()
    battery = scenario["battery"]
    used = (len(route) - 1) * battery["move_cost"] + len(ids) * battery["inspection_cost"]
    budget = {
        "shortest_moves": len(route) - 1,
        "battery_required": used,
        "projected_battery_remaining": battery["available"] - used,
        "minimum_battery_reserve": mission["minimum_battery_reserve"],
    }
    if battery["available"] - used < mission["minimum_battery_reserve"]:
        return {"status": "infeasible", "reason_code": "insufficient_battery", "route": None, **budget}
    return {"status": "feasible", "reason_code": None, "route": route, **budget}


def check_route(scenario, mission, route):
    validate_scenario(scenario)
    validate_mission(scenario, mission)
    valid_shape = isinstance(route, list) and bool(route)
    if valid_shape and any(
        not isinstance(cell, list) or len(cell) != 2 or any(type(value) is not int for value in cell)
        for cell in route
    ):
        valid_shape = False
    if not valid_shape:
        return {
            "passed": False, "errors": ["Route must be a nonempty list of integer coordinate pairs."],
            "checks": {"route_shape": False}, "battery_used": None, "battery_remaining": None,
            "battery_trace": [], "inspected_target_ids": [],
        }
    checks = {
        "route_shape": True,
        "starts_at_home": route[0] == scenario["home"],
        "returns_home": route[-1] == scenario["home"],
        "within_bounds": all(in_bounds(scenario, cell) for cell in route),
        "avoids_restricted_cells": all(not is_restricted(scenario, cell) for cell in route),
        "adjacent_moves": all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(route, route[1:])),
    }
    messages = {
        "starts_at_home": "Route must start at home.",
        "returns_home": "Route must return home.",
        "within_bounds": "Route leaves the map.",
        "avoids_restricted_cells": "Route enters a restricted cell.",
        "adjacent_moves": "Every move must go to a four-direction adjacent cell.",
        "visits_requested_targets": "Route misses a requested target.",
        "preserves_reserve": "Route does not preserve the required reserve at every step.",
    }
    battery = scenario["battery"]
    selected = set(mission["target_ids"])
    positions = {tuple(target["position"]): target["id"] for target in scenario["targets"] if target["id"] in selected}
    inspected = set()
    remaining = battery["available"]
    trace = []
    for step, cell in enumerate(route):
        cost = battery["move_cost"] if step else 0
        target_id = positions.get(tuple(cell))
        new_inspections = []
        if target_id is not None and target_id not in inspected:
            inspected.add(target_id)
            new_inspections.append(target_id)
            cost += battery["inspection_cost"]
        remaining -= cost
        trace.append({"step": step, "cell": cell, "inspected": new_inspections, "cost": cost, "battery_remaining": remaining})
    checks["visits_requested_targets"] = inspected == selected
    checks["preserves_reserve"] = all(row["battery_remaining"] >= mission["minimum_battery_reserve"] for row in trace)
    errors = [messages[name] for name, passed in checks.items() if not passed]
    return {
        "passed": not errors, "errors": errors, "checks": checks,
        "battery_used": battery["available"] - remaining, "battery_remaining": remaining,
        "battery_trace": trace, "inspected_target_ids": sorted(inspected),
    }
