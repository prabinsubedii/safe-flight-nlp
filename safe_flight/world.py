class PrototypeLimitError(ValueError):
    pass


def require_fields(value, fields, label):
    if not isinstance(value, dict) or not set(fields).issubset(value):
        raise ValueError(f"{label} must be an object containing: {', '.join(fields)}.")


def is_restricted(scenario, cell):
    x, y = cell
    return any(
        zone["min"][0] <= x <= zone["max"][0]
        and zone["min"][1] <= y <= zone["max"][1]
        for zone in scenario["restricted_zones"]
    )


def in_bounds(scenario, cell):
    return 0 <= cell[0] < scenario["width"] and 0 <= cell[1] < scenario["height"]


def validate_scenario(scenario):
    require_fields(scenario, ("width", "height", "home", "targets", "restricted_zones", "battery"), "Scenario")
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    for key in ("width", "height"):
        require(type(scenario[key]) is int and scenario[key] > 0, f"Invalid {key}.")
    if scenario["width"] * scenario["height"] > 2500:
        raise PrototypeLimitError("Prototype limit: 2500 map cells.")

    def validate_cell(cell):
        require(isinstance(cell, list) and len(cell) == 2, "Cells must be [x, y] lists.")
        require(all(type(value) is int for value in cell), "Coordinates must be integers.")
        require(in_bounds(scenario, cell), "Coordinate outside map bounds.")

    validate_cell(scenario["home"])
    targets = scenario["targets"]
    require(isinstance(targets, list), "Targets must be a list.")
    for target in targets:
        require_fields(target, ("id", "name", "position"), "Target")
        for key in ("id", "name"):
            require(isinstance(target[key], str) and bool(target[key].strip()), "Empty target identifier.")
        validate_cell(target["position"])
    for key in ("id", "name", "position"):
        values = [tuple(target[key]) if key == "position" else target[key].lower() for target in targets]
        require(len(set(values)) == len(values), f"Duplicate target {key}.")
    aliases = {}
    for target in targets:
        for alias in (target["id"].lower(), target["name"].lower()):
            require(alias not in aliases or aliases[alias] == target["id"], "Ambiguous target alias.")
            aliases[alias] = target["id"]
    zones = scenario["restricted_zones"]
    require(isinstance(zones, list), "Restricted zones must be a list.")
    zone_ids = []
    for zone in zones:
        require_fields(zone, ("id", "min", "max"), "Restricted zone")
        require(isinstance(zone["id"], str) and bool(zone["id"]), "Empty zone ID.")
        zone_ids.append(zone["id"])
        validate_cell(zone["min"])
        validate_cell(zone["max"])
        require(all(a <= b for a, b in zip(zone["min"], zone["max"])), "Reversed zone corners.")
    require(len(set(zone_ids)) == len(zone_ids), "Duplicate zone ID.")
    require(not is_restricted(scenario, scenario["home"]), "Home is restricted.")
    battery = scenario["battery"]
    require_fields(battery, ("available", "minimum_reserve", "move_cost", "inspection_cost"), "Battery")
    for key in ("available", "minimum_reserve", "move_cost", "inspection_cost"):
        require(type(battery[key]) is int and battery[key] >= 0, f"Invalid battery {key}.")
    require(battery["minimum_reserve"] <= battery["available"], "Reserve exceeds available battery.")
    require(battery["move_cost"] == 1 and battery["inspection_cost"] == 2, "Version 1 costs must be 1 and 2.")


def validate_mission(scenario, mission):
    fields = ("action", "target_ids", "return_to_home", "minimum_battery_reserve")
    require_fields(mission, fields, "Mission")
    if set(mission) != set(fields):
        raise ValueError("Mission contains unsupported fields.")
    if mission["action"] != "inspect" or mission["return_to_home"] is not True:
        raise ValueError("Mission must inspect and return home.")
    ids = mission["target_ids"]
    known = {target["id"] for target in scenario["targets"]}
    if not isinstance(ids, list) or not ids or any(not isinstance(target_id, str) or target_id not in known for target_id in ids):
        raise ValueError("Mission needs known target IDs.")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate mission targets.")
    if ids != sorted(ids):
        raise ValueError("Mission target IDs must be sorted.")
    reserve = mission["minimum_battery_reserve"]
    if type(reserve) is not int or reserve < scenario["battery"]["minimum_reserve"]:
        raise ValueError("Mission reserve violates policy.")
