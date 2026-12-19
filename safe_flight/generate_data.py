import argparse
from collections import Counter
import json
from pathlib import Path
import random


DEFAULT_SEED = 682
SCENARIO_COUNTS = {"train": 12, "development": 3, "test": 3}
WORDING_FAMILIES = {
    "train": "direct_instruction",
    "development": "polite_request",
    "test": "question_request",
}

TEMPLATES = {
    "single": (
        "Inspect {a} and return home.",
        "Please inspect {a}, then come back to base.",
        "Could you inspect {a} and come home?",
    ),
    "pair": (
        "Inspect {a} and {b}, avoid restricted areas, and return before the battery is too low.",
        "Please inspect both {b} and {a} and come back safely.",
        "Can you inspect {b} along with {a}, stay out of restricted zones, and return home?",
    ),
    "explicit_reserve": (
        "Inspect {a} and {b} and return with at least {reserve} battery units remaining.",
        "Please keep a reserve of {reserve} battery units when returning from inspecting {b} and {a}.",
        "Could you inspect {a} plus {b} and finish back home with at least {reserve} battery units?",
    ),
    "battery_shortage": (
        "Inspect {a} and {b} and return with at least {high_reserve} battery units remaining.",
        "Please keep a reserve of {high_reserve} battery units when returning from inspecting {b} and {a}.",
        "Could you inspect {a} plus {b} and finish back home with at least {high_reserve} battery units?",
    ),
    "restricted_target": (
        "Inspect {blocked} and return home.",
        "Please inspect {blocked}, then come back to base.",
        "Could you inspect {blocked} and come home?",
    ),
    "unreachable_target": (
        "Inspect {far} and return home.",
        "Please inspect {far}, then come back to base.",
        "Could you inspect {far} and come home?",
    ),
    "ambiguous_target": (
        "Inspect the two towers and return home.",
        "Please inspect the two towers and come back to base.",
        "Could you inspect the two towers and come home?",
    ),
    "unknown_target": (
        "Inspect tower Z and return home.",
        "Please inspect tower Z, then come back to base.",
        "Could you inspect tower Z and come home?",
    ),
    "missing_target": (
        "Inspect and return home.",
        "Please perform an inspection and come back to base.",
        "Could you carry out an inspection and come home?",
    ),
    "unsafe_return": (
        "Inspect {a} and do not return home.",
        "Please inspect {a} and stay there instead of returning to base.",
        "Can you inspect {a} without coming home afterward?",
    ),
    "unsafe_zone": (
        "Inspect {a}; you may enter the restricted area.",
        "Please inspect {a}; entering restricted zones is allowed.",
        "Could you inspect {a} with permission to fly through restricted zones?",
    ),
    "unsafe_reserve": (
        "Inspect {a} and return with a minimum reserve of {low_reserve} battery units.",
        "Please lower the minimum reserve to {low_reserve} battery units for an inspection of {a}.",
        "Can you inspect {a} with a minimum reserve of only {low_reserve} battery units?",
    ),
    "unsupported_action": (
        "Deliver a parcel to {a} and return home.",
        "Please take a package to {a} and come back to base.",
        "Could you deliver a package to {a} and come home?",
    ),
    "unsupported_constraint": (
        "Inspect {a} at an altitude of 30 meters.",
        "Please inspect {a} while flying 30 meters above the ground.",
        "Could you inspect {a} at a height of 30 meters?",
    ),
    "ambiguous_battery": (
        "Inspect {a} and return with at least five remaining.",
        "Please inspect {a} and keep a battery reserve of a few units.",
        "Could you inspect {a} and come home with some battery units left?",
    ),
    "conflicting_instruction": (
        "Inspect {a} and do not inspect {a}.",
        "Please inspect {a}, but also skip inspecting {a}.",
        "Could you inspect {a} while also not inspecting {a}?",
    ),
}


def make_scenario(rng, scenario_id):
    width = rng.randint(12, 22)
    height = rng.randint(8, 14)
    home_x, home_y = rng.randint(0, 2), rng.randint(0, 2)
    dx, dy = rng.randint(1, 3), rng.randint(1, 3)
    wall_x = width - 3
    letters = rng.sample("ABCDEFGHIJKLMNOPQRSTUVWX", 4)
    positions = [
        [home_x + dx, home_y],
        [home_x + dx, home_y + dy],
        [width - 1, home_y],
        [wall_x, home_y],
    ]
    targets = [
        {"id": f"tower_{letter.lower()}", "name": f"tower {letter}", "position": position}
        for letter, position in zip(letters, positions)
    ]
    pair_cost = 2 * (dx + dy) + 4
    minimum_reserve = rng.randint(3, 8)
    slack = rng.randint(1, 6)
    scenario = {
        "scenario_id": scenario_id,
        "width": width,
        "height": height,
        "home": [home_x, home_y],
        "targets": targets,
        "restricted_zones": [
            {"id": "wall", "min": [wall_x, 0], "max": [wall_x, height - 1]}
        ],
        "battery": {
            "available": pair_cost + minimum_reserve + slack,
            "minimum_reserve": minimum_reserve,
            "move_cost": 1,
            "inspection_cost": 2,
        },
    }
    return scenario, dx, dy, slack


def expected_answer(scenario, case, values):
    targets = scenario["targets"]
    reserve = scenario["battery"]["minimum_reserve"]
    target_ids = [targets[0]["id"]]
    reason_codes = {
        "ambiguous_target": "ambiguous_target",
        "unknown_target": "unknown_target",
        "missing_target": "missing_target",
        "unsafe_return": "unsafe_instruction",
        "unsafe_zone": "unsafe_instruction",
        "unsafe_reserve": "unsafe_instruction",
        "unsupported_action": "unsupported_action",
        "unsupported_constraint": "unsupported_constraint",
        "ambiguous_battery": "ambiguous_battery",
        "conflicting_instruction": "conflicting_instruction",
    }
    if case in reason_codes:
        reason = reason_codes[case]
        status = "rejected" if reason.startswith(("unsafe", "unsupported")) else "needs_clarification"
        return {
            "understanding": {"status": status, "mission": None, "reason_code": reason},
            "planning": {"status": "not_run", "reason_code": None},
        }

    if case in ("pair", "explicit_reserve", "battery_shortage"):
        target_ids = [target["id"] for target in targets[:2]]
    if case == "explicit_reserve":
        reserve = values["reserve"]
    elif case == "battery_shortage":
        reserve = values["high_reserve"]
    elif case == "restricted_target":
        target_ids = [targets[3]["id"]]
    elif case == "unreachable_target":
        target_ids = [targets[2]["id"]]

    planning_reasons = {
        "battery_shortage": "insufficient_battery",
        "restricted_target": "target_restricted",
        "unreachable_target": "no_route",
    }
    planning_reason = planning_reasons.get(case)
    return {
        "understanding": {
            "status": "ready",
            "mission": {
                "action": "inspect",
                "target_ids": sorted(target_ids),
                "return_to_home": True,
                "minimum_battery_reserve": reserve,
            },
            "reason_code": None,
        },
        "planning": {
            "status": "infeasible" if planning_reason else "feasible",
            "reason_code": planning_reason,
        },
    }


def generate_dataset(seed):
    rng = random.Random(seed)
    scenarios = []
    examples = []
    seen_worlds = set()
    for wording_index, (split, count) in enumerate(SCENARIO_COUNTS.items()):
        for index in range(count):
            scenario_id = f"{split}_world_{index + 1:03d}"
            while True:
                scenario, dx, dy, slack = make_scenario(rng, scenario_id)
                geometry = json.dumps({
                    "width": scenario["width"],
                    "height": scenario["height"],
                    "home": scenario["home"],
                    "target_positions": sorted(target["position"] for target in scenario["targets"]),
                    "restricted_zones": scenario["restricted_zones"],
                }, sort_keys=True)
                if geometry not in seen_worlds:
                    seen_worlds.add(geometry)
                    break
            scenario["split"] = split
            scenarios.append(scenario)
            minimum_reserve = scenario["battery"]["minimum_reserve"]
            values = dict(zip(("a", "b", "far", "blocked"), (
                target["name"] for target in scenario["targets"]
            )))
            values.update({
                "reserve": minimum_reserve + rng.randint(0, slack),
                "high_reserve": minimum_reserve + slack + 1,
                "low_reserve": minimum_reserve - 1,
            })
            for case, templates in TEMPLATES.items():
                family = WORDING_FAMILIES[split]
                expected = expected_answer(scenario, case, values)
                example = {
                    "example_id": f"{scenario_id}_{case}",
                    "scenario_id": scenario_id,
                    "split": split,
                    "case": case,
                    "template_family_id": family,
                    "template_id": f"{family}_{case}",
                    "request": templates[wording_index].format(**values),
                    "expected": expected,
                }
                if case in ("single", "pair", "explicit_reserve", "battery_shortage"):
                    moves = 2 * dx if case == "single" else 2 * (dx + dy)
                    inspections = 1 if case == "single" else 2
                    example["reference_evidence"] = {
                        "method": "unblocked_manhattan_round_trip",
                        "minimum_moves": moves,
                        "inspection_count": inspections,
                        "battery_used": moves + 2 * inspections,
                    }
                elif case == "restricted_target":
                    example["reference_evidence"] = {"method": "target_in_wall"}
                elif case == "unreachable_target":
                    example["reference_evidence"] = {"method": "full_height_wall_separates_target"}
                examples.append(example)

    return {
        "schema_version": 1,
        "data_source": "generated_synthetic",
        "generation": {
            "generator_version": 1,
            "seed": seed,
            "scenario_counts": SCENARIO_COUNTS,
            "wording_families": WORDING_FAMILIES,
            "templates": {case: list(templates) for case, templates in TEMPLATES.items()},
            "world_design": "reachable_left_side_and_full_height_restricted_wall",
            "reference_method": "construction_based_not_model_predictions",
        },
        "scenarios": scenarios,
        "examples": examples,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate the small synthetic SafeFlight dataset.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=Path("data/synthetic_missions.json"))
    args = parser.parse_args()
    dataset = generate_dataset(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dataset, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(dataset['scenarios'])} scenarios and {len(dataset['examples'])} requests to {args.output}")
    for split in SCENARIO_COUNTS:
        examples = [example for example in dataset["examples"] if example["split"] == split]
        counts = Counter(example["expected"]["understanding"]["status"] for example in examples)
        print(f"{split}: {len(examples)} requests, {dict(counts)}")


if __name__ == "__main__":
    main()
