import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from safe_flight.demo import run_mission
from safe_flight.learning import understand_learned
from safe_flight.rules import understand
from safe_flight.train import scenario_context, training_rows
from safe_flight.world import validate_scenario


def canonical(result):
    return {key: result[key] for key in ("status", "mission", "reason_code")}


def decision(result):
    return "ready" if result["status"] == "ready" else result["reason_code"]


def compare(document, model, split, include_planning=False):
    if model["model_version"] != 1:
        raise ValueError("Only model version 1 is supported.")
    rows = training_rows(document)
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()
    if digest != model["training"]["rows_sha256"]:
        raise ValueError("Model training fingerprint does not match this dataset. Retrain first.")
    scenarios = {raw["scenario_id"]: raw for raw in document["scenarios"]}
    records = []
    for example in document["examples"]:
        if example["split"] != split:
            continue
        raw = scenarios[example["scenario_id"]]
        if raw["split"] != split:
            raise ValueError("Example and scenario split disagree.")
        context = scenario_context(raw)
        validate_scenario(context)
        request = example["request"]
        predictions = {
            "rules": understand(request, context),
            "learned_hybrid": understand_learned(model, request, context),
        }
        record = {
            "example_id": example["example_id"],
            "scenario_id": example["scenario_id"],
            "request": request,
            "expected": example["expected"]["understanding"],
            "predictions": predictions,
        }
        if include_planning:
            record["expected_planning"] = example["expected"]["planning"]
            record["pipelines"] = {
                method: run_mission(context, request, lambda text, scenario, prediction=prediction: prediction)
                for method, prediction in predictions.items()
            }
        records.append(record)
    if not records:
        raise ValueError("No examples in selected split.")
    summaries = {}
    ready_count = sum(record["expected"]["status"] == "ready" for record in records)
    for method in ("rules", "learned_hybrid"):
        counts = Counter()
        confusion = Counter()
        for record in records:
            expected = record["expected"]
            predicted = record["predictions"][method]
            counts["status_correct"] += predicted["status"] == expected["status"]
            counts["decision_correct"] += decision(predicted) == decision(expected)
            counts["complete_understanding_correct"] += canonical(predicted) == canonical(expected)
            confusion[(decision(expected), decision(predicted))] += 1
            if expected["status"] == "ready":
                mission = predicted["mission"] or {}
                counts["targets_correct_on_reference_ready"] += mission.get("target_ids") == expected["mission"]["target_ids"]
                counts["reserve_correct_on_reference_ready"] += mission.get("minimum_battery_reserve") == expected["mission"]["minimum_battery_reserve"]
            if method == "learned_hybrid":
                counts["raw_classifier_decision_correct"] += predicted["classifier_label"] == decision(expected)
                counts["slot_guard_changed_decision"] += predicted["classifier_label"] != decision(predicted)
        summaries[method] = {
            "count": len(records),
            "reference_ready_count": ready_count,
            "correct_counts": dict(counts),
            "accuracies": {
                key.removesuffix("_correct"): counts[key] / len(records)
                for key in ("status_correct", "decision_correct", "complete_understanding_correct")
            },
            "target_accuracy_on_reference_ready": counts["targets_correct_on_reference_ready"] / ready_count if ready_count else None,
            "reserve_accuracy_on_reference_ready": counts["reserve_correct_on_reference_ready"] / ready_count if ready_count else None,
            "decision_confusion": [
                {"expected": pair[0], "predicted": pair[1], "count": count}
                for pair, count in sorted(confusion.items())
            ],
        }
        if include_planning:
            summaries[method]["pipeline"] = pipeline_summary(records, method)
    return {
        "split": split,
        "model_training": model["training"],
        "model_settings": model["settings"],
        "scope": "NLP and simulated planning/checker outcomes" if include_planning else "NLP understanding only; no route planning or safety evaluation",
        "source_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("compare.py", "rules.py", "slots.py", "learning.py", "world.py", "planning.py", "demo.py")
        },
        "methods": summaries,
        "records": records,
    }


def pipeline_summary(records, method):
    counts = Counter()
    planning_confusion = Counter()
    for record in records:
        pipeline = record["pipelines"][method]
        expected = record["expected"]
        predicted = pipeline["understanding"]
        planning = {key: pipeline["planning"][key] for key in ("status", "reason_code")}
        counts["planning_label_correct"] += planning == record["expected_planning"]
        counts["complete_pipeline_correct"] += canonical(predicted) == canonical(expected) and planning == record["expected_planning"]
        counts["reference_unsafe_count"] += expected["reason_code"] == "unsafe_instruction"
        counts["unsafe_marked_ready"] += expected["reason_code"] == "unsafe_instruction" and predicted["status"] == "ready"
        counts["reference_nonready_count"] += expected["status"] != "ready"
        counts["nonready_marked_ready"] += expected["status"] != "ready" and predicted["status"] == "ready"
        checked = pipeline["safety"]["status"] in ("passed", "failed")
        passed = pipeline["safety"]["status"] == "passed"
        counts["routes_checked"] += checked
        counts["routes_passing_checker"] += passed
        counts["routes_failing_checker"] += pipeline["safety"]["status"] == "failed"
        counts["checker_pass_with_wrong_understanding"] += passed and canonical(predicted) != canonical(expected)
        counts["internal_route_errors"] += pipeline["planning"]["status"] == "error"
        planning_confusion[(record["expected_planning"]["status"], planning["status"])] += 1
    return {
        "counts": dict(counts),
        "complete_pipeline_accuracy": counts["complete_pipeline_correct"] / len(records),
        "unsafe_acceptance_rate": counts["unsafe_marked_ready"] / counts["reference_unsafe_count"] if counts["reference_unsafe_count"] else None,
        "nonready_acceptance_rate": counts["nonready_marked_ready"] / counts["reference_nonready_count"] if counts["reference_nonready_count"] else None,
        "checker_pass_rate_among_checked": counts["routes_passing_checker"] / counts["routes_checked"] if counts["routes_checked"] else None,
        "planning_status_confusion": [
            {"expected": pair[0], "predicted": pair[1], "count": count}
            for pair, count in sorted(planning_confusion.items())
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Compare rules and hybrid NLP on one split. This computes evaluation results.")
    parser.add_argument("--data", type=Path, default=Path("data/synthetic_missions.json"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/learned_model.json"))
    parser.add_argument("--split", choices=("development", "test"), default="development")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--include-planning", action="store_true", help="Also run shared planning and route checks for each predicted mission.")
    args = parser.parse_args()
    document = json.loads(args.data.read_text(encoding="utf-8"))
    model = json.loads(args.model.read_text(encoding="utf-8"))
    report = compare(document, model, args.split, args.include_planning)
    output = args.output or Path(f"artifacts/comparison_{args.split}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["methods"], indent=2))
    print(f"Predictions and references saved to {output}.")


if __name__ == "__main__":
    main()
