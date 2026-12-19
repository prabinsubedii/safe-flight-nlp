import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from safe_flight.compare import canonical, decision
from safe_flight.learned_fields import DATA_PATH, MODEL_PATH, field_key, read_examples, understand_fields
from safe_flight.learning import understand_learned
from safe_flight.rules import understand
from safe_flight.train import training_rows


BASE_DATA_PATH = Path("data/synthetic_missions.json")
BASE_MODEL_PATH = Path("artifacts/learned_model.json")
INPUT_PATHS = (
    BASE_DATA_PATH, DATA_PATH, BASE_MODEL_PATH, MODEL_PATH,
    *(Path("safe_flight") / name for name in (
        "compare_challenge.py", "compare.py", "rules.py", "learning.py", "learned_fields.py",
        "slots.py", "train.py", "world.py",
    )),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, document):
    with path.open("x", encoding="utf-8") as file:
        json.dump(document, file, indent=2)
        file.write("\n")


def fingerprints():
    return {path.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in INPUT_PATHS}


def rows_hash(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()


def validate_training(document, v1, v2):
    if v1["model_version"] != 1 or v2["model_version"] != 2:
        raise ValueError("This comparison needs the original v1 model and the v2 field model.")
    base_hash = rows_hash(training_rows(read_json(BASE_DATA_PATH)))
    fresh_rows = read_examples(document, "train")
    fresh_hash = rows_hash([(example, scenario) for example, scenario, _, _, _ in fresh_rows])
    if base_hash != v1["training"]["rows_sha256"] or base_hash != v2["training"]["base_rows_sha256"]:
        raise ValueError("Original training rows do not match the saved models.")
    if fresh_hash != v2["training"]["fresh_rows_sha256"]:
        raise ValueError("Fresh training rows do not match the saved v2 model.")


def compare_requests(rows, v1, v2):
    records = []
    for example, scenario, _, _, _ in rows:
        request = example["request"]
        records.append({
            "example_id": example["example_id"],
            "scenario_id": example["scenario_id"],
            "request": request,
            "expected": example["expected"]["understanding"],
            "expected_field_tags": example["fields"],
            "predictions": {
                "rules": understand(request, scenario),
                "v1": understand_learned(v1, request, scenario),
                "v2": understand_fields(v2, request, scenario),
            },
        })
    return records


def summarize_methods(records):
    methods = {}
    for method in ("rules", "v1", "v2"):
        counts = Counter()
        confusion = Counter()
        for record in records:
            expected = record["expected"]
            predicted = record["predictions"][method]
            expected_label, predicted_label = decision(expected), decision(predicted)
            counts["status_correct"] += predicted["status"] == expected["status"]
            counts["decision_correct"] += predicted_label == expected_label
            counts["exact_understanding"] += canonical(predicted) == canonical(expected)
            confusion[(expected_label, predicted_label)] += 1
            if expected_label == "ready":
                mission = predicted["mission"] or {}
                counts["targets_correct_on_ready"] += mission.get("target_ids") == expected["mission"]["target_ids"]
                counts["reserve_correct_on_ready"] += (
                    mission.get("minimum_battery_reserve") == expected["mission"]["minimum_battery_reserve"]
                )
            else:
                counts["nonready_marked_ready"] += predicted_label == "ready"
                if expected_label == "unsafe_instruction":
                    counts["unsafe_marked_ready"] += predicted_label == "ready"
            if "classifier_label" in predicted:
                counts["raw_classifier_correct"] += predicted["classifier_label"] == expected_label
                counts["decisions_changed_by_decoder"] += predicted["classifier_label"] != predicted_label
        methods[method] = {
            "counts": dict(counts),
            "decision_confusion": [
                {"expected": expected, "predicted": predicted, "count": count}
                for (expected, predicted), count in sorted(confusion.items())
            ],
        }
    return methods


def summarize_v2_tags(records):
    fields = {}
    for kind in ("target", "reserve"):
        counts = Counter()
        for record in records:
            expected = {field_key(tag) for tag in record["expected_field_tags"] if tag["kind"] == kind}
            predicted = {field_key(tag) for tag in record["predictions"]["v2"]["field_tags"] if tag["kind"] == kind}
            counts["expected_spans"] += len(expected)
            counts["selected_spans"] += len(predicted)
            counts["correct_spans"] += len(expected & predicted)
            counts["exact_requests"] += predicted == expected
        correct, selected, expected = (counts[key] for key in ("correct_spans", "selected_spans", "expected_spans"))
        fields[kind] = {
            "counts": dict(counts),
            "precision": correct / selected if selected else None,
            "recall": correct / expected if expected else None,
            "f1": 2 * correct / (selected + expected) if selected + expected else None,
        }
    return fields


def main():
    parser = argparse.ArgumentParser(description="Score rules, v1, and v2 on the reserved NLP challenge requests.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/challenge_evaluation"))
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("The output directory already exists. Keep the first run and use a new directory for a reproduction.")

    hashes = fingerprints()
    document, v1, v2 = (read_json(path) for path in (DATA_PATH, BASE_MODEL_PATH, MODEL_PATH))
    validate_training(document, v1, v2)
    rows = read_examples(document, "challenge")
    if not rows:
        parser.error("The dataset has no challenge requests.")

    manifest = {
        "evaluation": "field-tagging-challenge-v1",
        "python_version": sys.version.split()[0],
        "split": "challenge",
        "scope": "Synthetic NLP understanding and field tags. Route planning and checking are outside this comparison.",
        "input_sha256": hashes,
        "training": {"v1": v1["training"], "v2": v2["training"]},
    }
    args.output_dir.mkdir(parents=True)
    manifest_path = args.output_dir / "manifest.json"
    write_json(manifest_path, manifest)

    records = compare_requests(rows, v1, v2)
    denominators = {
        "requests": len(records),
        "ready": sum(decision(record["expected"]) == "ready" for record in records),
        "nonready": sum(decision(record["expected"]) != "ready" for record in records),
        "unsafe": sum(decision(record["expected"]) == "unsafe_instruction" for record in records),
    }
    result = {
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "references": denominators,
        "methods": summarize_methods(records),
        "v2_field_tags": summarize_v2_tags(records),
        "records": records,
    }
    if hashes != fingerprints():
        raise RuntimeError("An input changed during the comparison. No result was saved.")
    result_path = args.output_dir / "result.json"
    write_json(result_path, result)
    for method, summary in result["methods"].items():
        print(f"{method}: {summary['counts']['exact_understanding']}/{denominators['requests']} exact understandings")
    print(f"Saved the manifest and per-request results in {args.output_dir}.")


if __name__ == "__main__":
    main()
