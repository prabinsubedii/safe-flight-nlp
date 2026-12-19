import argparse
import hashlib
import json
from pathlib import Path

from safe_flight.learning import fit_classifier, text_features
from safe_flight.rules import MESSAGES
from safe_flight.world import validate_scenario


SCENARIO_FIELDS = ("width", "height", "home", "targets", "restricted_zones", "battery")


def scenario_context(raw):
    return {key: raw[key] for key in SCENARIO_FIELDS}


def training_rows(document):
    if document["schema_version"] != 1:
        raise ValueError("Only schema version 1 is supported.")
    scenarios = {}
    for raw in document["scenarios"]:
        if raw["scenario_id"] in scenarios:
            raise ValueError("Duplicate scenario ID.")
        scenarios[raw["scenario_id"]] = raw
    rows = []
    for example in document["examples"]:
        if example["split"] != "train":
            continue
        raw = scenarios[example["scenario_id"]]
        if raw["split"] != "train":
            raise ValueError("Training example references a non-training scenario.")
        context = scenario_context(raw)
        validate_scenario(context)
        expected = example["expected"]["understanding"]
        label = "ready" if expected["status"] == "ready" else expected["reason_code"]
        if label != "ready" and label not in MESSAGES:
            raise ValueError("Unknown training decision class.")
        rows.append({"request": example["request"], "scenario": context, "label": label})
    return rows


def train_model(document):
    rows = training_rows(document)
    inputs = [text_features(row["request"], row["scenario"]) for row in rows]
    model = fit_classifier(inputs, [row["label"] for row in rows])
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()
    model["training"] = {"split": "train", "count": len(rows), "rows_sha256": digest}
    return model


def main():
    parser = argparse.ArgumentParser(description="Fit the SafeFlight hybrid NLP baseline on training records only.")
    parser.add_argument("--data", type=Path, default=Path("data/synthetic_missions.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/learned_model.json"))
    args = parser.parse_args()
    document = json.loads(args.data.read_text(encoding="utf-8"))
    model = train_model(document)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    print(f"Trained on {model['training']['count']} requests; saved {args.output}.")
    print(f"Decision classes: {len(model['classes'])}; features: {len(model['vocabulary'])}.")
    print("No development/test predictions or evaluation metrics were computed.")


if __name__ == "__main__":
    main()
