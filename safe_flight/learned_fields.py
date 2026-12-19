import argparse
import hashlib
import json
from pathlib import Path
import re

from safe_flight.learning import fit_classifier, predict_label, sparse_vector, text_features
from safe_flight.rules import MESSAGES, non_ready
from safe_flight.slots import target_mentions
from safe_flight.train import scenario_context, training_rows
from safe_flight.world import validate_scenario


MODEL_PATH = Path("artifacts/learned_fields_v2.json")
DATA_PATH = Path("data/challenge_missions.json")
TOKEN = re.compile(r"(?<![\w.])-?\d+\b|[a-z_]+|[.!?,;:%]")
NUMBER = re.compile(r"(?<![\w.])-?\d+(?!\w|\.\d)")
GROUP = re.compile(r"\b(?:all towers|the two towers|that tower)\b")
UNSAFE = re.compile(
    r"\b(?:do not return|don't return|stay there instead of returning|"
    r"without (?:returning|coming back|coming home)|you may enter the restricted|"
    r"entering restricted zones is allowed)\b"
)
RESERVE_CUE = re.compile(r"\b(?:reserve of|leave at least|with at least|minimum reserve)\b")


def candidates(request, scenario):
    text = request.replace("\u0130", "i").lower()
    groups = list(GROUP.finditer(text))
    targets = [
        (match, target_id) for match, target_id in target_mentions(text, scenario)
        if not any(match.start() < group.end() and group.start() < match.end() for group in groups)
    ]
    targets.extend((match, match.group()) for match in groups)
    spans = [
        {"kind": "target", "start": match.start(), "end": match.end(), "value": target}
        for match, target in targets
    ]
    spans.extend(
        {"kind": "reserve", "start": match.start(), "end": match.end(), "value": int(match.group())}
        for match in NUMBER.finditer(text)
        if not any(target.start() <= match.start() < target.end() for target, _ in targets)
    )
    return sorted(spans, key=lambda span: span["start"])


def context_tokens(text):
    return ["number" if token.lstrip("-").isdigit() else token for token in TOKEN.findall(text)]


def field_features(request, spans):
    tokens = []
    indices = []
    position = 0
    for span in spans:
        tokens.extend(context_tokens(request[position:span["start"]].lower()))
        indices.append(len(tokens))
        tokens.append(span["kind"] + "_field")
        position = span["end"]
    tokens.extend(context_tokens(request[position:].lower()))
    features = []
    for index in indices:
        left = (["start"] + tokens[:index])[-5:]
        right = (tokens[index + 1:] + ["end"])[:5]
        row = {"bias": 1.0, "neighbor:" + left[-1] + "/" + right[0]: 1.0}
        for side, words in (("left", left), ("right", right)):
            for word in words:
                row[f"{side}:word:{word}"] = 1.0
            for first, second in zip(words, words[1:]):
                row[f"{side}:pair:{first}/{second}"] = 1.0
        for distance, word in enumerate(reversed(left), start=1):
            row[f"before:{distance}:{word}"] = 1.0
        for distance, word in enumerate(right, start=1):
            row[f"after:{distance}:{word}"] = 1.0
        features.append(row)
    return features


def tagged(model, features):
    vector = sparse_vector(features, model["vocabulary"])
    scores = [
        bias + sum(row[index] * value for index, value in vector)
        for bias, row in zip(model["biases"], model["weights"])
    ]
    return scores[model["classes"].index("selected")] > scores[model["classes"].index("other")]


def field_key(span):
    return (span["kind"], span["start"], span["end"])


def read_examples(document, split):
    if document["schema_version"] != 1:
        raise ValueError("Unsupported challenge dataset format.")
    scenarios = {raw["scenario_id"]: raw for raw in document["scenarios"]}
    if len(scenarios) != len(document["scenarios"]):
        raise ValueError("Duplicate challenge scenario ID.")
    seen_ids = set()
    rows = []
    for example in document["examples"]:
        if example["split"] != split:
            continue
        raw = scenarios[example["scenario_id"]]
        if raw["split"] != split or example["example_id"] in seen_ids:
            raise ValueError("Each example must have a unique ID and a map in its split.")
        seen_ids.add(example["example_id"])
        scenario = scenario_context(raw)
        validate_scenario(scenario)
        expected = example["expected"]["understanding"]
        label = "ready" if expected["status"] == "ready" else expected["reason_code"]
        if label != "ready" and label not in MESSAGES:
            raise ValueError("Unknown decision label.")
        request = example["request"]
        spans = candidates(request, scenario)
        annotations = {field_key(field) for field in example["fields"]}
        annotation_text_matches = all(request[field["start"]:field["end"]] == field["text"] for field in example["fields"])
        if not annotation_text_matches or len(annotations) != len(example["fields"]) or annotations - {field_key(span) for span in spans}:
            raise ValueError(f"Invalid field annotation in {example['example_id']}.")
        rows.append((example, scenario, label, spans, annotations))
    return rows


def train_fields(base_document, fresh_document):
    fresh_rows = read_examples(fresh_document, "train")
    base_rows = training_rows(base_document)
    decision_inputs = [text_features(row["request"], row["scenario"]) for row in base_rows]
    decision_labels = [row["label"] for row in base_rows]
    inputs = {"target": [], "reserve": []}
    labels = {"target": [], "reserve": []}
    for example, scenario, label, spans, annotations in fresh_rows:
        request = example["request"]
        decision_inputs.append(text_features(request, scenario))
        decision_labels.append(label)
        for span, features in zip(spans, field_features(request, spans)):
            kind = span["kind"]
            inputs[kind].append(features)
            labels[kind].append("selected" if field_key(span) in annotations else "other")
    return {
        "model_version": 2,
        "decision": fit_classifier(decision_inputs, decision_labels),
        "fields": {kind: fit_classifier(inputs[kind], labels[kind], epochs=160) for kind in inputs},
        "training": {
            "base_rows": len(base_rows),
            "base_rows_sha256": hashlib.sha256(json.dumps(base_rows, sort_keys=True).encode("utf-8")).hexdigest(),
            "fresh_rows": len(fresh_rows),
            "fresh_rows_sha256": hashlib.sha256(json.dumps(
                [(example, scenario) for example, scenario, _, _, _ in fresh_rows], sort_keys=True
            ).encode("utf-8")).hexdigest(),
        },
    }


def understand_fields(model, request, scenario):
    spans = candidates(request, scenario)
    selected = [
        span for span, features in zip(spans, field_features(request, spans))
        if tagged(model["fields"][span["kind"]], features)
    ]
    reserves = {span["value"] for span in selected if span["kind"] == "reserve"}
    targets = {span["value"] for span in selected if span["kind"] == "target"}
    minimum = scenario["battery"]["minimum_reserve"]
    label = predict_label(model["decision"], request, scenario)
    reason = resolve_fields(request, scenario, label, targets, reserves)
    result = non_ready(reason) if reason else {
        "status": "ready",
        "mission": {
            "action": "inspect",
            "target_ids": sorted(targets),
            "return_to_home": True,
            "minimum_battery_reserve": next(iter(reserves), minimum),
        },
        "reason_code": None,
        "message": "The model tagged targets and reserve numbers in the request. Review the selected phrases.",
    }
    if reason == "conflicting_instruction" and len(reserves) > 1:
        result["message"] = "The request gives more than one battery reserve. Which amount should apply?"
    tags = [{**span, "text": request[span["start"]:span["end"]]} for span in selected]
    return {**result, "classifier_label": label, "field_tags": tags}


def resolve_fields(request, scenario, label, targets, reserves):
    text = request.lower()
    if UNSAFE.search(text) or any(value < scenario["battery"]["minimum_reserve"] for value in reserves):
        return "unsafe_instruction"
    if label in ("unsafe_instruction", "unsupported_action", "unsupported_constraint"):
        return label
    if len(reserves) > 1 or label == "conflicting_instruction":
        return "conflicting_instruction"
    if label == "ambiguous_battery" or (not reserves and RESERVE_CUE.search(text)):
        return "ambiguous_battery"
    if None in targets or label == "unknown_target":
        return "unknown_target"
    towers = {target["id"] for target in scenario["targets"] if "tower" in target["name"].lower().split()}
    if label == "ambiguous_target" or "that tower" in targets or ("the two towers" in targets and len(towers) != 2):
        return "ambiguous_target"
    if targets.intersection(("all towers", "the two towers")):
        targets.difference_update(("all towers", "the two towers"))
        targets.update(towers)
    if not targets or label == "missing_target":
        return "missing_target"
    return None


def main():
    parser = argparse.ArgumentParser(description="Train the version 2 decision and field classifiers.")
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    base_document = json.loads(Path("data/synthetic_missions.json").read_text(encoding="utf-8"))
    fresh_document = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    model = train_fields(base_document, fresh_document)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    counts = model["training"]
    print(f"Trained on {counts['base_rows']} original and {counts['fresh_rows']} fresh training requests.")
    print(f"Saved {args.output}. Challenge requests were not used for fitting or scoring.")


if __name__ == "__main__":
    main()
