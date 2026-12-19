import math
import random
import re

from safe_flight.rules import non_ready
from safe_flight.slots import battery_amounts, extract_slots, target_mentions


def text_features(request, scenario):
    text = request.lower()
    mentions = target_mentions(text, scenario)
    for match, target_id in reversed(mentions):
        replacement = " known_target " if target_id else " unknown_target "
        text = text[:match.start()] + replacement + text[match.end():]
    text = re.sub(r"-?\d+", " number ", text)
    tokens = re.findall(r"[a-z_]+|%", text)
    features = {f"word:{word}": 1.0 for word in tokens}
    for first, second in zip(tokens, tokens[1:]):
        features[f"pair:{first}/{second}"] = 1.0
    amounts = battery_amounts(request)
    features["context:reserve_below_policy"] = float(any(
        amount < scenario["battery"]["minimum_reserve"] for amount in amounts
    ))
    return features


def probabilities(scores):
    largest = max(scores)
    exponentials = [math.exp(score - largest) for score in scores]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def sparse_vector(features, vocabulary):
    values = [(vocabulary[name], value) for name, value in features.items() if name in vocabulary and value]
    norm = math.sqrt(sum(value * value for _, value in values)) or 1.0
    return [(index, value / norm) for index, value in values]


def fit_classifier(inputs, labels, seed=682, epochs=200, learning_rate=0.2, regularization=0.001):
    if not inputs or len(inputs) != len(labels):
        raise ValueError("Training inputs and labels must be nonempty and aligned.")
    classes = sorted(set(labels))
    if len(classes) < 2:
        raise ValueError("Training requires at least two decision classes.")
    vocabulary = {name: index for index, name in enumerate(sorted({name for row in inputs for name in row}))}
    vectors = [sparse_vector(row, vocabulary) for row in inputs]
    weights = [[0.0] * len(vocabulary) for _ in classes]
    biases = [0.0] * len(classes)
    label_indices = {label: index for index, label in enumerate(classes)}
    rng = random.Random(seed)
    order = list(range(len(labels)))
    weight_decay = 1.0 - learning_rate * regularization
    for _ in range(epochs):
        rng.shuffle(order)
        for example_index in order:
            vector = vectors[example_index]
            expected_class = label_indices[labels[example_index]]
            scores = [
                bias + sum(class_weights[index] * value for index, value in vector)
                for class_weights, bias in zip(weights, biases)
            ]
            predicted = probabilities(scores)
            for class_index, class_weights in enumerate(weights):
                error = predicted[class_index] - float(class_index == expected_class)
                for index in range(len(class_weights)):
                    class_weights[index] *= weight_decay
                for index, value in vector:
                    class_weights[index] -= learning_rate * error * value
                biases[class_index] -= learning_rate * error
    return {
        "model_version": 1,
        "method": "softmax_logistic_regression_with_rule_slots",
        "classes": classes,
        "vocabulary": vocabulary,
        "weights": weights,
        "biases": biases,
        "settings": {"seed": seed, "epochs": epochs, "learning_rate": learning_rate, "regularization": regularization},
    }


def predict_label(model, request, scenario):
    vector = sparse_vector(text_features(request, scenario), model["vocabulary"])
    scores = [
        bias + sum(row[index] * value for index, value in vector)
        for row, bias in zip(model["weights"], model["biases"])
    ]
    return model["classes"][max(range(len(scores)), key=scores.__getitem__)]


def understand_learned(model, request, scenario):
    label = predict_label(model, request, scenario)
    if label != "ready":
        result = non_ready(label)
    else:
        mission, reason = extract_slots(request, scenario)
        result = non_ready(reason) if reason else {
            "status": "ready", "mission": mission, "reason_code": None,
            "message": "Learned decision with rule-extracted targets and reserve. Review the interpreted mission.",
        }
    return {**result, "classifier_label": label}
