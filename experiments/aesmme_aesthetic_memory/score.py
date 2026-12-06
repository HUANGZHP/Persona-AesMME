"""Score complete forum-runner predictions against one package's private labels."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


BINARY_CLASSES = ("positive", "negative")


def index(rows, key):
    result = {}
    for row in rows:
        identifier = row[key]
        if identifier in result:
            raise ValueError(f"Duplicate {key}: {identifier}")
        result[identifier] = row
    return result


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def metrics(records):
    correct = sum(expected == predicted for expected, predicted in records)
    return {"correct": correct, "total": len(records), "accuracy": correct / len(records)}


def binary_metrics(records):
    counts = Counter(records)
    confusion = {
        actual: {predicted: counts[actual, predicted] for predicted in BINARY_CLASSES}
        for actual in BINARY_CLASSES
    }
    per_class = {}
    for label in BINARY_CLASSES:
        tp = confusion[label][label]
        support = sum(confusion[label].values())
        predicted = sum(row[label] for row in confusion.values())
        per_class[label] = {
            "support": support,
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / support if support else 0.0,
            "f1": 2 * tp / (support + predicted) if support + predicted else 0.0,
        }
    return {
        "macro_f1": sum(row["f1"] for row in per_class.values()) / len(BINARY_CLASSES),
        "balanced_accuracy": (
            sum(row["recall"] for row in per_class.values()) / len(BINARY_CLASSES)
            if all(row["support"] for row in per_class.values()) else None
        ),
        "per_class": per_class,
        "confusion_matrix": confusion,
    }


def score(package, predictions, *, baseline_only=False):
    private = package / "evaluation_private"
    gold = index(read_jsonl(private / "gold.jsonl"), "question_id")
    review = index(read_jsonl(private / "review_status.jsonl"), "question_id")
    answers = index(json.loads(predictions.read_text(encoding="utf-8")), "question_id")
    questions = {}
    for path in sorted((package / "dataset" / "model_inputs_en").glob("*.json")):
        user = json.loads(path.read_text(encoding="utf-8"))
        for qid, question in index(user["questions"], "id").items():
            if qid in questions:
                raise ValueError(f"Duplicate dataset question: {qid}")
            questions[qid] = (user["user_id"], question)
    if not gold or gold.keys() != review.keys() or gold.keys() != questions.keys():
        raise ValueError("Questions and private evaluation files differ")
    if gold.keys() != answers.keys():
        missing = gold.keys() - answers.keys()
        extra = answers.keys() - gold.keys()
        raise ValueError(f"Prediction coverage differs: {len(missing)} missing, {len(extra)} extra")

    held = {qid for qid, status in review.items() if status["recommended_scoring_hold"]}
    by_arm = defaultdict(lambda: defaultdict(list))
    for qid, actual in answers.items():
        uid, question = questions[qid]
        label = gold[qid]
        if actual["user_id"] != uid or label["user_id"] != uid or actual["history_id"] != question["history_id"]:
            raise ValueError(f"User or history mismatch: {qid}")
        expected_arms = {"baseline"} if baseline_only else {"baseline", "with_mam"}
        if set(actual["arms"]) != expected_arms:
            raise ValueError(f"Expected prediction arms {sorted(expected_arms)}: {qid}")
        options = {option["label"]: option for option in question["options"]}
        kind = label["task_type"]
        expected = label["correct_option"]
        if kind == "binary_preference":
            categories = {key: option["text"].strip().lower() for key, option in options.items()}
            if len(categories) != len(BINARY_CLASSES) or set(categories.values()) != set(BINARY_CLASSES):
                raise ValueError(f"Invalid binary options: {qid}")
            if label["category"] != categories.get(expected):
                raise ValueError(f"Invalid binary answer category: {qid}")
        for arm, entry in actual["arms"].items():
            prediction = entry["prediction"]
            if expected not in options or prediction not in options:
                raise ValueError(f"Invalid answer label: {qid}")
            if kind == "binary_preference":
                pair = (categories[expected], categories[prediction])
            else:
                pair = (expected, prediction)
            by_arm[arm][kind].append((qid, pair))

    summary = {}
    for arm, tasks in by_arm.items():
        summary[arm] = {}
        for kind, records in tasks.items():
            subsets = {"all_candidates": [pair for _, pair in records]}
            if any(qid in held for qid, _ in records):
                subsets["excluding_recommended_holds"] = [pair for qid, pair in records if qid not in held]
            report = {}
            for scope, pairs in subsets.items():
                if pairs:
                    report[scope] = metrics(pairs)
                    if kind == "binary_preference":
                        report[scope].update(binary_metrics(pairs))
            summary[arm][kind] = report
    return {"questions": len(gold), "recommended_scoring_holds": len(held),
            "formally_approved_gold": sum(label["approved"] for label in gold.values()),
            "arms": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--baseline-only", action="store_true", help="Score a standalone architecture run")
    args = parser.parse_args()
    print(json.dumps(score(args.package, args.predictions, baseline_only=args.baseline_only), indent=2))


if __name__ == "__main__":
    main()
