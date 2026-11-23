"""Load the shared dataset and score both recognition models."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
MINIMUMS = {"train": 25, "validation": 4, "test": 4}
BATCH_SIZE = 16


def arguments(framework):
    parser = argparse.ArgumentParser(description=f"Run the {framework} recognition benchmark.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "dataset" / "photos.tsv")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke-test", action="store_true", help="Train one epoch and predict a validation photo.")
    mode.add_argument("--predict", type=Path, metavar="PHOTO", help="Predict with an existing checkpoint.")
    mode.add_argument("--predict-batch", action="store_true", help="Read a JSON list of photo paths from stdin.")
    args = parser.parse_args()
    if args.epochs < 1 or not 0 <= args.seed < 2**32:
        parser.error("Use a positive epoch count and a seed from 0 to 4294967295.")
    if args.output_dir is None:
        name = f"{framework}-smoke" if args.smoke_test else framework
        args.output_dir = ROOT / "runs" / name
    if args.smoke_test:
        args.epochs = 1
    return args


def load_dataset(manifest):
    manifest = manifest.resolve()
    folder = manifest.parent
    with manifest.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        required = {"dish_id", "split", "status", "path", "source_group", "sha256"}
        if not required <= set(reader.fieldnames or ()):
            raise ValueError(f"Missing required columns in {manifest}")
        rows = [row for row in reader if row["status"] == "candidate"]

    if any(row["split"] not in MINIMUMS or not row["dish_id"] for row in rows):
        raise ValueError("The manifest has a candidate with an invalid split or dish label.")
    counts = Counter((row["dish_id"], row["split"]) for row in rows)
    dishes = sorted({dish for dish, _ in counts})
    labels = [
        dish for dish in dishes
        if all(counts[dish, split] >= minimum for split, minimum in MINIMUMS.items())
    ]
    if len(labels) < 2:
        raise ValueError("Need at least two dishes with enough photos in every split.")

    label_ids = {dish: index for index, dish in enumerate(labels)}
    splits = {split: [] for split in MINIMUMS}
    split_by_group = {}
    seen_hashes = set()
    seen_paths = set()
    for row in rows:
        dish = row["dish_id"]
        if dish not in label_ids:
            continue
        split = row["split"]
        path = (folder / row["path"]).resolve()
        checksum = row["sha256"]
        group = row["source_group"]

        if not path.is_relative_to(folder) or not path.is_file():
            raise ValueError(f"Missing image or image outside the dataset: {row['path']}")
        if path in seen_paths or not checksum or checksum in seen_hashes:
            raise ValueError(f"Duplicate image or missing checksum: {path}")
        if not group or split_by_group.setdefault(group, split) != split:
            raise ValueError(f"Missing source group or group shared between splits: {group}")
        seen_paths.add(path)
        seen_hashes.add(checksum)
        splits[split].append((str(path), label_ids[dish]))
    return labels, splits


def read_labels(output_dir):
    run = json.loads((output_dir / "run.json").read_text(encoding="utf-8"))
    return run["labels"]


def score(labels, actual, predicted):
    if not actual or len(actual) != len(predicted):
        raise ValueError("Scoring needs matching, nonempty labels and predictions.")
    matrix = [[0 for _ in labels] for _ in labels]
    for actual_id, predicted_id in zip(actual, predicted):
        if not (0 <= actual_id < len(labels) and 0 <= predicted_id < len(labels)):
            raise ValueError("Label index is outside the class mapping.")
        matrix[actual_id][predicted_id] += 1

    per_dish = {}
    for index, (label, row) in enumerate(zip(labels, matrix)):
        photo_count = sum(row)
        correct = row[index]
        per_dish[label] = {
            "photos": photo_count,
            "correct": correct,
            "accuracy": correct / photo_count if photo_count else None,
        }

    dish_accuracies = [row["accuracy"] for row in per_dish.values() if row["photos"]]
    return {
        "accuracy": sum(row["correct"] for row in per_dish.values()) / len(actual),
        "per_dish": per_dish,
        "macro_accuracy": sum(dish_accuracies) / len(dish_accuracies),
        "confusion_matrix": matrix,
    }


def save_run(args, framework, version, weights, labels, splits, history, predictions):
    data = {
        "framework": framework,
        "version": version,
        "weights": weights,
        "seed": args.seed,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "labels": labels,
        "split_counts": {split: len(photos) for split, photos in splits.items()},
        "history": history,
        "best_epoch": min(history, key=lambda entry: entry["val_loss"])["epoch"],
    }
    if predictions is not None:
        actual = [label for _, label in splits["test"]]
        train_counts = Counter(label for _, label in splits["train"])
        # The labels are sorted, so ties go to the dish that comes first alphabetically.
        majority = max(range(len(labels)), key=train_counts.__getitem__)
        data["model"] = score(labels, actual, predictions)
        data["baseline"] = score(labels, actual, [majority] * len(actual))
        data["baseline"]["dish"] = labels[majority]

        dataset_folder = args.manifest.resolve().parent
        data["test_predictions"] = [
            {
                "path": Path(path).relative_to(dataset_folder).as_posix(),
                "actual": labels[actual_id],
                "predicted": labels[predicted_id],
            }
            for (path, actual_id), predicted_id in zip(splits["test"], predictions)
        ]

    path = args.output_dir / "run.json"
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if predictions is not None:
        print(f"Test accuracy: {data['model']['accuracy']:.1%}")
        print(f"Mean per-dish test accuracy: {data['model']['macro_accuracy']:.1%}")
        print(f"Majority-class baseline: {data['baseline']['accuracy']:.1%}")
    print(f"Saved results to {path}")


def prediction_choices(labels, probabilities, limit):
    if len(probabilities) != len(labels) or any(not math.isfinite(value) for value in probabilities):
        raise ValueError("The model did not return a finite score for every dish.")
    ranked = sorted(range(len(labels)), key=lambda index: probabilities[index], reverse=True)
    return [
        {"dish": labels[index], "score": float(probabilities[index])}
        for index in ranked[:limit]
    ]


def show_prediction(path, labels, probabilities):
    best = prediction_choices(labels, probabilities, limit=1)[0]
    print(f"{Path(path).name}: {best['dish']} ({best['score']:.1%})")


def print_batch_predictions(labels, predict):
    paths = json.load(sys.stdin)
    if not isinstance(paths, list) or not all(isinstance(path, str) and path for path in paths):
        raise ValueError("Expected a JSON list of photo paths.")
    results = []
    for path in paths:
        try:
            results.append(prediction_choices(labels, predict(Path(path)), limit=3))
        except (OSError, ValueError) as error:
            raise ValueError(f"Could not predict {path}: {error}") from error
    print(json.dumps(results, allow_nan=False))
