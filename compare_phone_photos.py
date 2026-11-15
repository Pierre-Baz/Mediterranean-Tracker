"""Compare the saved TensorFlow and PyTorch models on fresh phone photos."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

from recognition_data import ROOT, score


MODEL_DIR = ROOT / "runs" / "expanded-26"
BENCHMARK = ROOT / "dataset" / "photos_expanded.tsv"
PHOTO_DIR = ROOT / "dataset" / "phone_test"
REPORT_DIR = ROOT / "runs" / "phone_test"
MODELS = {"tensorflow": "mobilenet_v2.keras", "pytorch": "mobilenet_v2.pt"}
OTHER = "other"
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_models():
    runs = {}
    for framework in MODELS:
        path = MODEL_DIR / framework / "run.json"
        runs[framework] = json.loads(path.read_text(encoding="utf-8"))
    tensorflow, pytorch = runs.values()
    for field in ("labels", "manifest_sha256"):
        if tensorflow[field] != pytorch[field]:
            raise ValueError(f"The two saved runs have different {field}.")
    if tensorflow["baseline"]["dish"] != pytorch["baseline"]["dish"]:
        raise ValueError("The two saved runs have different majority baselines.")
    return runs


def benchmark_hashes(expected):
    if checksum(BENCHMARK) != expected:
        raise ValueError("The benchmark manifest no longer matches the saved checkpoints.")
    with BENCHMARK.open(encoding="utf-8", newline="") as file:
        return {
            row[field].lower()
            for row in csv.DictReader(file, delimiter="\t")
            for field in ("sha256", "original_hash")
            if row[field]
        }


def find_photos(folder, labels, existing_hashes):
    photos = []
    seen_hashes = set()
    sessions = set()
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.name.lower() in {"desktop.ini", "thumbs.db", ".ds_store"}:
            continue
        relative = path.relative_to(folder)
        if path.suffix.lower() not in IMAGE_TYPES:
            raise ValueError(f"Export {relative} as JPG or PNG before testing.")
        if not path.resolve().is_relative_to(folder) or len(relative.parts) != 3:
            raise ValueError(f"Use dish_id/session/photo.jpg inside the photo folder for {relative}.")
        dish, session, _ = relative.parts
        if dish not in labels and dish != OTHER:
            raise ValueError(f"Unknown dish folder {dish}. Use a model label or {OTHER}.")
        if (dish, session) in sessions:
            raise ValueError(f"Keep one photo per dish and session in {dish}/{session}.")
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
            file.seek(0)
            # Commons records use SHA-1 for originals. Releases and normalized images use SHA-256.
            original_hash = hashlib.file_digest(file, "sha1").hexdigest()
        if digest in existing_hashes or original_hash in existing_hashes:
            raise ValueError(f"{relative} is an exact copy of a benchmark image.")
        if digest in seen_hashes:
            raise ValueError(f"{relative} repeats another phone image.")
        seen_hashes.add(digest)
        sessions.add((dish, session))
        photos.append({
            "photo": relative.as_posix(), "dish": dish, "session": session, "sha256": digest,
        })
    if not photos:
        raise ValueError("No phone photos found. Run with --setup, then add JPG or PNG files.")
    return photos


def predict(framework, folder, photos):
    python = ROOT / ".venv" / framework / "Scripts" / "python.exe"
    command = [
        str(python), "-X", "utf8", str(ROOT / f"train_{framework}.py"),
        "--output-dir", str(MODEL_DIR / framework), "--predict-batch",
    ]
    result = subprocess.run(
        command, cwd=ROOT, input=json.dumps([str(folder / photo["photo"]) for photo in photos]),
        text=True, encoding="utf-8", capture_output=True,
    )
    if result.returncode:
        detail = result.stderr.strip().splitlines()
        raise ValueError(f"{framework} prediction failed. {detail[-1] if detail else 'Check the model environment.'}")
    predictions = json.loads(result.stdout)
    if len(predictions) != len(photos):
        raise ValueError(f"{framework} did not return one prediction per photo.")
    return predictions


def evaluate(labels, baseline, photos):
    known = [photo for photo in photos if photo["dish"] != OTHER]
    if not known:
        return {}
    ids = {label: index for index, label in enumerate(labels)}
    actual = [ids[photo["dish"]] for photo in known]
    metrics = {}
    for framework in MODELS:
        choices = [photo[framework] for photo in known]
        predicted = [ids[top[0]["dish"]] for top in choices]
        metrics[framework] = score(labels, actual, predicted)
        metrics[framework]["top3_hits"] = sum(
            photo["dish"] in {item["dish"] for item in top}
            for photo, top in zip(known, choices)
        )
    metrics["baseline"] = score(labels, actual, [ids[baseline]] * len(known))
    return metrics


def write_report(output, report):
    photos = report["photos"]
    metrics = report["metrics"]
    known = sum(photo["dish"] != OTHER for photo in photos)
    lines = [
        "# Phone photo recognition test",
        "",
        f"Scored {known} photos of supported dishes. Reviewed {len(photos) - known} out-of-set examples.",
        "The models always suggest a trained dish. Out-of-set examples show those guesses and are excluded from accuracy.",
        "The scores beside guesses are model outputs. They have not been calibrated on phone photos.",
        "",
    ]
    if known:
        lines.extend([
            "| Model | Top-1 accuracy | Top-3 accuracy | Mean per-dish top-1 |",
            "| --- | ---: | ---: | ---: |",
        ])
        for name, result in metrics.items():
            top3 = f"{result['top3_hits'] / known:.1%}" if name in MODELS else "—"
            display = f"Always guess {report['baseline_dish']}" if name == "baseline" else name
            lines.append(f"| {display} | {result['accuracy']:.1%} | {top3} | {result['macro_accuracy']:.1%} |")
        lines.extend(["", "| Dish | TensorFlow correct | PyTorch correct |", "| --- | ---: | ---: |"])
        for dish, row in metrics["tensorflow"]["per_dish"].items():
            if row["photos"]:
                other = metrics["pytorch"]["per_dish"][dish]
                lines.append(f"| {dish} | {row['correct']}/{row['photos']} | {other['correct']}/{row['photos']} |")
        lines.append("")
    lines.extend([
        "| Photo | Actual dish | TensorFlow best guess | PyTorch best guess |",
        "| --- | --- | --- | --- |",
    ])
    for photo in photos:
        guesses = [photo[framework][0] for framework in MODELS]
        tf, pt = [f"{guess['dish']} ({guess['score']:.1%})" for guess in guesses]
        lines.append(f"| {photo['photo']} | {photo['dish']} | {tf} | {pt} |")
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", action="store_true", help="Create empty folders for the trained dishes.")
    parser.add_argument("--photos", type=Path, default=PHOTO_DIR)
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args()
    folder = args.photos.resolve()
    output = args.output_dir.resolve()
    if not (folder.is_relative_to(PHOTO_DIR) or folder.is_relative_to(ROOT / "runs")):
        parser.error("Keep phone photos under dataset/phone_test or runs.")
    if not output.is_relative_to(ROOT / "runs"):
        parser.error("Keep the reports under runs.")
    try:
        runs = read_models()
        run = runs["tensorflow"]
        labels = run["labels"]
        if args.setup:
            for label in [*labels, OTHER]:
                (folder / label).mkdir(parents=True, exist_ok=True)
            print(f"Phone photo folders ready at {folder}")
            return
        photos = find_photos(folder, labels, benchmark_hashes(run["manifest_sha256"]))
        models = {}
        for framework, filename in MODELS.items():
            checkpoint = MODEL_DIR / framework / filename
            models[framework] = {"sha256": checksum(checkpoint), "version": runs[framework]["version"]}
            for photo, choices in zip(photos, predict(framework, folder, photos)):
                photo[framework] = choices
        baseline = run["baseline"]["dish"]
        report = {
            "models": models, "benchmark_sha256": run["manifest_sha256"], "baseline_dish": baseline,
            "metrics": evaluate(labels, baseline, photos), "photos": photos,
        }
        write_report(output, report)
        print(f"Compared {len(photos)} photos. Open {output / 'comparison.md'}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
