"""Suggest dishes from a photo and estimate calories for a confirmed portion."""

import argparse
import csv
import math
from pathlib import Path

from recognition_data import ROOT, prediction_choices, read_labels


def suggest_dishes(photo, model_dir):
    import torch
    from train_pytorch import MODEL_FILE, WEIGHTS, load_checkpoint, phone_probabilities

    torch.set_num_threads(4)
    labels = read_labels(model_dir)
    if not labels:
        raise ValueError("The saved model has no dish labels.")

    model = load_checkpoint(model_dir / MODEL_FILE, len(labels))
    scores = phone_probabilities(model, WEIGHTS.transforms(), photo)
    return prediction_choices(labels, scores, limit=3)


def choose(prompt, options):
    for number, option in enumerate(options, start=1):
        print(f"  {number}. {option}")
    print("  0. Stop")

    while True:
        answer = input(prompt).strip()
        try:
            number = int(answer)
        except ValueError:
            number = -1
        if number == 0:
            return None
        if 1 <= number <= len(options):
            return number - 1
        print(f"Enter a number from 0 to {len(options)}.")


def read_references(nutrition_file, dish):
    with nutrition_file.open(encoding="utf-8", newline="") as file:
        return [
            row for row in csv.DictReader(file, delimiter="\t")
            if row["dish_id"] == dish and (row["kcal_per_100g"] or row["kcal_per_serving"])
        ]


def portion_rate(reference):
    if reference["kcal_per_100g"]:
        return float(reference["kcal_per_100g"]) / 100, "grams"

    calories = float(reference["kcal_per_serving"])
    if reference["serving_g"]:
        return calories / float(reference["serving_g"]), "grams"

    return calories, "servings"


def ask_portion(unit):
    while True:
        answer = input(f"How many {unit} did you eat? Enter q to stop. ").strip()
        if answer.lower() == "q":
            return None
        try:
            amount = float(answer)
        except ValueError:
            amount = 0
        if math.isfinite(amount) and amount > 0:
            return amount
        print("Enter a positive number.")


def track_meal(photo, model_dir, nutrition_file):
    guesses = suggest_dishes(photo, model_dir)
    print("\nPossible dishes")
    options = [f"{guess['dish'].replace('_', ' ').title()} ({guess['score']:.1%})" for guess in guesses]
    choice = choose("Which dish is it? ", options)
    if choice is None:
        return

    dish = guesses[choice]["dish"]
    references = read_references(nutrition_file, dish)
    if not references:
        print(f"No calorie reference is available for {dish.replace('_', ' ')}.")
        return

    print("\nWhich reference best matches your dish?")
    choice = choose("Choose a reference: ", [row["variant"] for row in references])
    if choice is None:
        return

    reference = references[choice]
    calories_per_unit, unit = portion_rate(reference)
    if unit == "servings":
        print(f"Serving in this reference: {reference['serving_description'] or 'one listed serving'}")
    amount = ask_portion(unit)
    if amount is None:
        return

    calories = calories_per_unit * amount
    if not math.isfinite(calories) or calories < 0:
        raise ValueError("This reference and portion do not give a valid calorie estimate.")

    print(f"\nEstimated calories: {calories:.0f} kcal for {amount:g} {unit}.")
    print(f"Reference: {reference['variant']}")
    print(f"Source: {reference['source']} ({reference['source_record']})")
    print(reference["source_url"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path, help="Path to a meal photo")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "runs" / "regional-40" / "pytorch")
    parser.add_argument("--nutrition", type=Path, default=ROOT / "dataset" / "nutrition.tsv")
    args = parser.parse_args()

    try:
        track_meal(args.photo, args.model_dir, args.nutrition)
    except (EOFError, KeyboardInterrupt):
        print("\nStopped.")
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"Could not track meal: {error}\n")


if __name__ == "__main__":
    main()
