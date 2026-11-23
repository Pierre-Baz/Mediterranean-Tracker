"""Estimate a meal's calories from a photo and keep a local meal history."""

import argparse
from contextlib import closing
import csv
from datetime import date, datetime
import math
from pathlib import Path
import sqlite3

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


def read_references(nutrition_file):
    references = {}
    with nutrition_file.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            if row["kcal_per_100g"] or row["kcal_per_serving"]:
                references.setdefault(row["dish_id"], []).append(row)
    return references


def choose_dish(dishes, catalog):
    names = {dish: dish.replace("_", " ").title() for dish in sorted(dishes)}
    search_terms = {dish: [name] for dish, name in names.items()}

    if catalog.is_file():
        with catalog.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file, delimiter="\t"):
                dish = row["dish_id"]
                if dish in names:
                    names[dish] = row["name"]
                    search_terms[dish].append(row["name"])
                    search_terms[dish].extend(row["search_terms"].split("|"))

    while True:
        query = input("Search for a dish, or press Enter to stop. ").strip()
        if not query:
            return None
        query = query.replace("_", " ").casefold()
        matches = [
            dish for dish, terms in search_terms.items()
            if any(query in term.casefold() for term in terms)
        ]
        if matches:
            choice = choose("Which dish is it? ", [names[dish] for dish in matches])
            return matches[choice] if choice is not None else None
        print("No dishes with a calorie reference matched. Try another name.")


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


def save_meal(history_file, dish, reference, amount, unit, calories):
    history_file.parent.mkdir(parents=True, exist_ok=True)
    saved_at = datetime.now().astimezone().isoformat(timespec="seconds")

    with closing(sqlite3.connect(history_file)) as database, database:
        database.execute("""
            CREATE TABLE IF NOT EXISTS meals (
                saved_at TEXT NOT NULL,
                dish TEXT NOT NULL,
                reference TEXT NOT NULL,
                portion REAL NOT NULL,
                unit TEXT NOT NULL,
                calories REAL NOT NULL,
                source_url TEXT NOT NULL
            )
        """)
        database.execute(
            """
            INSERT INTO meals (saved_at, dish, reference, portion, unit, calories, source_url)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (saved_at, dish, reference["variant"], amount, unit, calories, reference["source_url"]),
        )


def show_today(history_file):
    # Pierre, add a way to fix a portion here if someone saved the wrong amount.
    today = date.today().isoformat()
    meals = []
    if history_file.is_file():
        with closing(sqlite3.connect(history_file)) as database:
            meals = database.execute(
                """
                SELECT substr(saved_at, 12, 5), dish, portion, unit, calories
                FROM meals
                WHERE saved_at LIKE ?
                ORDER BY saved_at, rowid
                """,
                (f"{today}T%",),
            ).fetchall()

    print(f"Meals for {today}")
    total = 0.0
    for saved_time, dish, portion, unit, calories in meals:
        name = dish.replace("_", " ").title()
        print(f"  {saved_time}  {name} ({portion:g} {unit}) | {calories:.0f} kcal")
        total += calories
    if not meals:
        print("No meals saved today.")
    print(f"Estimated total: {total:.0f} kcal")


def track_meal(photo, model_dir, nutrition_file, history_file):
    dish = None
    if photo is not None:
        guesses = suggest_dishes(photo, model_dir)
        print("\nPossible dishes")
        options = [f"{guess['dish'].replace('_', ' ').title()} ({guess['score']:.1%})" for guess in guesses]
        options.append("Choose a different dish")
        choice = choose("Which dish is it? ", options)
        if choice is None:
            return
        if choice < len(guesses):
            dish = guesses[choice]["dish"]

    references_by_dish = read_references(nutrition_file)
    if dish is None:
        dish = choose_dish(references_by_dish, nutrition_file.with_name("dishes.tsv"))
        if dish is None:
            return

    references = references_by_dish.get(dish, [])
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
    calories = round(calories, 0)

    print(f"\nEstimated calories: {calories:.0f} kcal for {amount:g} {unit}.")
    print(f"Reference: {reference['variant']}")
    print(f"Source: {reference['source']} ({reference['source_record']})")
    print(reference["source_url"])
    if input("Save this meal for today? [y/N] ").strip().lower() in {"y", "yes"}:
        save_meal(history_file, dish, reference, amount, unit, calories)
        print("Meal saved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("photo", nargs="?", type=Path, help="Path to a meal photo")
    mode.add_argument("--manual", action="store_true", help="Search for a dish without using a photo")
    mode.add_argument("--today", action="store_true", help="Show today's saved meals and calorie total")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "runs" / "regional-40" / "pytorch")
    parser.add_argument("--nutrition", type=Path, default=ROOT / "dataset" / "nutrition.tsv")
    parser.add_argument("--history", type=Path, default=ROOT / "runs" / "meal_history.sqlite3")
    args = parser.parse_args()

    try:
        if args.today:
            show_today(args.history)
        else:
            track_meal(args.photo, args.model_dir, args.nutrition, args.history)
    except (EOFError, KeyboardInterrupt):
        print("\nStopped.")
    except (OSError, ValueError, RuntimeError, KeyError, sqlite3.Error) as error:
        parser.exit(1, f"Could not track meal: {error}\n")


if __name__ == "__main__":
    main()
