"""Estimate a meal's calories from a photo and keep a local meal history."""

import argparse
from contextlib import closing
import csv
import json
from datetime import date, datetime
import math
from pathlib import Path
import sqlite3

from recognition_data import ROOT, prediction_choices, read_labels


def suggest_dishes(photo, model_dir, explain=False):
    import torch
    from train_pytorch import MODEL_FILE, WEIGHTS, load_checkpoint, phone_probabilities

    torch.set_num_threads(4)
    labels = read_labels(model_dir)
    if not labels:
        raise ValueError("The saved model has no dish labels.")

    model = load_checkpoint(model_dir / MODEL_FILE, len(labels))
    if explain:
        from grad_cam import explain_photo
        from train_pytorch import phone_tensor

        transform = WEIGHTS.transforms()
        return explain_photo(model, labels, phone_tensor(transform, photo), transform)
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


NUTRIENTS = ("protein", "carbs", "fat", "fiber")


def read_references(nutrition_file):
    references = {}
    nutrient_file = nutrition_file.with_name("nutrients.json")
    nutrients = json.loads(nutrient_file.read_text(encoding="utf-8")) if nutrient_file.is_file() else {}
    with nutrition_file.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            if row["kcal_per_100g"] or row["kcal_per_serving"]:
                # Two recipes for the same dish can have very different ingredients.
                entry = nutrients.get(row["variant"])
                if entry and entry["source_url"] == row["source_url"] and entry["dish_id"] == row["dish_id"]:
                    row["per_100g"] = entry.get("per_100g", {})
                    row["per_serving"] = entry.get("per_serving", {})
                references.setdefault(row["dish_id"], []).append(row)
    return references


def nutrient_rates(reference):
    weighed = reference.get("kcal_per_100g") or reference.get("serving_g")
    values = reference.get("per_100g" if weighed else "per_serving", {})
    divisor = 100 if weighed else 1
    return {key: values[key] / divisor for key in NUTRIENTS if key in values}


def meal_nutrients(meal):
    # Older journal entries have no recorded nutrient rates.
    rates = json.loads(dict(meal).get("nutrient_rates") or "{}")
    return {key: rate * meal["portion"] for key, rate in rates.items()}


def nutrient_summary(meals):
    parts = []
    for key in NUTRIENTS:
        values = [meal[key] for meal in meals if key in meal]
        amount = f"{sum(values):.1f} g" if values else "unavailable"
        if values and len(values) < len(meals):
            amount += f" ({len(values)}/{len(meals)} meals)"
        parts.append(f"{key.title()} {amount}")
    return " | ".join(parts)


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


def estimate_calories(calories_per_unit, amount):
    calories = calories_per_unit * amount
    if not math.isfinite(calories) or calories < 0:
        raise ValueError("This reference and portion do not give a valid calorie estimate.")
    return round(calories, 0)


def add_rate_columns(database):
    columns = {row[1] for row in database.execute("PRAGMA table_info(meals)")}
    if "calories_per_unit" not in columns:
        database.execute("ALTER TABLE meals ADD COLUMN calories_per_unit REAL")
    if "nutrient_rates" not in columns:
        database.execute("ALTER TABLE meals ADD COLUMN nutrient_rates TEXT")


def save_meal(history_file, dish, reference, amount, unit, calories, calories_per_unit=None):
    history_file.parent.mkdir(parents=True, exist_ok=True)
    saved_at = datetime.now().astimezone().isoformat(timespec="seconds")

    with closing(sqlite3.connect(history_file)) as database, database:
        database.execute("BEGIN IMMEDIATE")
        database.execute("""
            CREATE TABLE IF NOT EXISTS meals (
                saved_at TEXT NOT NULL,
                dish TEXT NOT NULL,
                reference TEXT NOT NULL,
                portion REAL NOT NULL,
                unit TEXT NOT NULL,
                calories REAL NOT NULL,
                source_url TEXT NOT NULL,
                calories_per_unit REAL
            )
        """)
        add_rate_columns(database)
        database.execute(
            """
            INSERT INTO meals (
                saved_at, dish, reference, portion, unit, calories, source_url, calories_per_unit, nutrient_rates
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                saved_at, dish, reference["variant"], amount, unit, calories,
                reference["source_url"], calories_per_unit,
                json.dumps(nutrient_rates(reference)),
            ),
        )


def read_meals(history_file, day):
    if not history_file.is_file():
        return []
    with closing(sqlite3.connect(history_file)) as database:
        database.row_factory = sqlite3.Row
        return database.execute(
            """
            SELECT rowid AS meal_id, *
            FROM meals
            WHERE saved_at LIKE ?
            ORDER BY saved_at, meal_id
            """,
            (f"{day}T%",),
        ).fetchall()


def meal_label(meal):
    name = meal["dish"].replace("_", " ").title()
    saved_time = meal["saved_at"][11:16]
    return f"{saved_time}  {name} ({meal['portion']:g} {meal['unit']}) | {meal['calories']:.0f} kcal"


def show_meals(history_file, day):
    # Angelo, use this same list for today and for any day we look up.
    meals = read_meals(history_file, day)
    print(f"Meals for {day}")
    for meal in meals:
        print(f"  {meal_label(meal)}")
        print("   ", nutrient_summary([meal_nutrients(meal)]))
    if not meals:
        print(f"No meals saved for {day}.")
    total = sum(meal["calories"] for meal in meals)
    print(f"Estimated total: {total:.0f} kcal")
    if meals:
        print("Daily nutrients:", nutrient_summary([meal_nutrients(meal) for meal in meals]))


def saved_meal_rate(meal, nutrition_file):
    saved_rate = dict(meal).get("calories_per_unit")
    if saved_rate is not None:
        return saved_rate

    # Angelo, the first version only saved rounded totals. Find the original rate for those meals.
    references = read_references(nutrition_file).get(meal["dish"], [])
    rates = set()
    for reference in references:
        if reference["variant"] == meal["reference"] and reference["source_url"] == meal["source_url"]:
            rate, unit = portion_rate(reference)
            if unit == meal["unit"] and estimate_calories(rate, meal["portion"]) == meal["calories"]:
                rates.add(rate)
    if len(rates) != 1:
        raise ValueError("Couldn't match the original calorie reference for this saved meal.")
    return rates.pop()


def edit_portion(history_file, nutrition_file, day=None):
    day = day or date.today().isoformat()
    meals = read_meals(history_file, day)
    if not meals:
        print(f"No meals saved for {day}.")
        return

    print(f"Meals for {day}")
    choice = choose("Which meal should we fix? ", [meal_label(meal) for meal in meals])
    if choice is None:
        return
    meal = meals[choice]
    rate = saved_meal_rate(meal, nutrition_file)
    amount = ask_portion(meal["unit"])
    if amount is None:
        return
    calories = estimate_calories(rate, amount)
    print(f"Corrected estimate: {calories:.0f} kcal for {amount:g} {meal['unit']}.")
    if input("Save this correction? [y/N] ").strip().lower() not in {"y", "yes"}:
        return

    update_meal_portion(history_file, meal, amount, calories, rate)
    print("Portion updated.")
    show_meals(history_file, day)


def update_meal_portion(history_file, meal, amount, calories, rate):
    with closing(sqlite3.connect(history_file)) as database, database:
        database.execute("BEGIN IMMEDIATE")
        add_rate_columns(database)
        # Pierre, check the old amount so we don't overwrite a change from another window.
        updated = database.execute(
            """
            UPDATE meals
            SET portion = ?, calories = ?, calories_per_unit = ?
            WHERE rowid = ? AND saved_at = ? AND portion = ? AND calories = ?
            """,
            (amount, calories, rate, meal["meal_id"], meal["saved_at"], meal["portion"], meal["calories"]),
        )
        if updated.rowcount != 1:
            raise ValueError("This meal changed in another window. Open the meal list again.")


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

    calories = estimate_calories(calories_per_unit, amount)

    print(f"\nEstimated calories: {calories:.0f} kcal for {amount:g} {unit}.")
    print(nutrient_summary([{key: amount * rate for key, rate in nutrient_rates(reference).items()}]))
    print(f"Reference: {reference['variant']}")
    print(f"Source: {reference['source']} ({reference['source_record']})")
    print(reference["source_url"])
    if input("Save this meal for today? [y/N] ").strip().lower() in {"y", "yes"}:
        save_meal(history_file, dish, reference, amount, unit, calories, calories_per_unit)
        print("Meal saved.")


def parse_day(value):
    try:
        day = date.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError("Enter a date as YYYY-MM-DD.") from None
    if day.isoformat() != value:
        raise argparse.ArgumentTypeError("Enter a date as YYYY-MM-DD.")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("photo", nargs="?", type=Path, help="Path to a meal photo")
    mode.add_argument("--manual", action="store_true", help="Search for a dish without using a photo")
    mode.add_argument("--today", action="store_true", help="Show today's saved meals and calorie total")
    mode.add_argument("--day", type=parse_day, metavar="YYYY-MM-DD", help="Show meals from a selected day")
    mode.add_argument(
        "--edit-portion", nargs="?", type=parse_day, const=date.today().isoformat(),
        metavar="YYYY-MM-DD", help="Correct a portion from today or from a selected day",
    )
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--model-dir", type=Path, help="Use a different local checkpoint")
    model.add_argument(
        "--expanded", dest="model_dir", action="store_const",
        const=ROOT / "runs" / "expanded-local" / "pytorch",
        help="Use the local 108-dish checkpoint",
    )
    parser.set_defaults(model_dir=ROOT / "runs" / "regional-40" / "pytorch")
    parser.add_argument("--nutrition", type=Path, default=ROOT / "dataset" / "nutrition.tsv")
    parser.add_argument("--history", type=Path, default=ROOT / "runs" / "meal_history.sqlite3")
    args = parser.parse_args()

    try:
        if args.today:
            show_meals(args.history, date.today().isoformat())
        elif args.day:
            show_meals(args.history, args.day)
        elif args.edit_portion:
            edit_portion(args.history, args.nutrition, args.edit_portion)
        else:
            track_meal(args.photo, args.model_dir, args.nutrition, args.history)
    except (EOFError, KeyboardInterrupt):
        print("\nStopped.")
    except (OSError, ValueError, RuntimeError, KeyError, sqlite3.Error) as error:
        parser.exit(1, f"Could not track meal: {error}\n")


if __name__ == "__main__":
    main()
