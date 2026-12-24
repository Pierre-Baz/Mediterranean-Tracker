"""Run the local Mediterranean Tracker website."""

from argparse import ArgumentTypeError
import csv
from datetime import date
import math
import sqlite3
from urllib.parse import urlsplit

from flask import Flask, jsonify, request, send_file
from PIL import Image

from track_meal import (
    ROOT, estimate_calories, meal_nutrients, nutrient_rates, parse_day, portion_rate, read_meals, read_references,
    save_meal, saved_meal_rate, suggest_dishes, update_meal_portion,
)


app = Flask(__name__, static_folder="web", static_url_path="/web")
app.config.update(
    MAX_CONTENT_LENGTH=12 * 1024 * 1024,
    TRUSTED_HOSTS=["127.0.0.1", "localhost"],
    NUTRITION=ROOT / "dataset" / "nutrition.tsv",
    HISTORY=ROOT / "runs" / "meal_history.sqlite3",
)
MODELS = {
    "regional": ROOT / "runs" / "regional-40" / "pytorch",
    "expanded": ROOT / "runs" / "expanded-local" / "pytorch",
}
SAMPLE = ROOT / "dataset/images/mena150/wara_enab/mena150_03888e5d89e125f3df83.jpg"
QUICK_PICKS = {
    "hummus": "mena150/hummus/mena150_0925727e8e640a275a87.jpg",
    "falafel": "commons/falafel/commons_126093835.jpg",
    "baklava": "commons/baklava/commons_161205347.jpg",
}


@app.before_request
def check_origin():
    origin = request.headers.get("Origin")
    if request.method in {"POST", "PATCH"} and origin and origin != request.host_url.rstrip("/"):
        return jsonify(error="Open the tracker from its local address."), 403


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify(error="Choose a photo smaller than 12 MB."), 413


@app.errorhandler(ValueError)
def invalid_request(error):
    return jsonify(error=str(error)), 400


@app.errorhandler(OSError)
@app.errorhandler(RuntimeError)
@app.errorhandler(sqlite3.Error)
def local_error(error):
    app.logger.warning("Local tracker error: %s", error)
    return jsonify(error="The tracker couldn't read a local file. Check the model, nutrition table, and history."), 503


def amount_from(data):
    value = data.get("amount")
    if isinstance(value, bool):
        raise ValueError("Enter a positive portion.")
    try:
        amount = float(value)
    except (TypeError, ValueError, OverflowError):
        amount = 0
    if not math.isfinite(amount) or amount <= 0:
        raise ValueError("Enter a positive portion.")
    return amount


def request_data():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError("Send the meal details as JSON.")
    return data


def catalog():
    path = app.config["NUTRITION"].with_name("dishes.tsv")
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as file:
        return {row["dish_id"]: row for row in csv.DictReader(file, delimiter="\t")}


def dish_name(dish, names):
    return names.get(dish, {}).get("name") or dish.replace("_", " ").title()


def references_for(dish):
    return read_references(app.config["NUTRITION"]).get(dish, [])


@app.get("/")
def home():
    return app.send_static_file("index.html")


@app.get("/sample")
def sample():
    if SAMPLE.is_file():
        return send_file(SAMPLE)
    return "", 404


@app.get("/menu/<dish>")
def menu_photo(dish):
    # Only the three menu photos are available through this route.
    if dish in QUICK_PICKS:
        path = ROOT / "dataset/images" / QUICK_PICKS[dish]
        if path.is_file():
            return send_file(path)
    return "", 404


@app.post("/api/scan")
def scan():
    model = MODELS.get(request.form.get("model"))
    if model is None:
        raise ValueError("Choose a model first.")
    if request.form.get("sample") == "true":
        photo = SAMPLE
    else:
        upload = request.files.get("photo")
        if not upload:
            raise ValueError("Choose a photo first.")
        photo = upload.stream
        try:
            with Image.open(photo) as image:
                if image.format not in {"JPEG", "PNG", "WEBP"}:
                    raise ValueError("Choose a JPG, PNG, or WebP photo.")
                image.verify()
        except (OSError, SyntaxError, Image.DecompressionBombError):
            raise ValueError("That photo couldn't be opened. Try a JPG, PNG, or WebP file.") from None
        photo.seek(0)
    explain = request.form.get("explain") == "true"
    result = suggest_dishes(photo, model, explain=explain)
    names = catalog()
    guesses = result["guesses"] if explain else result
    for guess in guesses:
        guess["name"] = dish_name(guess["dish"], names)
    return jsonify(result)


@app.get("/api/dishes")
def dishes():
    names = catalog()
    return jsonify([
        {"id": dish, "name": dish_name(dish, names), "aliases": names.get(dish, {}).get("search_terms", "")}
        for dish in sorted(read_references(app.config["NUTRITION"]))
    ])


@app.get("/api/references/<dish>")
def references(dish):
    options = []
    for index, reference in enumerate(references_for(dish)):
        rate, unit = portion_rate(reference)
        url = reference["source_url"]
        options.append(dict(
            id=index, name=reference["variant"], rate=rate, unit=unit,
            nutrients=nutrient_rates(reference),
            serving=reference["serving_description"], source=reference["source"],
            url=url if urlsplit(url).scheme in {"https", "http"} else "",
        ))
    return jsonify(options)


@app.post("/api/meals")
def log_meal():
    data = request_data()
    if not isinstance(data.get("dish"), str):
        raise ValueError("Select a dish.")
    options = references_for(data.get("dish"))
    reference_id = data.get("reference")
    # A JSON checkbox value would otherwise count as reference number 0 or 1.
    if type(reference_id) is not int or not 0 <= reference_id < len(options):
        raise ValueError("Select a nutrition reference.")
    reference = options[reference_id]
    amount = amount_from(data)
    rate, unit = portion_rate(reference)
    calories = estimate_calories(rate, amount)
    save_meal(app.config["HISTORY"], data["dish"], reference, amount, unit, calories, rate)
    return jsonify(calories=calories), 201


def history_day():
    try:
        return parse_day(request.args.get("day", date.today().isoformat()))
    except ArgumentTypeError:
        raise ValueError("Choose a valid date.") from None


@app.get("/api/meals")
def history():
    names = catalog()
    meals = read_meals(app.config["HISTORY"], history_day())
    entries = []
    for meal in meals:
        entry = dict(meal)
        entry.pop("nutrient_rates", None)
        entry["name"] = dish_name(meal["dish"], names)
        entry["nutrients"] = meal_nutrients(meal)
        entries.append(entry)
    return jsonify(entries)


@app.patch("/api/meals/<int:meal_id>")
def correct(meal_id):
    meals = read_meals(app.config["HISTORY"], history_day())
    meal = next((row for row in meals if row["meal_id"] == meal_id), None)
    if meal is None:
        return jsonify(error="This meal is no longer in the selected day."), 404
    data = request_data()
    previous_amount = data.get("previous_amount")
    if isinstance(previous_amount, bool) or previous_amount != meal["portion"]:
        raise ValueError("This portion changed. Refresh the journal and try again.")
    amount = amount_from(data)
    rate = saved_meal_rate(meal, app.config["NUTRITION"])
    calories = estimate_calories(rate, amount)
    update_meal_portion(app.config["HISTORY"], meal, amount, calories, rate)
    return jsonify(calories=calories)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050)
