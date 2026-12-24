"""Check the local web routes without loading a checkpoint or personal meals."""

from datetime import date
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from tracker_web import MODELS, app


class TrackerWebTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        nutrition = root / "nutrition.tsv"
        nutrition.write_text(
            "dish_id\tvariant\tkcal_per_100g\tserving_g\tkcal_per_serving\t"
            "serving_description\tsource\tsource_record\tsource_url\n"
            "tabbouleh\tParsley tabbouleh\t50\t\t\t\tTable\t1\thttps://example.org/1\n"
            "tabbouleh\tRecipe serving\t\t\t75\tone bowl\tBook\t2\tbad-link\n",
            encoding="utf-8",
        )
        nutrition.with_name("dishes.tsv").write_text(
            "dish_id\tname\tsearch_terms\ntabbouleh\tTabbouleh\ttabouleh\n",
            encoding="utf-8",
        )
        self.enterContext(patch.dict(app.config, {
            "NUTRITION": nutrition, "HISTORY": root / "meals.sqlite3", "TESTING": True,
        }))
        self.client = app.test_client()

    def test_nutrients_follow_the_saved_recipe_after_an_edit(self):
        path = app.config["NUTRITION"].with_name("nutrients.json")
        path.write_text(json.dumps({
            "Parsley tabbouleh": {
                "dish_id": "tabbouleh", "source_url": "https://example.org/1",
                "per_100g": {"protein": 1.9, "fat": 0},
            },
            "Recipe serving": {
                "dish_id": "tabbouleh", "source_url": "bad-link",
                "per_serving": {"protein": 6},
            },
        }), encoding="utf-8")
        refs = self.client.get("/api/references/tabbouleh").json
        self.assertEqual(refs[1]["nutrients"], {"protein": 6})
        self.client.post("/api/meals", json={"dish": "tabbouleh", "reference": 0, "amount": 200})
        meal = self.client.get("/api/meals").json[0]
        self.assertEqual(meal["nutrients"], {"protein": 3.8, "fat": 0})
        path.unlink()
        self.client.patch(f"/api/meals/{meal['meal_id']}", json={"previous_amount": 200, "amount": 100})
        self.assertEqual(self.client.get("/api/meals").json[0]["nutrients"], {"protein": 1.9, "fat": 0})
        self.assertEqual(self.client.get("/api/references/tabbouleh").json[0]["nutrients"], {})

    def test_home_and_dish_references(self):
        with self.client.get("/") as response:
            self.assertEqual(response.status_code, 200)
        self.assertEqual(self.client.get("/api/dishes").json, [
            {"id": "tabbouleh", "name": "Tabbouleh", "aliases": "tabouleh"},
        ])
        grams, serving = self.client.get("/api/references/tabbouleh").json
        self.assertEqual((grams["rate"], grams["unit"], grams["url"]), (0.5, "grams", "https://example.org/1"))
        self.assertEqual((serving["rate"], serving["unit"], serving["url"]), (75, "servings", ""))
        self.assertEqual(self.client.get("/api/references/missing").json, [])

    def test_menu_only_serves_the_listed_photos(self):
        root = app.config["NUTRITION"].parent
        images = root / "dataset" / "images"
        images.mkdir(parents=True)
        Image.new("RGB", (10, 10)).save(images / "meal.jpg")
        with patch("tracker_web.ROOT", root), patch("tracker_web.QUICK_PICKS", {"hummus": "meal.jpg"}):
            with self.client.get("/menu/hummus") as response:
                self.assertEqual(response.mimetype, "image/jpeg")
            self.assertEqual(self.client.get("/menu/meal.jpg").status_code, 404)
            (images / "meal.jpg").unlink()
            self.assertEqual(self.client.get("/menu/hummus").status_code, 404)

    def test_jpeg_upload_uses_selected_model(self):
        photo = BytesIO()
        Image.new("RGB", (10, 10)).save(photo, format="JPEG")
        photo.seek(0)
        with patch("tracker_web.suggest_dishes", return_value=[{"dish": "tabbouleh", "score": 0.8}]) as predict:
            response = self.client.post("/api/scan", data={"model": "expanded", "photo": (photo, "meal.jpg")})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json[0]["name"], "Tabbouleh")
        self.assertEqual(predict.call_args.args[1], MODELS["expanded"])

    def test_bad_uploads(self):
        self.assertEqual(self.client.post("/api/scan", data={"model": "missing"}).status_code, 400)
        self.assertEqual(self.client.post("/api/scan", data={"model": "regional"}).status_code, 400)
        gif = BytesIO()
        Image.new("RGB", (10, 10)).save(gif, format="GIF")
        gif.seek(0)
        for content in (BytesIO(b"not a photo"), gif):
            response = self.client.post("/api/scan", data={"model": "regional", "photo": (content, "meal.jpg")})
            self.assertEqual(response.status_code, 400)
        with patch.dict(app.config, {"MAX_CONTENT_LENGTH": 512}):
            response = self.client.post("/api/scan", data={
                "model": "regional", "photo": (BytesIO(b"x" * 600), "meal.jpg"),
            })
        self.assertEqual(response.status_code, 413)

    def test_save_and_correct_portion_on_selected_day(self):
        response = self.client.post("/api/meals", json={"dish": "tabbouleh", "reference": 0, "amount": 5})
        self.assertEqual((response.status_code, response.json), (201, {"calories": 2}))
        meals = self.client.get(f"/api/meals?day={date.today()}").json
        self.assertEqual(len(meals), 1)
        self.assertEqual((meals[0]["portion"], meals[0]["name"]), (5, "Tabbouleh"))
        path = f"/api/meals/{meals[0]['meal_id']}"
        change = {"amount": 7, "previous_amount": 5}
        self.assertEqual(self.client.patch(path + "?day=2000-01-01", json=change).status_code, 404)
        self.assertEqual(self.client.patch(path, json=change).json, {"calories": 4})
        self.assertEqual(self.client.patch(path, json=change).status_code, 400)
        self.assertEqual(self.client.get("/api/meals").json[0]["portion"], 7)

    def test_bad_meal_inputs_leave_journal_empty(self):
        valid = {"dish": "tabbouleh", "reference": 0, "amount": 100}
        for change in (
            {"reference": True}, {"reference": -1}, {"dish": []},
            {"amount": True}, {"amount": 0}, {"amount": -1},
            {"amount": "nan"}, {"amount": "inf"}, {"amount": 10**400},
        ):
            with self.subTest(change=change):
                self.assertEqual(self.client.post("/api/meals", json=valid | change).status_code, 400)
        self.assertEqual(self.client.post("/api/meals", json=[]).status_code, 400)
        self.assertEqual(self.client.post("/api/meals", json=valid, headers={"Origin": "https://example.org"}).status_code, 403)
        self.assertEqual(self.client.get("/api/meals?day=2026-02-31").status_code, 400)
        self.assertEqual(self.client.get("/api/meals").json, [])

    def test_checkbox_cannot_match_a_saved_portion_of_one(self):
        self.client.post("/api/meals", json={"dish": "tabbouleh", "reference": 1, "amount": 1})
        meal = self.client.get("/api/meals").json[0]
        response = self.client.patch(f"/api/meals/{meal['meal_id']}", json={"amount": 2, "previous_amount": True})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.client.get("/api/meals").json[0]["calories"], 75)


if __name__ == "__main__":
    unittest.main()
