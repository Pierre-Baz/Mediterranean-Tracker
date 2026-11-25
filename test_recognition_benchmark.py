"""Check that the expanded benchmark preserves the original split and local files."""

import csv
from contextlib import closing, redirect_stdout
from datetime import date, timedelta
import hashlib
from io import StringIO
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from compare_phone_photos import evaluate, find_photos
from recognition_data import ROOT, load_dataset, score
from track_meal import choose_dish, edit_portion, portion_rate, save_meal, show_meals


DATASET = Path(__file__).resolve().parent / "dataset"


def read_manifest(name):
    with (DATASET / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


class TestRecognitionBenchmark(unittest.TestCase):
    def test_manual_lookup_accepts_an_alternate_dish_name(self):
        with TemporaryDirectory(dir=ROOT) as temporary:
            catalog = Path(temporary) / "dishes.tsv"
            catalog.write_text(
                "dish_id\tname\tsearch_terms\ntabbouleh\tTabbouleh\ttabouleh|tabbouli\n",
                encoding="utf-8",
            )
            with patch("builtins.input", side_effect=["TABOULEH", "1"]), redirect_stdout(StringIO()):
                self.assertEqual(choose_dish(["tabbouleh", "falafel"], catalog), "tabbouleh")

    def test_meal_tracker_uses_the_portion_units_from_the_reference(self):
        per_100g = {"kcal_per_100g": "53", "kcal_per_serving": "", "serving_g": ""}
        weighed = {"kcal_per_100g": "", "kcal_per_serving": "240", "serving_g": "120"}
        menu_item = {"kcal_per_100g": "", "kcal_per_serving": "822", "serving_g": ""}

        self.assertEqual(portion_rate(per_100g), (0.53, "grams"))
        self.assertEqual(portion_rate(weighed), (2.0, "grams"))
        self.assertEqual(portion_rate(menu_item), (822.0, "servings"))

    def test_meal_total_only_includes_meals_from_today(self):
        with TemporaryDirectory(dir=ROOT) as temporary:
            history = Path(temporary) / "meals.sqlite3"
            reference = {"variant": "Parsley tabbouleh", "source_url": "https://example.com"}
            save_meal(history, "falafel", reference, 100, "grams", 300)
            with closing(sqlite3.connect(history)) as database, database:
                database.execute("UPDATE meals SET saved_at = '2000-01-01T12:00:00+00:00'")
            save_meal(history, "tabbouleh", reference, 150, "grams", 80)

            with redirect_stdout(StringIO()) as output:
                show_meals(history, date.today().isoformat())

            self.assertIn("Tabbouleh (150 grams) | 80 kcal", output.getvalue())
            self.assertNotIn("Falafel", output.getvalue())
            self.assertIn("Estimated total: 80 kcal", output.getvalue())

    def test_portion_edit_uses_the_saved_rate_without_the_nutrition_table(self):
        with TemporaryDirectory(dir=ROOT) as temporary:
            history = Path(temporary) / "meals.sqlite3"
            nutrition = Path(temporary) / "no-nutrition.tsv"
            reference = {"variant": "Cheese manousheh", "source_url": "https://example.com"}
            save_meal(history, "manakish", reference, 1, "servings", 822, 822)

            with patch("builtins.input", side_effect=["1", "0.5", "n"]), redirect_stdout(StringIO()):
                edit_portion(history, nutrition)
            with patch("builtins.input", side_effect=["1", "0.5", "y"]), redirect_stdout(StringIO()) as output:
                edit_portion(history, nutrition)

            self.assertIn("Manakish (1 servings) | 822 kcal", output.getvalue())
            self.assertIn("Manakish (0.5 servings) | 411 kcal", output.getvalue())
            self.assertIn("Estimated total: 411 kcal", output.getvalue())

    def test_portion_edit_recalculates_a_meal_saved_before_rates_were_stored(self):
        with TemporaryDirectory(dir=ROOT) as temporary:
            history = Path(temporary) / "meals.sqlite3"
            nutrition = Path(temporary) / "nutrition.tsv"
            nutrition.write_text(
                "dish_id\tvariant\tkcal_per_100g\tkcal_per_serving\tserving_g\tsource_url\n"
                "tabbouleh\tParsley tabbouleh\t53\t\t\thttps://example.com\n",
                encoding="utf-8",
            )
            with closing(sqlite3.connect(history)) as database, database:
                database.execute("""
                    CREATE TABLE meals (
                        saved_at TEXT, dish TEXT, reference TEXT, portion REAL,
                        unit TEXT, calories REAL, source_url TEXT
                    )
                """)
                database.execute(
                    "INSERT INTO meals VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (f"{date.today()}T12:00:00", "tabbouleh", "Parsley tabbouleh",
                     150, "grams", 80, "https://example.com"),
                )

            with patch("builtins.input", side_effect=["1", "200", "y"]), redirect_stdout(StringIO()):
                edit_portion(history, nutrition)

            with closing(sqlite3.connect(history)) as database:
                meal = database.execute("SELECT portion, calories, calories_per_unit FROM meals").fetchone()
            self.assertEqual(meal, (200, 106, 0.53))

    def test_portion_edit_updates_the_selected_day_only(self):
        with TemporaryDirectory(dir=ROOT) as temporary:
            history = Path(temporary) / "meals.sqlite3"
            nutrition = Path(temporary) / "no-nutrition.tsv"
            reference = {"variant": "Parsley tabbouleh", "source_url": "https://example.com"}
            yesterday = (date.today() - timedelta(days=1)).isoformat()
            save_meal(history, "tabbouleh", reference, 150, "grams", 80, 0.53)
            with closing(sqlite3.connect(history)) as database, database:
                database.execute("UPDATE meals SET saved_at = ?", (f"{yesterday}T12:00:00",))
            save_meal(history, "tabbouleh", reference, 100, "grams", 53, 0.53)

            # Pierre, both entries are tabbouleh. The selected date tells us which one to change.
            with patch("builtins.input", side_effect=["1", "200", "y"]), redirect_stdout(StringIO()) as output:
                edit_portion(history, nutrition, yesterday)

            self.assertIn(f"Meals for {yesterday}", output.getvalue())
            self.assertIn("Estimated total: 106 kcal", output.getvalue())
            with redirect_stdout(StringIO()) as output:
                show_meals(history, date.today().isoformat())
            self.assertIn("Estimated total: 53 kcal", output.getvalue())

    def test_mean_per_dish_accuracy_weights_dishes_equally(self):
        report = score(["a", "b", "unused"], [0, 1, 1, 1], [0, 0, 0, 1])
        self.assertEqual(report["accuracy"], 0.5)
        self.assertAlmostEqual(report["macro_accuracy"], 2 / 3)

    def test_phone_evaluation_counts_top_three_and_excludes_other(self):
        choices = [{"dish": "a", "score": 0.7}, {"dish": "b", "score": 0.3}]
        photos = [
            {"dish": dish, "tensorflow": choices, "pytorch": choices}
            for dish in ("a", "b", "other")
        ]
        results = evaluate(["a", "b"], "a", photos)
        self.assertEqual(results["tensorflow"]["accuracy"], 0.5)
        self.assertEqual(results["pytorch"]["top3_hits"], 2)
        self.assertEqual(results["baseline"]["accuracy"], 0.5)
        self.assertEqual(evaluate(["a", "b"], "a", [photos[-1]]), {})

    def test_phone_photos_reject_benchmark_copies_and_reused_sessions(self):
        with TemporaryDirectory(dir=ROOT) as temporary:
            folder = Path(temporary)
            path = folder / "a" / "session_01" / "plate.jpg"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"image bytes")
            for algorithm in (hashlib.sha1, hashlib.sha256):
                digest = algorithm(path.read_bytes()).hexdigest()
                with self.assertRaisesRegex(ValueError, "exact copy"):
                    find_photos(folder, ["a"], {digest})
            (path.parent / "overhead.jpg").write_bytes(b"second angle")
            with self.assertRaisesRegex(ValueError, "one photo per dish and session"):
                find_photos(folder, ["a"], set())

    @unittest.skipUnless(
        (DATASET / "photos_initial.tsv").is_file() and (DATASET / "photos_expanded.tsv").is_file(),
        "Requires the local benchmark manifests",
    )
    def test_expansion_keeps_original_rows_and_checks_new_files(self):
        original = read_manifest("photos_initial.tsv")
        expanded = read_manifest("photos_expanded.tsv")
        self.assertEqual(expanded[:len(original)], original)
        additions = expanded[len(original):]
        self.assertTrue(additions)
        self.assertEqual(len({row["path"] for row in expanded}), len(expanded))

        group_splits = {}
        for row in expanded:
            if row["status"] == "candidate":
                self.assertEqual(group_splits.setdefault(row["source_group"], row["split"]), row["split"])

        for row in additions:
            self.assertEqual(row["review_note"], "Visually reviewed addition")
            self.assertEqual(row["collection"], "wikimedia_commons")
            self.assertTrue(row["creator"] and row["source_url"] and row["license_url"])
            checksum = hashlib.sha256((DATASET / row["path"]).read_bytes()).hexdigest()
            self.assertEqual(checksum, row["sha256"], row["path"])

        initial_labels, _ = load_dataset(DATASET / "photos_initial.tsv")
        expanded_labels, _ = load_dataset(DATASET / "photos_expanded.tsv")
        self.assertLess(set(initial_labels), set(expanded_labels))


if __name__ == "__main__":
    unittest.main()
