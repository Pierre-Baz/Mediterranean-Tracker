"""Build an image manifest, remove duplicate rows and report class coverage."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json

from PIL import Image

from dataset_files import CACHE, ROOT, read_table, release_label, write_json, write_table


MANIFEST_FIELDS = [
    "image_id", "dish_id", "variant", "path", "split", "status", "duplicate_of",
    "width", "height", "sha256", "dhash", "collection", "source_group",
    "label_evidence", "upstream_split", "source_title", "source_url", "image_url",
    "creator", "license", "license_url", "license_scope", "original_hash", "review_note",
]
SPLITS = ("train", "validation", "test")
PRIORITY = {
    "mena150_publisher_reviewed": 0,
    "commons_file_title": 1,
    "ffocat_publisher_label": 2,
    "mena150_publisher_label": 3,
}


def choose_split(photo):
    if photo["upstream_split"]:
        return photo["upstream_split"]
    digest = hashlib.sha256(photo["source_group"].encode()).digest()
    bucket = int.from_bytes(digest[:2], "big") % 100
    if bucket < 15:
        return "test"
    if bucket < 30:
        return "validation"
    return "train"


def load_photos(dish_ids, verify_pixels):
    photos = []
    for path in sorted((CACHE / "records").glob("*/*/*.json")):
        photo = json.loads(path.read_text(encoding="utf-8"))
        image_path = ROOT / photo["path"]
        if photo["dish_id"] not in dish_ids or not image_path.is_file():
            raise ValueError(f"Invalid record: {path}")
        if not all(photo[field] for field in ("source_url", "creator", "license", "license_url")):
            raise ValueError(f"Missing attribution: {path}")
        if verify_pixels:
            if hashlib.sha256(image_path.read_bytes()).hexdigest() != photo["sha256"]:
                raise ValueError(f"Image hash mismatch: {image_path}")
            with Image.open(image_path) as image:
                image.load()
                if image.size != (photo["width"], photo["height"]):
                    raise ValueError(f"Image dimensions mismatch: {image_path}")
        photo["split"] = choose_split(photo)
        photos.append(photo)
    if not photos:
        raise ValueError("No collected image records found")
    return photos


def exclude_reviewed_and_mismatched_photos(photos):
    reviews = read_table(ROOT / "photo_exclusions.tsv")
    exclusions = {row["path"]: row["reason"] for row in reviews}
    release_labels = {
        (row["collection"], row["upstream_label"]): row["dish_id"]
        for row in read_table(ROOT / "release_labels.tsv")
    }
    remaining = []
    for photo in photos:
        collection = photo["collection"]
        reason = exclusions.get(photo["path"], "")
        status = "review_excluded"
        if photo["upstream_split"]:
            original_folder = photo["source_title"].split("/")[-2]
            label = release_label(collection, original_folder)
            if release_labels.get((collection, label)) != photo["dish_id"]:
                reason = "Source folder name differs from the selected dish"
                status = "source_label_mismatch"
        if reason:
            photo["status"] = status
            photo["review_note"] = reason
            photo["duplicate_of"] = ""
            photo["split"] = "excluded"
        else:
            photo["review_note"] = ""
            remaining.append(photo)
    return remaining


def cluster_duplicates(photos):
    parents = list(range(len(photos)))
    exact = {}
    perceptual = defaultdict(list)
    hashes = [int(photo["dhash"], 16) for photo in photos]

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, photo in enumerate(photos):
        for field in ("image_id", "sha256", "original_hash"):
            if photo[field]:
                key = (field, photo[field])
                previous = exact.setdefault(key, index)
                parents[root(index)] = root(previous)

        # Four 16-bit bands guarantee a match in at least one band for
        # 64-bit hashes that differ in at most three positions.
        value = hashes[index]
        bands = [(band, (value >> (16 * band)) & 0xFFFF) for band in range(4)]
        candidates = {candidate for band in bands for candidate in perceptual[band]}
        for candidate in candidates:
            if (value ^ hashes[candidate]).bit_count() <= 3:
                parents[root(index)] = root(candidate)
        for band in bands:
            perceptual[band].append(index)

    groups = defaultdict(list)
    for index, photo in enumerate(photos):
        groups[root(index)].append(photo)
    return groups.values()


def select_unique_photos(photos):
    for group in cluster_duplicates(photos):
        winner = min(
            group,
            key=lambda row: (
                PRIORITY[row["label_evidence"]],
                -SPLITS.index(row["split"]),
                row["image_id"],
            ),
        )
        conflicting_labels = len({photo["dish_id"] for photo in group}) > 1
        for photo in group:
            if conflicting_labels:
                photo["status"] = "label_conflict"
            elif photo is winner:
                photo["status"] = "candidate"
            else:
                photo["status"] = "duplicate"
            photo["duplicate_of"] = "" if photo is winner else winner["image_id"]
            if photo["status"] != "candidate":
                photo["split"] = "excluded"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-pixels", action="store_true", help="Verify every image file and SHA-256")
    args = parser.parse_args()

    dishes = read_table(ROOT / "dishes.tsv")
    dish_ids = {row["dish_id"] for row in dishes}
    if len(dish_ids) != len(dishes):
        raise ValueError("Duplicate dish IDs")
    photos = load_photos(dish_ids, args.verify_pixels)
    select_unique_photos(exclude_reviewed_and_mismatched_photos(photos))
    photos.sort(key=lambda row: (row["dish_id"], row["split"], row["image_id"]))
    usable = [row for row in photos if row["status"] == "candidate"]
    if len({row["image_id"] for row in usable}) != len(usable):
        raise ValueError("Duplicate candidate image IDs")
    group_splits = defaultdict(set)
    for row in usable:
        group_splits[row["source_group"]].add(row["split"])
    if any(len(splits) > 1 for splits in group_splits.values()):
        raise ValueError("A source group spans multiple splits")

    nutrition = read_table(ROOT / "nutrition.tsv")
    if any(row["dish_id"] not in dish_ids or not row["source_url"] for row in nutrition):
        raise ValueError("Nutrition contains an invalid dish ID or an unsourced value")
    for row in nutrition:
        for field in ("kcal_per_100g", "serving_g", "kcal_per_serving"):
            if row[field]:
                value = Decimal(row[field])
                if not value.is_finite() or value <= 0:
                    raise ValueError(f"Invalid {field} for {row['dish_id']}")
        if not row["kcal_per_100g"] and not row["kcal_per_serving"]:
            raise ValueError(f"Missing energy value for {row['dish_id']}")
        if all(row[field] for field in ("kcal_per_100g", "serving_g", "kcal_per_serving")):
            expected = Decimal(row["kcal_per_100g"]) * Decimal(row["serving_g"]) / 100
            if abs(expected - Decimal(row["kcal_per_serving"])) > 2:
                raise ValueError(f"Inconsistent serving energy for {row['dish_id']}")
    nutrition_counts = Counter(row["dish_id"] for row in nutrition)
    counts = Counter((row["dish_id"], row["split"]) for row in usable)
    by_dish = []
    for dish in dishes:
        dish_id = dish["dish_id"]
        split_counts = {split: counts[dish_id, split] for split in SPLITS}
        by_dish.append({
            "dish_id": dish_id,
            "name": dish["name"],
            "region": dish["region"],
            "candidate_photos": sum(split_counts.values()),
            **split_counts,
            "nutrition_references": nutrition_counts[dish_id],
        })

    write_table(ROOT / "photos.tsv", MANIFEST_FIELDS, photos)
    coverage_fields = ["dish_id", "name", "region", "candidate_photos", *SPLITS, "nutrition_references"]
    write_table(ROOT / "coverage.tsv", coverage_fields, by_dish)
    summary = {
        "catalog_dishes": len(dishes),
        "dishes_with_candidate_photos": sum(row["candidate_photos"] > 0 for row in by_dish),
        "dishes_with_30_or_more_training_photos": sum(row["train"] >= 30 for row in by_dish),
        "dishes_with_all_three_splits": sum(all(row[split] > 0 for split in SPLITS) for row in by_dish),
        "downloaded_photos": len(photos),
        "candidate_photos": len(usable),
        "excluded_photos": dict(Counter(row["status"] for row in photos if row["status"] != "candidate")),
        "candidate_photos_by_split": dict(Counter(row["split"] for row in usable)),
        "candidate_photos_by_collection": dict(Counter(row["collection"] for row in usable)),
        "candidate_photos_by_license_scope": dict(Counter(row["license_scope"] for row in usable)),
        "nutrition_reference_rows": len(nutrition),
        "dishes_with_nutrition_reference": len(nutrition_counts),
        "photo_dishes_with_nutrition_reference": sum(
            row["candidate_photos"] > 0 and row["nutrition_references"] > 0 for row in by_dish
        ),
        "all_image_files_verified": args.verify_pixels,
    }
    write_json(ROOT / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
