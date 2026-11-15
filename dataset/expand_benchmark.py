"""Build a second benchmark from the initial manifest and reviewed Commons photos."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from build_manifest import MANIFEST_FIELDS, cluster_duplicates
from dataset_files import CACHE, ROOT, read_table, write_table

sys.path.insert(0, str(ROOT.parent))
from recognition_data import MINIMUMS


def reviewed_records(path, original):
    existing_paths = {photo["path"] for photo in original}
    records = []
    for item in read_table(path):
        relative = Path(item["path"])
        if tuple(relative.parts[:2]) != ("images", "commons") or len(relative.parts) != 4:
            raise ValueError(f"Expected a Commons photo path: {relative}")
        if item["path"] in existing_paths:
            raise ValueError(f"Repeated or previously collected photo: {relative}")
        record = CACHE / "records" / "commons" / relative.parent.name / f"{relative.stem}.json"
        photo = json.loads(record.read_text(encoding="utf-8"))
        if photo["path"] != item["path"] or not (ROOT / relative).is_file():
            raise ValueError(f"Missing photo or inconsistent record: {relative}")
        if not all(photo[field] for field in ("creator", "source_url", "license_url", "source_group")):
            raise ValueError(f"Missing photo attribution: {relative}")
        existing_paths.add(item["path"])
        photo.update(split="", status="candidate", duplicate_of="", review_note="Visually reviewed addition")
        records.append(photo)
    return records


def remove_duplicates(original, new):
    original_paths = {photo["path"] for photo in original}
    unique = []
    for group in cluster_duplicates(original + new):
        if any(photo["path"] in original_paths for photo in group):
            continue
        if len({photo["dish_id"] for photo in group}) == 1:
            unique.append(min(group, key=lambda photo: photo["image_id"]))
    return unique


def assign_splits(original, new):
    counts = Counter((photo["dish_id"], photo["split"]) for photo in original)
    existing_groups = {photo["source_group"]: photo["split"] for photo in original}
    new_groups = defaultdict(list)
    for photo in new:
        new_groups[photo["source_group"]].append(photo)

    # Keep previously assigned photographers in the same split across every dish.
    # Place new photographers together, starting with ones who cover more dishes.
    groups = sorted(new_groups, key=lambda group: (group not in existing_groups, -len(new_groups[group]), group))
    for group in groups:
        photos = new_groups[group]
        dishes = Counter(photo["dish_id"] for photo in photos)
        if group in existing_groups:
            split = existing_groups[group]
        else:
            def fills_gap(split):
                return sum(
                    min(amount, max(0, MINIMUMS[split] - counts[dish, split]))
                    / MINIMUMS[split]
                    for dish, amount in dishes.items()
                )
            split = max(MINIMUMS, key=fills_gap)
        for photo in photos:
            photo["split"] = split
            counts[photo["dish_id"], split] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=ROOT / "photos_initial.tsv")
    parser.add_argument("--reviewed", type=Path, default=ROOT / "review" / "expanded" / "approved.tsv")
    parser.add_argument("--output", type=Path, default=ROOT / "photos_expanded.tsv")
    args = parser.parse_args()
    if args.output.resolve().parent != ROOT or args.output.resolve() in {
        args.original.resolve(), ROOT / "photos.tsv",
    }:
        parser.error("Write a separate manifest inside the dataset folder so image paths stay relative.")

    original = read_table(args.original)
    original_candidates = [photo for photo in original if photo["status"] == "candidate"]
    reviewed = reviewed_records(args.reviewed, original)
    additions = remove_duplicates(original, reviewed)
    counts = assign_splits(original_candidates, additions)

    manifest = original + sorted(additions, key=lambda photo: (photo["dish_id"], photo["split"], photo["image_id"]))
    write_table(args.output, MANIFEST_FIELDS, manifest)
    dishes = sorted({dish for dish, _ in counts})
    qualified = [dish for dish in dishes if all(counts[dish, split] >= minimum for split, minimum in MINIMUMS.items())]
    print(f"{len(reviewed)} reviewed additions, {len(additions)} kept after duplicate checks")
    for dish in qualified:
        print(dish, *(counts[dish, split] for split in MINIMUMS), sep="\t")
    print(f"{len(qualified)} qualifying dishes in {args.output.name}")


if __name__ == "__main__":
    main()
