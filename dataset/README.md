# Mediterranean Tracker dataset

This local collection contains photos for dish recognition and a separate table of sourced calorie references. The photo labels are for adapting a pretrained image classifier. Calorie estimates use a confirmed dish, the matching recipe or product reference, and the portion entered by the user.

## Files

| File | Use |
|---|---|
| [coverage.tsv](coverage.tsv) | Count candidate photos and nutrition references for each dish. Rows with zero photos are catalog entries awaiting collection. |
| [photos.tsv](photos.tsv) | Join photo paths to dish IDs, split, attribution, license scope, original label evidence, and duplicate or review status. Paths are relative to this directory. |
| [dishes.tsv](dishes.tsv) | Look up dish names, regions and alternate spellings. Regions indicate where a dish is associated or eaten. Several cuisines share dishes. |
| [nutrition.tsv](nutrition.tsv) | Look up calories for a particular recipe, product or menu item. Blank cells indicate an unavailable measurement. |
| [nutrients.json](nutrients.json) | Optional local nutrient amounts in grams. Each variant must match the dish ID and source URL in the calorie table. Copy this file alongside the TSV when moving the app. |
| [summary.json](summary.json) | Check the totals, split coverage and verification status for the local snapshot. |
| [release_labels.tsv](release_labels.tsv) | See how upstream class names map to the local dish IDs. |
| [photo_exclusions.tsv](photo_exclusions.tsv) | See the images rejected during spot checks. |

The nutrient file uses the recipe name as its key and stores `dish_id`, `source_url` and a `per_100g` object with available values for `protein`, `carbs`, `fat` and `fiber`. Serving-only entries can use `per_serving`. Omit missing and trace amounts. Sources include Lebanese University tables 13–14 and 20–21, USDA FNDDS records and Me Nutrition recipe estimates. A missing file leaves calorie tracking available.

### Excel and CSV exports

- [Excel workbook](mediterranean_tracker.xlsx) contains the dish coverage and nutrition tables.
- CSV snapshots for [coverage](coverage.csv), [nutrition](nutrition.csv), [dishes](dishes.csv) and [photo metadata](photos.csv) mirror the TSV tables. The collectors and manifest builder read and write TSV.
- Photo paths in the manifests are relative to this folder. Git excludes the photos, manifests, nutrition tables, spreadsheets, and caches. To run the collectors in a fresh clone, first copy the local `dishes.tsv` and `release_labels.tsv` into `dataset/`. The manifest builder also uses `nutrition.tsv` and `photo_exclusions.tsv`.

## Images and labels

- MENA-150 contributes published dish labels for the Levant, Egypt and the Maghreb. The authors reviewed its test split. The release declares CC BY 4.0. The original photographers, photo sessions and individual image rights were unavailable in the imported metadata. [MENA-150](https://zenodo.org/records/10787088) · [Dataset paper](https://link.springer.com/article/10.1007/s00371-024-03560-7)
- FFoCat contributes selected food classes from its Mediterranean diet collection. The original class paths and published training and validation assignments appear in the manifest. The release declares CC BY 4.0. [FFoCat](https://zenodo.org/records/5840047)
- Wikimedia Commons supplies supplementary photos, including dishes from Greece, Anatolia, Spain, Southern France and Malta. The collector uses titles as label evidence and records each file's creator, source page and individual license. Commons split assignments use creator as a grouping proxy. [Wikimedia Commons reuse guide](https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia)

Images are local JPEG copies with a maximum long side of 512 pixels. The manifest excludes detected exact duplicates, perceptual hashes within three bits and duplicate clusters with conflicting labels. The image files are kept on disk for review. Near-duplicate detection can miss crops and alternate photos from the same meal.

Manousheh is one visual class. Some Commons titles provide a topping variant, and the nutrition table records za'atar, cheese and mixed references separately. The MENA-150 release provides a general manakish label.

## Using the files for transfer learning

Filter `photos.tsv` to rows with `status = candidate` and load each local `path` with its `dish_id` and `split`. Use `coverage.tsv` to choose classes with enough examples in the partitions required for your experiment. The source splits give some classes training and test images and others training and validation images. Each class needs enough verified photos and an independent test set before its accuracy can be reported.

The labels are inherited from releases or inferred from titles. Spot checks found some menus, preparation frames and other off-topic photos. The reviewed examples appear in `photo_exclusions.tsv`. A full image-by-image label review is pending. If you take additional test photos, keep all angles of a plate in the same session and reserve that session before training.

For a reference with `kcal_per_100g`, estimate serving energy as `kcal_per_100g * portion_g / 100`. Some references report `kcal_per_serving` for a menu item or research recipe. Scaling those rows by grams requires a published serving weight. Recipe estimates, menu items and packaged-food values apply to the variants named in the table. The source and record columns identify the publication, food record or product used. [Me Nutrition recipe estimation method](https://menutrition.app/dishes/how-we-count/)

## Rebuilding and extending the collection

Run from the project folder with Python 3.12 or later. The collectors use Pillow to decode and resize images. The archive importer fetches the required byte ranges from the published ZIP files and checks each extracted member against the archive checksum. Successful downloads are checkpointed in `dataset/.cache/records/`.

    py -3.12 -m pip install Pillow
    py -3.12 dataset/collect_releases.py mena150 --train 130 --holdout 50
    py -3.12 dataset/collect_releases.py mena150 --train 0 --offset 130 --dish manakish --dish kousa_mahshi --dish wara_enab
    py -3.12 dataset/collect_releases.py ffocat --train 100 --holdout 30
    py -3.12 dataset/collect_commons.py --unmapped --limit 22 --dish manakish --dish kousa_mahshi --dish wara_enab
    py -3.12 dataset/collect_commons.py --alias-index 1 --limit 22 --dish manakish --dish lahmeh_bi_ajin --dish menemen --dish souvlaki
    py -3.12 dataset/collect_commons.py --alias-index 3 --limit 25 --dish wara_enab
    py -3.12 dataset/collect_commons.py --alias-index 4 --limit 25 --dish kousa_mahshi
    py -3.12 dataset/collect_commons.py --pages 2 --limit 60 --dish falafel --dish tabbouleh --dish baklava --dish greek_salad --dish lahmacun --dish lasagna --dish tiramisu --dish churros --dish gozleme --dish ratatouille --dish bouillabaisse --dish gazpacho
    py -3.12 dataset/build_manifest.py --verify-pixels

To import additional images from the same selected archive classes, pass `--train 0` for the full training partition. To try an alternate Commons spelling, pass `--dish` and `--alias-index` using the zero-based position in `search_terms`. Public API results can change over time. Keep a copy of the existing `images/` and manifest for reproducible experiments.
