# Mediterranean Tracker

This coursework project adapts an ImageNet-pretrained MobileNetV2 to recognize Mediterranean dishes. PyTorch is the main implementation. The regional PyTorch checkpoint covers 40 dishes, including tabbouleh. The earlier 26-dish runs provide a matched TensorFlow and PyTorch coursework comparison.

The photo manifest, calorie references, and images are local. See the [dataset guide](dataset/README.md) for the required files and their sources.

## Work together on GitHub

Use your own GitHub account and configure Git with an email associated with that account. Create a branch for each task, then open a pull request into `main` so your teammate can review the change.

```powershell
git switch main
git pull --ff-only
git switch -c feature/describe-your-change
py -3.12 -m unittest -v test_recognition_benchmark
```

Include the checks you ran in the pull request. On a fresh clone, the tests that need local manifests skip until the data is available. Keep photos, manifests, checkpoints, and run outputs in the local ignored folders.

## Predict with the current PyTorch model

From PowerShell in the project folder, run the saved 40-dish model on a JPG.

```powershell
& ./.venv/pytorch/Scripts/python.exe train_pytorch.py --output-dir runs/regional-40/pytorch --predict 'C:/path/to/food.jpg'
```

See [Train the regional PyTorch model](#train-the-regional-pytorch-model) to rebuild this checkpoint.

## Try the meal tracker

### Browser demo

Run the frontend from PowerShell. It uses the same local checkpoints, nutrition table, and meal journal as the terminal version.

```powershell
& ./.venv/pytorch/Scripts/python.exe -m pip install Flask==3.1.2
& ./.venv/pytorch/Scripts/python.exe tracker_web.py
```

Open [the local tracker](http://127.0.0.1:5050). Drop in a photo or try the sample, then confirm a dish and choose a nutrition reference. The journal lets you view a date and edit portions. The 108-dish option uses the local expanded checkpoint when available.

The local `dataset/nutrients.json` file adds protein, carbohydrates, fat and fiber to matching recipes. Enter the portion once to see the estimates in grams. The journal keeps the original rates when you edit a portion. A partial daily total shows how many meals contributed. Older entries and recipes without data show unknown values.

After a scan, open **Explain prediction**. Pick any of the three suggestions to compare its Grad-CAM overlay with the exact image crop MobileNetV2 saw. Changing this menu only changes the explanation. Select a dish from the prediction buttons to log it.

Grad-CAM averages the gradients of a dish's raw score across each final feature map. It combines the maps with those weights and keeps positive contributions. Warmer areas show stronger support within that image. Each map scales independently, so color intensity cannot compare confidence between dishes. The original grid is only 7 × 7, too coarse to outline ingredients or measure portions.

Run the web and Grad-CAM tests from the same environment. They use a temporary journal and small test inputs.

```powershell
& ./.venv/pytorch/Scripts/python.exe -m unittest -v test_tracker_web test_recognition_benchmark test_grad_cam
```

### Terminal demo

Use a meal photo with the local 40-dish checkpoint and `dataset/nutrition.tsv`.

```powershell
& ./.venv/pytorch/Scripts/python.exe track_meal.py 'C:/path/to/food.jpg'
```

Add `--expanded` to try the local 108-dish checkpoint if it has been trained on this laptop.

```powershell
& ./.venv/pytorch/Scripts/python.exe track_meal.py --expanded 'C:/path/to/food.jpg'
```

Choose the dish from the three guesses, then pick the nutrition reference that best matches your meal. Enter the portion in grams or in the serving units listed by the source. The tracker prints the estimate and links to the reference.

If the guesses miss your dish, choose **Choose a different dish** and search by name. You can also start with a search instead of a photo. Search uses the dishes with nutrition references and includes alternate names from the local dish catalog.

```powershell
py -3.12 track_meal.py --manual
```

Enter `y` to save the meal in the local history. To see today's meals and estimated total, run:

```powershell
py -3.12 track_meal.py --today
```

Use `--day` to see what you saved on an earlier date. With `--edit-portion`, pick a meal and enter the corrected amount in the same units. Leave the date out to edit today's meals.

```powershell
py -3.12 track_meal.py --day 2026-11-23
py -3.12 track_meal.py --edit-portion
py -3.12 track_meal.py --edit-portion 2026-11-23
```

The history is stored in the ignored `runs/meal_history.sqlite3` file.

## Run on Windows

Open PowerShell in the project root. Use Python 3.12 and separate virtual environments for the two CPU installations.

```powershell
py -3.12 -m venv .venv/tensorflow
& ./.venv/tensorflow/Scripts/python.exe -m pip install tensorflow==2.20.0 pillow

py -3.12 -m venv .venv/pytorch
& ./.venv/pytorch/Scripts/python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
```

The first run downloads the pretrained weights. Set these cache paths to keep the weights in the local project.

```powershell
$env:KERAS_HOME = Join-Path $PWD.Path 'runs/.cache/keras'
$env:TORCH_HOME = Join-Path $PWD.Path 'runs/.cache/torch'
New-Item -ItemType Directory -Force $env:KERAS_HOME, $env:TORCH_HOME | Out-Null
```

### TensorFlow coursework comparison

```powershell
& ./.venv/tensorflow/Scripts/python.exe train_tensorflow.py --smoke-test
& ./.venv/tensorflow/Scripts/python.exe train_tensorflow.py --epochs 8 --seed 42
& ./.venv/tensorflow/Scripts/python.exe train_tensorflow.py --predict 'C:/path/to/food.jpg'
```

### PyTorch

```powershell
& ./.venv/pytorch/Scripts/python.exe train_pytorch.py --smoke-test
& ./.venv/pytorch/Scripts/python.exe train_pytorch.py --epochs 8 --seed 42
& ./.venv/pytorch/Scripts/python.exe train_pytorch.py --predict 'C:/path/to/food.jpg'
```

## Reproduce the 26-dish comparison

The expansion uses the frozen `dataset/photos_initial.tsv` and `dataset/review/expanded/approved.tsv`, a local list of visually reviewed Wikimedia Commons photos. The builder reads the cached source records, filters duplicates, and assigns the additional photos by photographer while preserving the original splits. Keep the snapshot, review list, cached records, and images together to rebuild the expanded manifest.

```powershell
& ./.venv/pytorch/Scripts/python.exe dataset/expand_benchmark.py
py -3.12 -m unittest -v test_recognition_benchmark
& ./.venv/tensorflow/Scripts/python.exe train_tensorflow.py --manifest dataset/photos_expanded.tsv --epochs 8 --seed 42 --output-dir runs/expanded-26/tensorflow
& ./.venv/pytorch/Scripts/python.exe train_pytorch.py --manifest dataset/photos_expanded.tsv --epochs 8 --seed 42 --output-dir runs/expanded-26/pytorch
```

To predict a new JPG, use the corresponding `--output-dir` with `--predict`. Local results include both `run.json` files and the per-dish comparison in `runs/expanded-26/report.md`.

## Compare the 26-dish models on phone photos

The comparison runs the two saved checkpoints from `runs/expanded-26`. Set up the empty dish folders from PowerShell.

```powershell
py -3.12 compare_phone_photos.py --setup
```

Copy fresh JPG or PNG files into `dataset/phone_test/<dish_id>/<session>/<photo>`. Use one picture per dish in each capture session. For example, `dataset/phone_test/manakish/lunch_01/plate.jpg` and `dataset/phone_test/manakish/dinner_02/plate.jpg` should show separately prepared or purchased plates. Use the correct dish folder before running the models. Export HEIC files as JPG. Portrait rotation stored by the phone is applied during inference. [Pillow EXIF orientation](https://pillow.readthedocs.io/en/stable/reference/ImageOps.html#PIL.ImageOps.exif_transpose)

For a first run, aim for three sessions per dish across six dishes such as `manakish`, `wara_enab`, `falafel`, `hummus`, `greek_salad`, and `shawarma`. Put dishes outside the 26 labels, such as kousa mahshi, or non-food examples in `dataset/phone_test/other/<session>/` to see how the models respond. Both models always suggest a trained dish. The evaluator shows these guesses outside the accuracy totals.

```powershell
py -3.12 compare_phone_photos.py
Invoke-Item -LiteralPath runs/phone_test/comparison.md
```

The local reports include top-1 and top-3 accuracy, per-dish counts, and the three guesses per framework in `comparison.json`. The script checks the saved benchmark manifest and rejects exact copies of its photos. Use newly taken photos because edited copies can have different checksums. Keep this set for evaluation when training new checkpoints.

## Run PyTorch with tabbouleh

The 27-dish PyTorch run adds reviewed Wikimedia Commons photos to a copy of the 26-dish manifest. The two-framework comparison above still uses the original matched pair of checkpoints. The separate 27-dish checkpoint accepts a JPG through `--predict`.

```powershell
& ./.venv/pytorch/Scripts/python.exe dataset/expand_benchmark.py --original dataset/photos_expanded.tsv --reviewed dataset/review/tabbouleh/approved.tsv --output dataset/photos_with_tabbouleh.tsv
& ./.venv/pytorch/Scripts/python.exe train_pytorch.py --manifest dataset/photos_with_tabbouleh.tsv --output-dir runs/expanded-27/pytorch --epochs 8 --seed 42
```

## Train the regional PyTorch model

The regional manifest starts from the 27-dish manifest and adds reviewed Wikimedia Commons photos. Earlier photos keep their split assignments. The reviewed photo list, cached records, images, and reports are local.

```powershell
& ./.venv/pytorch/Scripts/python.exe dataset/expand_benchmark.py --original dataset/photos_with_tabbouleh.tsv --reviewed dataset/review/regional/approved.tsv --output dataset/photos_regional.tsv
& ./.venv/pytorch/Scripts/python.exe train_pytorch.py --manifest dataset/photos_regional.tsv --output-dir runs/regional-40/pytorch --epochs 8 --seed 42
```

The results are in `runs/regional-40/report.md`.

## How the benchmark works

1. Open the selected manifest, which defaults to `dataset/photos.tsv`, and keep rows marked `candidate`. A dish qualifies with 25 training, four validation, and four test photos or more. The loader assigns label IDs alphabetically, checks file paths and duplicate checksums, and rejects source groups that span splits.
2. Resize and normalize photos for the official weights in each framework. Both scripts keep the feature extractor frozen and calculate the training and validation features once. They use a single new classification layer and select its checkpoint by lowest validation loss.
3. Save and reload the checkpoint, then predict a validation photo. A smoke test ends here after one epoch.
4. In a full run, score the selected checkpoint on the test split. The baseline always predicts the most common dish in training. When counts tie, the alphabetically first label wins. Each `run.json` records the manifest checksum, label order, split sizes, epoch metrics, per-dish test results, and individual predictions. Overall accuracy weights each photo equally. Mean per-dish accuracy gives each dish equal weight. The confusion matrix uses actual dishes as rows and predicted dishes as columns.

Training writes to `runs/tensorflow/` or `runs/pytorch/`. Smoke tests use separate directories ending in `-smoke`. Use `--output-dir` to save a separate run or load it for prediction. Git excludes the `runs/` directory.

Expand the benchmark using the local `dataset/coverage.tsv` table. Add validation photos for the Levant, Egypt, and Maghreb. Increase training and holdout coverage in Greece, Cyprus, Anatolia, and Malta. For FFoCat's Italian classes, an independent test set is often the missing split. Keep all photos of a plate or cooking session together and set aside fresh phone photos for the classroom demonstration. Review inherited photo labels before interpreting benchmark results as classroom recognition accuracy.
