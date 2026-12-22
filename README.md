# Lightweight and Explainable Deep Learning for Potato Leaf Disease Classification

MSc Data Science final project (7PAM2002), University of Hertfordshire. Author: Sai Krishna Nallavula.

The project compares MobileNetV2, EfficientNetB0 and MobileNetV3Small for classifying potato leaves as Early Blight, Late Blight or Healthy. It uses feature extraction and fine-tuning, measures size and speed, and explains the selected model with Grad-CAM.

![Grad-CAM maps of the selected model](results/figures/gradcam_best.png)

*Grad-CAM maps of the selected model for two test leaves of each class. Leaf images: PlantVillage (2016), CC BY-SA 3.0.*

## Results

Fine-tuned models. The data are split by leaf.

| Model | Test macro F1 (mean of 3 seeds) | Cross-validation macro F1 (5 folds) | File size | Time per image |
|---|---|---|---|---|
| **EfficientNetB0** (selected) | 1.000 | 0.980 | 16.0 MB | 12.8 ms |
| MobileNetV3Small | 0.981 | 0.962 | 3.7 MB | 1.5 ms |
| MobileNetV2 | 0.962 | 0.948 | 8.9 MB | 7.1 ms |

Size and time are for 32-bit TensorFlow Lite files on one CPU thread of an Apple M5 computer.

- EfficientNetB0 has the best scores. MobileNetV3Small is the best trade-off for a phone, being 4.3 times smaller and 8.8 times faster.
- The test set has only 54 leaves, so the cross-validation score is the more realistic estimate.
- The Grad-CAM heat of the selected model falls mostly on the leaf (87.6%). It does not prove that the exact lesions were used.
- All photographs show single leaves on a plain background. The models have not been tested in the field and should not be used for real treatment decisions.

![Test F1 against file size and prediction time](results/figures/tradeoff.png)

## Files

| Path | Contents |
|---|---|
| `Potato_Leaf_Final.ipynb` | Final code with all outputs. The report is based only on this notebook. |
| `results/` | Tables (CSV), figures (PNG), and TensorFlow Lite models |
| `earlier_versions/` | Earlier notebooks, kept to show how the code developed |
| `requirements.txt` | Package versions used |

Two large model files are not on GitHub: `results/selected_model.keras` (38.5 MB) and `results/tflite/EfficientNetB0_32-bit.tflite` (16 MB). Running the notebook creates them again.

## How to run

1. Install Python 3.12 and Git.
2. Run `pip install -r requirements.txt`.
3. Open `Potato_Leaf_Final.ipynb` and run all cells from top to bottom.

The first run downloads the potato images and needs an internet connection. If you already have the dataset, set the environment variable `PLANTVILLAGE_DIR` to its folder.

A full run took about two hours on an Apple M5 CPU. To check quickly that the code works, set `QUICK_TEST=1` before starting Jupyter. This trains for one epoch only, so its scores are not meaningful, and it overwrites the files in `results/`.

## Data

Original PlantVillage repository: https://github.com/spMohanty/PlantVillage-Dataset (commit `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`). The project uses 2,152 potato photographs of 538 leaves. The author's copy on Hugging Face is marked CC BY-SA 3.0. The dataset is not included here. The figures and notebook outputs show some of its images, and these stay under the licence of the dataset.

## Method in short

- The data are split by leaf (80/10/10), because each leaf was photographed four times.
- Settings and the final model are chosen with validation data. Test data are used only for reporting.
- Each final model is trained with seeds 42, 43 and 44.
- Five-fold cross-validation is also split by leaf.

## Earlier versions

Both earlier notebooks split the images at random, so photographs of one leaf could be in the training and test sets. Their scores should not be compared with the final results.

- `v1_frozen_grid_search.ipynb`: frozen networks and a nine-setting grid search
- `v2_feature_extraction_vs_fine_tuning.ipynb`: feature extraction against fine-tuning

## Use of generative AI

The final notebook was written with Claude (Anthropic), starting from the two earlier notebooks. The README was also drafted with Claude. See the declaration in the report.
