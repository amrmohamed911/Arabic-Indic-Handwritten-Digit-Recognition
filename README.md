# Arabic-Indic Handwritten Digit Recognition

A Python project for classifying a **single handwritten Arabic-Indic digit (٠–٩)** with a custom convolutional neural network (CNN). The repository includes MADBase data preparation, tools for collecting and processing team-written samples, training and evaluation notebooks, trained model weights, and a single-digit prediction API.

> **Scope of this version:** The included model and recorded metrics are for MADBase. The collection and preprocessing tools are included, but handwritten participant scans and a final team-data manifest were not part of the supplied files. The reported test score therefore does not represent performance on the team’s handwriting or on multi-digit numbers.

## Project contents

- A script to download and export MADBase into image folders organized by dataset split and label.
- Tools to create printable writing sheets, deskew scanned sheets, crop digit cells, and build a data manifest.
- A notebook for training a custom CNN from scratch on 28×28 images, saving the best weights, and plotting training and validation curves.
- Saved CNN weights and Python helpers for loading the model and predicting one digit.
- A PDF record of a previous MADBase training and evaluation run.

## Recorded results

The attached run record reports the following results on the original MADBase test set:

| Metric | Recorded result |
|---|---:|
| Best validation accuracy | 99.55% |
| Training accuracy at the final epoch | 99.71% |
| Test accuracy | 99.05% |
| Weighted precision | 99.06% |
| Weighted recall | 99.05% |
| Weighted F1 score | 99.05% |
| Test images | 9,999 |
| Training epochs | 10 |
| CNN parameters | 421,642 |

These figures apply to MADBase only. They do not measure performance on team-collected scans or on full multi-digit numbers. See [CNN_RESULTS.md](docs/CNN_RESULTS.md) and the [run record](docs/custom_cnn_run_record.pdf). The notebook contains the training code; the PDF is a separate record of a previous run.

## Repository structure

```text
Arabic-Indic-Handwritten-Digit-Recognition/
├── README.md
├── requirements.txt
├── .gitignore
├── assets/
│   ├── writing_sheet.pdf
│   └── writing_sheet.png
├── data/
│   └── README.md
├── docs/
│   ├── CNN_RESULTS.md
│   ├── DATASET.md
│   └── custom_cnn_run_record.pdf
├── models/
│   └── best_custom_cnn.pth
├── notebooks/
│   ├── custom_cnn_training_and_evaluation.ipynb
│   └── dataset_collection_and_preparation.ipynb
└── src/
    ├── __init__.py
    ├── models/
    │   ├── __init__.py
    │   └── cnn_model.py
    └── data_collection/
        ├── README.md
        ├── __init__.py
        ├── build_manifest.py
        ├── crop_sheet.py
        ├── export_madbase.py
        ├── make_sheets.py
        └── sheet_layout.py
```

## Setup

Python 3.10 or newer is recommended. From the project directory, create and activate a virtual environment.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS or Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Train and evaluate the CNN

Open `notebooks/custom_cnn_training_and_evaluation.ipynb` in Google Colab or Jupyter and run its cells in order. The notebook downloads MADBase, creates training and validation subsets while keeping the original test set separate, trains the CNN, and saves the best model weights.

The recorded run used 47,999 training images, 12,000 validation images, and the original 9,999-image test set. The source dataset contains 59,999 training images and 9,999 test images.

## Prepare team-collected handwriting

The printable writing sheet is in `assets/`. Print it on A4 paper at 100% scale. Use a dark pen and make sure all four corner markers remain visible in the scan.

The collection and preprocessing notebook describes the workflow. The scripts are in `src/data_collection/`. To crop scanned sheets locally:

1. Put scans in a folder such as `scans/`.
2. Name each image with a writer ID followed by an underscore, for example `w01_sheet1.jpg`.
3. From `src/data_collection/`, run:

   ```bash
   python crop_sheet.py --input ../../scans --out ../../data/dataset/team
   ```

4. Review the corrected sheets in `team_debug/` and inspect the cropped samples before using them.

The cropper assigns labels based on the digit columns on the sheet. Use a complete, clear scan and fill digits in the intended columns. Check that exported labels match the visible digits before adding samples to a training set.

MADBase is not included because its image files are large. The `data/` directory contains instructions only. Participant scans and a final team-data manifest were also not included in the supplied project files.

## Predict a single digit

The model expects one prepared grayscale digit crop of size 28×28, with a white digit on a black background and pixel values from 0 to 255. The prediction helper applies the normalization used during training.

```python
import numpy as np
from src.models.cnn_model import load_model, predict_digit

model = load_model("models/best_custom_cnn.pth")
crop = np.zeros((28, 28), dtype=np.uint8)  # Replace with a prepared digit crop
label, confidence = predict_digit(model, crop)

print(label, confidence)
```

`label` is a class from 0 to 9, and `confidence` is the model's confidence score.

## Dataset

The exporter at `src/data_collection/export_madbase.py` downloads [MADBase from Hugging Face](https://huggingface.co/datasets/MagedSaeed/MADBase). Dataset details, counts, and organization are documented in [DATASET.md](docs/DATASET.md).

MADBase images are 28×28 grayscale images with ten labels (0–9). The project’s CNN training uses `Normalize((0.5,), (0.5,))`, which maps pixel values to approximately [-1, 1].

## Limitations

- The model classifies **one digit crop at a time**. It does not detect, segment, or order digits in a complete multi-digit number.
- The 99.05% test accuracy is for MADBase and should not be presented as a result on team handwriting or real-world paper scans.
- Team-collected handwriting must be scanned, cropped, reviewed, and labeled before it can be used for training or evaluation.
- Keep input preprocessing consistent with training: grayscale, 28×28, white digit on black background, then normalization to approximately [-1, 1].

