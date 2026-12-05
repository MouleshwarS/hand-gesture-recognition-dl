# Hand Gesture Recognition Using PyTorch and Gradio

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MouleshwarS/hand-gesture-recognition-dl/blob/main/ASL_Gradio_App.ipynb)

Designed and trained a Convolutional Neural Network (CNN) in PyTorch to classify static American Sign Language (ASL) fingerspelling gestures from the Sign Language MNIST dataset, complete with exploratory data analysis, a TensorFlow/Keras baseline, and an interactive Gradio web interface for real-time image and webcam inference.

## Project Structure
- `HGR_EDA.ipynb` — Exploratory Data Analysis covering class balance across splits, 24-class gesture grids, pixel intensity/contrast distributions, class-average prototype heatmaps (`E`/`M`/`S` overlap analysis), and 2D PCA projections.
- `HGR_PyTorch.ipynb` — Primary PyTorch implementation featuring a stratified train/validation split, `SignLanguageCNN` training with best-checkpoint saving, per-class confidence and sensitivity/specificity analysis, confusion matrix, and misclassification inspection.
- `HGR_Tensorflow.ipynb` — Baseline TensorFlow/Keras CNN implementation for Sign Language MNIST classification.
- `ASL_Gradio_App.ipynb` — Interactive Gradio UI powered by the trained PyTorch model (`best_sign_language_cnn.pth`), supporting image uploads, webcam capture, and preloaded test samples.
- `HGR_Images.ipynb` — Utility script to export sample `28x28` grayscale images per ASL letter from the CSV dataset.
- `best_sign_language_cnn.pth` — Saved PyTorch model weights from the lowest validation-loss checkpoint.
- `sample_images/` — Labeled `28x28` sample images (`A`–`Y`, excluding `J` and `Z`) for instant testing in Gradio.
- `requirements.txt` — Python dependencies required to run the notebooks and Gradio app.

## Dataset Description
The dataset contains `28x28` grayscale images (`0`–`255`) of `24` out of `26` letters of the English alphabet (`J` and `Z` are omitted as they require motion). The raw data is provided as flattened pixel rows across separate training and test CSV files.

To create the original dataset, an ImageMagick pipeline cropped images to hands-only, converted them to grayscale, resized them to `28x28`, and generated `50+` variations per sample using resampling filters (`Mitchell`, `Robidoux`, `Catrom`, `Spline`, `Hermite`), `5%` random pixelation, `+/- 15%` brightness/contrast shifts, and `3`-degree rotations.
- **Title:** Sign Language MNIST
- **URL:** https://www.kaggle.com/datasets/datamunge/sign-language-mnist

### Data Splits
To prevent test-set leakage during hyperparameter and learning-rate scheduling, the original training set is split `85% / 15%` (stratified by class) into dedicated training and validation sets, keeping the test set completely unseen until final evaluation:

| Split | Samples | Columns / Shape | Purpose |
| :--- | :---: | :---: | :--- |
| **Training (`X_tr`)** | `23,336` | `28 x 28 x 1` (from `27,455` train rows) | Model weight updates with online data augmentation |
| **Validation (`X_val`)** | `4,119` | `28 x 28 x 1` (15% stratified split) | `ReduceLROnPlateau` scheduling & best-model checkpointing |
| **Test (`X_test`)** | `7,172` | `28 x 28 x 1` (`785` CSV columns) | Unbiased final accuracy, confidence margin, and confusion matrix evaluation |

### Preprocessing & Data Augmentation
- **Label Remapping:** Raw CSV labels (`0`–`24`, skipping `9` for `J`) are remapped cleanly to contiguous class indices `0`–`23`.
- **Normalization:** All splits are scaled to tensors and standardized with `mean=[0.5], std=[0.5]`.
- **Training Augmentation (`torchvision.transforms`):** Applied exclusively to the training split to improve real-world robustness:
  - `ColorJitter(brightness=0.35, contrast=0.35)`
  - `RandomAffine(degrees=18, translate=(0.12, 0.12), scale=(0.82, 1.18), shear=10)`
  - `RandomPerspective(distortion_scale=0.15, p=0.4)`
  - `RandomErasing(p=0.25, scale=(0.02, 0.12), value=0)`

## CNN Architecture & Training (PyTorch)
Implemented in PyTorch (`SignLanguageCNN`) using three convolutional feature-extraction blocks followed by a regularized fully connected classifier:
- **Convolutional Blocks (x3):** `Conv2d` (`32 -> 64 -> 128` filters, `3x3` kernel, `padding=1`) → `BatchNorm2d` → `LeakyReLU(0.1)` → `MaxPool2d(2x2)` → `Dropout2d(0.2)`
- **Classifier Head:** `Flatten` (`128 * 3 * 3 = 1152`) → `Linear(1152, 512)` → `LeakyReLU(0.1)` → `Dropout(0.5)` → `Linear(512, 24)`
- **Loss & Optimization:**
  - **Loss Function:** `CrossEntropyLoss(label_smoothing=0.1)`
  - **Optimizer:** `AdamW(lr=0.001, weight_decay=1e-4)`
  - **Scheduler:** `ReduceLROnPlateau(mode='min', factor=0.5, patience=3)` monitoring validation loss
  - **Batch Size & Epochs:** `128` batch size for `25` epochs, saving the checkpoint (`best_sign_language_cnn.pth`) with the lowest validation loss

## Results
- **Unbiased Test Accuracy:** Achieved **99.76%** overall accuracy on the held-out `7,172`-sample test set, with `100.00%` accuracy across `23` out of `24` classes (`E` achieved `96.59%`, occasionally confused with visually similar closed-fist signs `M` and `S`).
- **Generalization:** Because heavy geometric/photometric augmentations and dropout are active only during training, validation and test accuracies exceed training accuracy without overfitting.
- **Evaluation:** Includes per-class Sensitivity, Specificity, Precision, Recall, F1-Score, Top-1 vs. Top-2 confidence margins, a 24-class confusion matrix, and a visual grid of all misclassified test samples.

## Quick Start

### Option 1: Run Instantly in Google Colab (Zero Setup)
1. Click the **Open in Colab** badge at the top of this README.
2. Run all cells (`Runtime → Run all`)—the notebook automatically clones the model weights and sample images and launches an interactive Gradio web interface in your browser.

### Option 2: Run Locally
1. **Clone the repository and install dependencies:**
   ```bash
   git clone [https://github.com/MouleshwarS/hand-gesture-recognition-dl.git](https://github.com/MouleshwarS/hand-gesture-recognition-dl.git)
   cd hand-gesture-recognition-dl
   pip install -r requirements.txt
