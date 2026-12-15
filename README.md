<div align="center">

# 🧬 Protein Subcellular Localization with CvT-13

**Multi-label classification of human protein subcellular localization from fluorescence microscopy images using Convolutional Vision Transformer (`microsoft/cvt-13`), supported by end-to-end DataFrame curation, RGB channel merging, and multi-label stratified splitting.**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20AMP-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/Hugging%20Face-CvT--13-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/microsoft/cvt-13)
[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-HPA%20Dataset-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/human-protein-atlas-image-classification/data)

</div>

---

## 📑 Table of Contents
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Preprocessing Pipeline](#-preprocessing-pipeline)
- [Models & Experiments](#-models--experiments)
- [Training Configuration](#-training-configuration)
- [Evaluation & Outputs](#-evaluation--outputs)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Tech Stack](#-tech-stack)
- [Acknowledgments](#-acknowledgments)

---

## 📌 Overview

Identifying where proteins localize inside human cells is essential for understanding biological processes and disease mechanisms. Since a single protein can localize to **multiple cellular compartments simultaneously**, this task is modeled as a **14-class multi-label image classification** problem.

Beyond training deep learning architectures, this project emphasizes **rigorous data engineering and preprocessing** on the highly imbalanced Human Protein Atlas dataset—combining frequency-based class selection, controlled undersampling, multi-channel RGB image reconstruction, and multi-label stratified splitting before training **Convolutional Vision Transformer (`microsoft/cvt-13`)** and comparative CNN/PCA baselines.

---

## 🗂️ Dataset

This project uses a **14-class curated subset** derived from the **[Human Protein Atlas Image Classification](https://www.kaggle.com/competitions/human-protein-atlas-image-classification/data)** dataset on Kaggle.

- **Official Source:** [Kaggle — Human Protein Atlas Image Classification Data](https://www.kaggle.com/competitions/human-protein-atlas-image-classification/data)
- **Raw Metadata:** `31,072` samples across 28 organelle classes (`train asli/train.csv`)
- **Curated Dataset:** `11,844` multi-label RGB microscopy images (`.png`), merged from separate red, green, and blue fluorescence channels.

### Latest Dataset Splits

| Split | Samples | Proportion | CSV File | Image Directory |
| :--- | :---: | :---: | :--- | :--- |
| **Train** | 8,285 | 70.0% | `train.csv` | `data/train/` |
| **Validation** | 2,370 | 20.0% | `val.csv` | `data/val/` |
| **Test** | 1,189 | 10.0% | `test.csv` | `data/test/` |
| **Total** | **11,844** | **100%** | `preproceccing/train_new.csv` | — |

### Target Organelle Classes (14 Labels)

The 14 classes with >1,000 raw occurrences are selected and mapped to contiguous indices (`0–13`) for multi-hot encoding in `ProteinDataset`:

| Mapped Index | HPA Original ID | Subcellular Compartment | Raw Count | Curated Count (`train_new.csv`) |
| :---: | :---: | :--- | :---: | :---: |
| `0` | `0` | Nucleoplasm | 12,885 | 3,914 |
| `1` | `1` | Nuclear membrane | 1,254 | 1,005 |
| `2` | `2` | Nucleoli | 3,621 | 1,305 |
| `3` | `3` | Nucleoli fibrillar center | 1,561 | 1,022 |
| `4` | `4` | Nuclear speckles | 1,858 | 1,035 |
| `5` | `5` | Nuclear bodies | 2,513 | 1,062 |
| `6` | `6` | Endoplasmic reticulum | 1,008 | 1,000 |
| `7` | `7` | Golgi apparatus | 2,822 | 1,083 |
| `8` | `11` | Intermediate filaments | 1,093 | 1,000 |
| `9` | `14` | Microtubules | 1,066 | 1,000 |
| `10` | `19` | Centrosome | 1,482 | 1,011 |
| `11` | `21` | Plasma membrane | 3,777 | 1,205 |
| `12` | `23` | Mitochondria | 2,965 | 1,068 |
| `13` | `25` | Cytosol | 8,228 | 2,442 |

---

## ⚙️ Preprocessing Pipeline

A modular 5-step preprocessing pipeline inside `preproceccing/` transforms the raw HPA files into a balanced, stratified multi-label dataset:

### 1. DataFrame & Tabular Preprocessing
1. **Class Frequency Analysis (`preproceccing/cek_frekuensi_0.ipynb`):**
   - Inspects label distribution across all `31,072` rows and 28 classes in `train asli/train.csv`.
   - Selects the **14 classes** exceeding 1,000 samples (`{0, 1, 2, 3, 4, 5, 6, 7, 11, 14, 19, 21, 23, 25}`).
2. **Data Selection & Undersampling (`preproceccing/data_clean_1_.ipynb`):**
   - Filters rows to keep only valid labels within the 14 target classes (removing non-target labels from multi-label entries and discarding empty targets).
   - Applies class-cap undersampling (`MAX_PER_CLASS = 1000`) to curb extreme majority-class dominance, producing `preproceccing/train_new.csv` (**11,844 samples**).
3. **RGB Channel Merging (`preproceccing/merge_data_2.ipynb`):**
   - Combines the separate grayscale fluorescence channels (`_red.png`, `_green.png`, `_blue.png`) for each `Id` using `PIL.Image.merge("RGB", (img_r, img_g, img_b))` into **11,844** composite RGB `.png` images (`0` failures).
4. **Multi-Label Stratified Splitting (`preproceccing/split_3.ipynb` & `preproceccing/move_4.ipynb`):**
   - Binarizes multi-label targets via `MultiLabelBinarizer` and applies two-stage `MultilabelStratifiedShuffleSplit` (`iterative-stratification`, `random_state=42`):
     - Stage 1 (`test_size=0.3`): splits into `train.csv` (**8,285**) and temporary pool (`3,559`).
     - Stage 2 (`test_size=0.333`): splits temporary pool into `val.csv` (**2,370**) and `test.csv` (**1,189**).
   - Organizes the resulting CSVs and images into `data/train/`, `data/val/`, and `data/test/`.

### 2. On-the-Fly Image Preprocessing & Augmentation
Handled by the custom `ProteinDataset` class during training:
- **Training Augmentations (`torchvision.transforms`):**
  - `RandomRotation(180)`
  - `RandomHorizontalFlip(p=0.5)`
  - `RandomVerticalFlip(p=0.5)`
- **Feature Processing:** `AutoImageProcessor.from_pretrained("microsoft/cvt-13", do_normalize=False, use_fast=True)`
- **Target Encoding:** Multi-hot 14-dimensional `torch.Tensor` labels.

---

## 🧠 Models & Experiments

- **Primary Model — CvT-13 (`cvt_13.ipynb`, `train_cvt13.py`):**
  - Pretrained `microsoft/cvt-13` (`CvtForImageClassification`) with a `Linear(384, 14)` multi-label classification head.
- **Dimensionality Reduction Experiments:**
  - `cvt_13_AfterCvT.ipynb` (`CvtWithPCA`): Global average pooling of `CvtModel` feature maps followed by `PCA(n_components=128)` before the linear classifier.
  - `cvt_13_PCA_BefforeCvT.ipynb`: `IncrementalPCA(n_components=8)` reconstruction on flattened input pixels prior to `CvT-13`.
  - `cvt_13_2DPCA.ipynb`: Additional `CvT-13` experiment notebook.
- **CNN Baselines:**
  - `restnet_50.ipynb`: `microsoft/resnet-50` (`ResNetForImageClassification`, `Linear(2048, 14)`).
  - `vgg_16.ipynb`: `torchvision.models.vgg16` (`VGG16_Weights.IMAGENET1K_V1`, `Linear(4096, 14)`, `224×224` resize).
- **Model Export (`model/`):**
  - Includes exported `.onnx` and `.pth` deployment artifacts (excluded from Git via `.gitignore`).

---

## 🔧 Training Configuration

| Component | Configuration |
| :--- | :--- |
| **Loss Function** | `nn.BCEWithLogitsLoss()` |
| **Optimizer** | `optim.Adam(lr=5e-5)` |
| **LR Scheduler** | `CosineAnnealingLR(T_max=50)` |
| **Epochs** | `50` |
| **Batch Size** | `16` |
| **Mixed Precision** | `torch.amp.autocast("cuda")` + `torch.amp.GradScaler("cuda")` |
| **Prediction Threshold** | `0.5` (after `torch.sigmoid`) |
| **Reproducibility** | `SEED = 42` (`torch`, `numpy`, `random`, `cudnn.deterministic=True`) |

---

## 📊 Evaluation & Outputs

Models are evaluated on the held-out test set across both the **lowest validation loss** checkpoint and the **highest validation macro F1** checkpoint using `scikit-learn`:
- **Accuracy** (`accuracy_score`)
- **Macro F1-Score** (`f1_score(..., average="macro")`)
- **Macro Precision** (`precision_score(..., average="macro")`)
- **Macro Recall** (`recall_score(..., average="macro")`)

### Saved Checkpoints & Visualizations
- **Checkpoints (`cvt_13/`):**
  - `best_cvt13.pth` — Lowest validation loss checkpoint
  - `best_f1_cvt13.pth` — Highest validation macro F1 checkpoint
  - `last_checkpoint.pth` — Full training state checkpoint (epoch, model, optimizer, scheduler, scaler, metric history)
- **Plots (`cvt_13/plot/`):**
  - `Training And Validation Loss.png`
  - `Training And Validation F1 Score.png`
  - `Multilabel Confusion Matrix Best_Model.png`
  - `Multilabel Confusion Matrix Best_F1.png`

---

## 📁 Project Structure

```text
.
├── cvt_13.ipynb                     # Main CvT-13 training & evaluation notebook (8,285 / 2,370 / 1,189)
├── train_cvt13.py                   # Script version of the CvT-13 training pipeline
├── cvt_13_AfterCvT.ipynb            # CvT-13 + post-backbone PCA (128 components)
├── cvt_13_PCA_BefforeCvT.ipynb      # Pre-backbone IncrementalPCA + CvT-13 experiment
├── cvt_13_2DPCA.ipynb               # Additional CvT-13 experiment
├── restnet_50.ipynb                 # ResNet-50 baseline
├── vgg_16.ipynb                     # VGG-16 baseline
├── train.csv / val.csv / test.csv   # Latest stratified split CSVs (8,285 / 2,370 / 1,189)
├── preproceccing/
│   ├── cek_frekuensi_0.ipynb        # Step 0: Class frequency analysis on raw HPA data (31,072 rows)
│   ├── data_clean_1_.ipynb          # Step 1: 14-class filtering & undersampling (11,844 rows)
│   ├── merge_data_2.ipynb           # Step 2: RGB channel merging (_red, _green, _blue -> .png)
│   ├── split_3.ipynb                # Step 3: Multi-label stratified train/val/test splitting
│   ├── move_4.ipynb                 # Step 4: Organizing images & CSVs into split folders
│   └── train_new.csv                # Curated 11,844-sample merged metadata
├── data/
│   ├── train/                       # 8,285 RGB microscopy images (.png)
│   ├── val/                         # 2,370 RGB microscopy images (.png)
│   └── test/                        # 1,189 RGB microscopy images (.png)
├── cvt_13/plot/                     # Loss/F1 curves & 14-class confusion matrices
├── log_training/                    # Terminal training logs
└── .gitignore                       # Excludes large model weights (*.pth, *.oonx)
```

> **Note:** Model weight files (`*.pth`, `*.oonx`) are excluded from version control via `.gitignore`.

---

## 🚀 Getting Started

1. **Clone the repository** and install dependencies:
   ```bash
   pip install torch torchvision transformers scikit-learn iterative-stratification pandas numpy pillow matplotlib seaborn
   ```
2. **Download the raw dataset** from the [Kaggle HPA Image Classification Competition](https://www.kaggle.com/competitions/human-protein-atlas-image-classification/data).
3. **Run the preprocessing pipeline** (`preproceccing/cek_frekuensi_0.ipynb` → `data_clean_1_.ipynb` → `merge_data_2.ipynb` → `split_3.ipynb` → `move_4.ipynb`), or place `train.csv`, `val.csv`, `test.csv` and `data/{train,val,test}/*.png` in the workspace root.
4. **Train & evaluate CvT-13** by running [`cvt_13.ipynb`](cvt_13.ipynb) (or `python train_cvt13.py`).

---

## 🛠️ Tech Stack

- **Deep Learning:** PyTorch, Torchvision, Hugging Face `transformers`
- **Data Engineering:** Pandas, NumPy, Pillow, `iterative-stratification`, Scikit-learn
- **Visualization:** Matplotlib, Seaborn

---

## 🙏 Acknowledgments

- [Human Protein Atlas Image Classification (Kaggle)](https://www.kaggle.com/competitions/human-protein-atlas-image-classification/data) for the subcellular protein fluorescence microscopy dataset.
- [Microsoft CvT (`microsoft/cvt-13`)](https://huggingface.co/microsoft/cvt-13) on Hugging Face for the pretrained Convolutional Vision Transformer model.
