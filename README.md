<div align="center">

# FemoralCollapsePrediction

*Official implementation of **MICCAI 2025**: "Predicting Femoral Head Collapse Risk in Osteonecrosis Using Label Tokenization: A Multi-Modality Survival Analysis Approach"*

[![MICCAI 2025 Paper](https://img.shields.io/badge/MICCAI%202025-Paper-b31b1b?logo=adobeacrobatreader&logoColor=white)](https://papers.miccai.org/miccai-2025/0711-Paper2980.html)
[![Springer LNCS](https://img.shields.io/badge/Springer-LNCS-0077b6)](https://link.springer.com/chapter/10.1007/978-3-032-04927-8_49)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.1-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MONAI](https://img.shields.io/badge/MONAI-3D%20Medical%20AI-00a896)](https://monai.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[Overview](#overview) &middot;
[Repository Structure](#repository-structure) &middot;
[Environment](#environment) &middot;
[Data Format](#data-format) &middot;
[Usage](#usage) &middot;
[Third-Party Notices](#third-party-notices) &middot;
[Citation](#citation)

</div>

---

## Overview

This repository provides the clean, public implementation of our MICCAI 2025 framework for predicting time-to-collapse survival risk in **osteonecrosis of the femoral head (ONFH)**. The proposed tri-stream architecture fuses three complementary modalities:

1. **3D T1-Weighted MRI** encoded with a 3D residual backbone (`ResNet3D`).
2. **3D Anatomical & Necrosis Segmentation Mask** encoded via **Spatial Label Tokenization** (`LabelFeatureExtractor2` with patchified class embeddings and learnable attention pooling).
3. **Clinical Grading Features** encoded with `ClinicMLP` (proposed contrastive model) or `FTTransformer` (ablation baseline).

The proposed model (`SurvivalContrastEmbedNet2`) is trained end-to-end with a **Cox proportional hazards partial log-likelihood loss** (`src/loss/coxph_loss.py`) combined with **progressive rank-n-contrast regularization** (`ProgRnCLoss`, `src/loss/mc_loss.py`).

<p align="center">
  <img src="src/img/fig1.jpg" alt="Dataset overview" width="88%">
  <br>
  <em>Overview of multi-modality inputs and longitudinal collapse follow-up labels.</em>
</p>

<p align="center">
  <img src="src/img/fig2.jpg" alt="Proposed framework workflow" width="88%">
  <br>
  <em>Architecture of the label-tokenization multi-modality survival analysis framework.</em>
</p>

## Repository Structure

```text
FemoralCollapsePrediction/
├── multi_modality/
│   ├── train_ft_resnet18_mlp_contrast_surv.py   # Proposed tri-stream contrastive survival trainer
│   ├── test_ft_resnet18_contrast_surv.py        # Proposed model evaluator (C-index, iAUC, AUC@t)
│   ├── train_ft_resnet18_mlp_embed_surv.py      # FTTransformer + Cox-only ablation trainer
│   └── test_ft_resnet18_embed_surv.py           # Ablation evaluator
├── scripts/
│   └── split_patients.py                        # Leakage-free patient-level K-fold CV splitter
├── src/
│   ├── dataset/                                 # Multi-modality dataset & MONAI transforms
│   ├── img/                                     # Paper overview figures
│   ├── loss/                                    # Cox PH loss & ProgRnC contrastive survival loss
│   ├── metrics/                                 # Concordance index (C-index) & time-dependent AUC
│   ├── model/                                   # ResNet3D, LabelFeatureExtractor, ClinicMLP, FTTransformer
│   ├── stats/                                   # Kaplan-Meier utilities
│   └── utils/                                   # MHD I/O, mean/std stats, validation, visualization
├── tests/
│   └── test_split_patients.py                   # Unit tests for patient-level split integrity
├── Dockerfiles/Dockerfile                       # CUDA 12.1 + Conda Python 3.12 container
├── requirements.txt
├── THIRD_PARTY_NOTICES.md
└── LICENSE
```

## Environment

### Option 1: Docker (Recommended)

```bash
docker build -f Dockerfiles/Dockerfile -t femoral-collapse:latest .
```

### Option 2: Conda / pip

```bash
conda create -n onfh python=3.12 -y
conda activate onfh
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Data Format

No patient data or clinical spreadsheets are distributed in this repository. To run the code on your own IRB-approved cohort, organize the volumes and clinical table as follows:

```text
/path/to/mri_volumes/
├── CASE_001_L/
│   ├── raw_mri_cropped.mhd     # 3D T1 MRI volume (cropped around femoral head)
│   ├── raw_mri_cropped.raw
│   ├── label.mhd               # 3D segmentation mask (integer classes 0..n_classes-1)
│   └── label.raw
└── CASE_001_R/
    └── ...
```

The clinical Excel file (`.xlsx`) must use the sample folder name (e.g., `CASE_001_L`) as the index column (column 0), followed by:
- **Columns 1–5:** 5 integer-encoded categorical clinical features (default cardinalities `[2, 4, 3, 3, 3]`).
- **Column 6:** Binary collapse event indicator (`0` = censored, `1` = collapsed).
- **Column 7:** Follow-up duration in months (non-negative float).

### Generate Leakage-Free Patient-Level Splits

To ensure bilateral hips from the same patient never appear in different folds (using exact patient IDs, not prefix matching):

```bash
python scripts/split_patients.py \
  --tabular_data_path /path/to/clinical_table.xlsx \
  --output_dir /path/to/cv_splits \
  --n_folds 5 \
  --val_ratio 0.15 \
  --seed 0
```

## Usage

### 1. Proposed Model (Label Tokenization + Cox PH + ProgRnCLoss)

**Train:**

```bash
python multi_modality/train_ft_resnet18_mlp_contrast_surv.py \
  --image_data_dir /path/to/mri_volumes \
  --tabular_data_path /path/to/clinical_table.xlsx \
  --cv_dir /path/to/cv_splits \
  --fold 1 \
  --exp_n proposed_mlpTab64_conEmbedNet2 \
  --contrast_factor 0.5 \
  --dropout 0.1 \
  --lr 4e-5 \
  --batch_size 16 \
  --n_workers 4 \
  --log_dir ./logs/proposed/fold1 \
  --writer_dir ./runs/proposed/fold1
```

> **Note:** `ProgRnCLoss` requires enough samples per mini-batch to form anchor/positive/negative pairs (recommended `--batch_size >= 8`). Add `--amp` to enable optional CUDA automatic mixed precision.

**Evaluate:**

```bash
python multi_modality/test_ft_resnet18_contrast_surv.py \
  --image_data_dir /path/to/mri_volumes \
  --tabular_data_path /path/to/clinical_table.xlsx \
  --cv_dir /path/to/cv_splits \
  --fold 1 \
  --exp_n proposed_mlpTab64_conEmbedNet2 \
  --checkpoint_path ./logs/proposed/fold1/best_model.pth \
  --save_root ./results
```

### 2. Ablation Baseline (FTTransformer + Label Tokenization + Cox PH Only)

```bash
python multi_modality/train_ft_resnet18_mlp_embed_surv.py \
  --image_data_dir /path/to/mri_volumes \
  --tabular_data_path /path/to/clinical_table.xlsx \
  --cv_dir /path/to/cv_splits \
  --fold 1 \
  --exp_n embedMLP4_exp \
  --log_dir ./logs/embedMLP4_exp/fold1 \
  --writer_dir ./runs/embedMLP4_exp/fold1
```

```bash
python multi_modality/test_ft_resnet18_embed_surv.py \
  --image_data_dir /path/to/mri_volumes \
  --tabular_data_path /path/to/clinical_table.xlsx \
  --cv_dir /path/to/cv_splits \
  --fold 1 \
  --exp_n embedMLP4_exp \
  --checkpoint_path ./logs/embedMLP4_exp/fold1/best_model.pth \
  --save_root ./results
```

Evaluation scripts save `testing_results_survival.xlsx` (`C-index`, integrated time-dependent `iAUC` across 12–120 months, and `AUC` at 6, 12, 24, 36, 60, and 120 months) alongside per-sample `risk_scores.xlsx`.

### 3. Run Split Integrity Unit Tests

```bash
python -m unittest discover -s tests -v
```

## Notes on Released Code

Compared with internal experimental scripts, this public release:
- Removes all institutional paths, clinical data references, and unused scratch/baseline scripts.
- Uses exact patient-ID grouping in `scripts/split_patients.py` and enforces train/val and train/test disjointness assertions in all training and evaluation scripts.
- Fixes edge-case numerical bugs (all-censored batch handling in Cox loss, `Na == 0` guard in `ProgRnCLoss`, operator precedence in `SurvivalContrastEmbedNet2`/`3` & `SurvivalContrastNet4`, missing channel expansion in contrastive inference, and zero-range guard in slice visualization).
- Documents full upstream open-source attributions in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Third-Party Notices

This project builds on code from [Novartis/torchsurv](https://github.com/Novartis/torchsurv) (MIT), [numanai/SurvRNC](https://github.com/numanai/SurvRNC) (MIT), and [yandex-research/rtdl-revisiting-models](https://github.com/yandex-research/rtdl-revisiting-models) (Apache-2.0). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for complete copyright notices and license texts.

## Citation

If you find this work helpful in your research, please cite our MICCAI 2025 paper:

```bibtex
@InProceedings{Li_FemoralCollapse_MICCAI2025,
  author    = {Li, Ganping and Otake, Yoshito and Kameda, Yuito and Uemura, Keisuke and Takashima, Kazuma and Mae, Hirokazu and Kono, Sotaro and Hamada, Hidetoshi and Okada, Seiji and Sugano, Nobuhiko and Sato, Yoshinobu},
  title     = {Predicting Femoral Head Collapse Risk in Osteonecrosis Using Label Tokenization: A Multi-Modality Survival Analysis Approach},
  booktitle = {Proceedings of Medical Image Computing and Computer Assisted Intervention -- MICCAI 2025},
  year      = {2025},
  publisher = {Springer Nature Switzerland}
}
```
