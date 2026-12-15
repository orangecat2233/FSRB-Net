# FSRB-Net: A Lightweight Fourier Spectral Residual Network for Cross-Condition Bearing Fault Diagnosis

## 1. Overview

FSRB-Net is a lightweight deep-learning framework for cross-condition bearing fault diagnosis. It combines frequency-oriented feature extraction, spectral feature enhancement, coordinate attention, and domain-adversarial learning.

The repository provides the implementation and scripts for data preparation, image-representation generation, model training, evaluation, and model-complexity analysis.

The main components are:

* **FSRB-A and FSRB-B:** Complementary spectral-residual feature extraction blocks.
* **FourierSR:** Fourier-based spectral feature enhancement.
* **CoordAtt:** Coordinate attention for direction-aware feature recalibration.
* **DANN:** Domain-adversarial learning for unsupervised cross-condition adaptation.

## 2. Repository Contents

    FSRB-Net/
    ├── configs/              # Experiment configurations
    ├── data/
    │   ├── HUST/
    │   │   └── raw/          # Original HUSTbearing files
    │   └── CWRU/
    │       └── raw/          # Original CWRU files
    ├── src/                  # Model, data, and training implementations
    ├── tests/                # Test and validation scripts
    ├── requirements.txt      # Python dependencies
    ├── run_prepare.py        # Dataset inspection and image generation
    ├── run_train.py          # Model training and domain adaptation
    ├── run_evaluate.py       # Checkpoint evaluation
    ├── run_complexity.py     # Model-complexity analysis
    ├── .gitignore
    └── README.md

## 3. Datasets

This repository includes the raw HUSTbearing and Case Western Reserve University (CWRU) bearing data used in this study. Files are organized by operating condition under `data/HUST/raw/` and `data/CWRU/raw/`, respectively.

### 3.1 HUSTbearing Dataset

**The raw HUSTbearing files (`.xls`) used in this study are included in this repository.**

[Raw files by operating condition](https://github.com/orangecat2233/FSRB-Net/tree/main/data/HUST/raw) · [Example files at 65 Hz](https://github.com/orangecat2233/FSRB-Net/tree/main/data/HUST/raw/65Hz)

**Original source** — [HUSTbearing](https://github.com/CHAOZHAO-1/HUSTbearing-dataset)

**Reference** — Zhao, C., Zio, E., & Shen, W. (2024). Domain generalization for cross-domain fault diagnosis: An application-oriented perspective and a benchmark study. *Reliability Engineering & System Safety*, 109964. [DOI](https://doi.org/10.1016/j.ress.2024.109964).

The HUSTbearing dataset contains bearing vibration signals collected under different operating conditions and health states. The raw data are provided as Excel files (`.xls`).

* Sampling frequency: 25.6 kHz.
* Operating conditions: multiple motor operating frequencies, organized into frequency-specific subdirectories.
* Data organization: each operating-condition directory contains Excel files named according to the corresponding health-state or signal category.

For example, the `65Hz` directory contains the following files: data/HUST/raw/65Hz/ ├── 0.5X_B_65Hz.xls ├── 0.5X_C_65Hz.xls ├── 0.5X_I_65Hz.xls ├── 0.5X_O_65Hz.xls ├── B_65Hz.xls ├── C_65Hz.xls ├── H_65Hz.xls ├── I_65Hz.xls └── O_65Hz.xls

The repository also contains corresponding directories for other operating frequencies, organized in the same manner.

### 3.2 CWRU Dataset

**The raw CWRU files (`.mat`) used in this study are included in this repository.**

[Raw files by operating condition](https://github.com/orangecat2233/FSRB-Net/tree/main/data/CWRU/raw) · [Example files at 0 HP](https://github.com/orangecat2233/FSRB-Net/tree/main/data/CWRU/raw/0HP)

**Original source** — Case Western Reserve University, Bearing Data Center. *Download a Data File*. [CWRU bearing vibration data](https://engineering.case.edu/bearingdatacenter/download-data-file).

The CWRU dataset contains vibration signals collected from normal and faulty bearings under different motor loads. The raw signals are provided as MATLAB data files (`.mat`).

* Data format: MATLAB files (`.mat`).
* Operating conditions: four motor-load conditions, organized into separate directories (0 HP, 1 HP, 2 HP, and 3 HP).
* Fault categories represented in the filenames include normal, inner-race fault (IR), rolling-element/ball fault (B), and outer-race fault (OR), with different fault-size designations.

For example, the `0HP` directory contains the following files: data/CWRU/raw/0HP/ ├── 1-normal_0.mat ├── 2-IR007_0.mat ├── 3-B007_0.mat ├── 4-OR007@6_0.mat ├── 5-IR014_0.mat ├── 6-B014_0.mat ├── 7-OR014@6_0.mat ├── 8-IR021_0.mat ├── 9-B021_0.mat └── 10-OR021@6_0.mat

The `1HP`, `2HP`, and `3HP` directories contain the corresponding data files for the other load conditions.

## 4. Installation and Requirements

The project is implemented using Python and PyTorch.

Clone the repository and run all subsequent commands from its root directory. git clone https://github.com/orangecat2233/FSRB-Net.git cd FSRB-Net

Install the dependencies listed in `requirements.txt`. python -m pip install --upgrade pip python -m pip install -r requirements.txt

The experimental environment reported in the manuscript includes PyTorch 2.9.0 and CUDA 12.8. The exact package requirements are specified in `requirements.txt`.

## 5. Data Preparation and Image Representations

The `run_prepare.py` script is used to inspect raw datasets, preprocess vibration signals, and generate image representations.

### 5.1 Inspect the Raw Datasets

HUSTbearing: python -u run_prepare.py --dataset HUST --raw-dir ./data/HUST/raw --output-dir ./data/HUST/images/cwt --image-way cwt --scan-only

CWRU: python -u run_prepare.py --dataset CWRU --raw-dir ./data/CWRU/raw --output-dir ./data/CWRU/images/cwt --image-way cwt --scan-only

### 5.2 Generate CWT Images

    python -u run_prepare.py --dataset HUST --raw-dir ./data/HUST/raw --output-dir ./data/HUST/images/cwt --image-way cwt --skip-existing
    
    python -u run_prepare.py --dataset CWRU --raw-dir ./data/CWRU/raw --output-dir ./data/CWRU/images/cwt --image-way cwt --skip-existing

### 5.3 Image Representations Evaluated in the Study

Seven image representations are compared:

1. Continuous Wavelet Transform (CWT)
2. Short-Time Fourier Transform (STFT)
3. Chirplet Transform
4. Recurrence Plot (RP)
5. Wavelet Synchrosqueezed Transform (WSST)
6. Gramian Angular Difference Field (GADF)
7. Multi-Scale Spectral Image (MSSI)

For other representations, set `--image-way` and `--output-dir` to the corresponding method and directory.

Available representation names include: cwt stft chirplet rp wsst gadf mssi

For additional options: python run_prepare.py --help

## 6. Model Training

The `run_train.py` script provides the training interface for bearing fault diagnosis and domain adaptation.

The main training settings reported in the manuscript are:

| Setting | Value |
| --- | --- |
| Input image size | 128 × 128 |
| Batch size | 40  |
| Training epochs | 30  |
| Optimizer | Adam |
| Initial learning rate | 1 × 10⁻⁴ |
| Weight decay | 1 × 10⁻⁵ |
| Domain adaptation | DANN |
| Independent experimental runs | 3   |

### 6.1 HUSTbearing

    python -u run_train.py --dataset HUST --experiment custom --model fsrb_net --da dann --data-dir ./data/HUST/images/cwt --image-way cwt --output-dir ./outputs --seed 0 --epochs 30 --batch-size 40 --num-workers 4

### 6.2 CWRU

    python -u run_train.py --dataset CWRU --experiment custom --model fsrb_net --da dann --data-dir ./data/CWRU/images/cwt --image-way cwt --output-dir ./outputs --seed 0 --epochs 30 --batch-size 40 --num-workers 4

Each configuration was run independently three times.

For other image representations, change `--data-dir` and `--image-way` to the corresponding image directory and representation name.

For additional training options: python run_train.py --help

## 7. Evaluation and Performance Metrics

Evaluation is performed automatically after training each transfer task. Checkpoints, task-level metrics, and experiment summaries are saved under the specified output directory.

The diagnostic performance metrics include:

* Accuracy (ACC)
* Precision
* Recall
* F1-score
* Area Under the ROC Curve (AUC)

Model complexity is assessed using:

* Number of trainable parameters (Params)
* Floating-point operations (FLOPs)
* Model size

The experimental evaluation includes:

1. Comparison of seven image representations.
2. Comparison of domain-adaptation strategies.
3. Ablation studies of the proposed network components.
4. Comparison with representative CNN and lightweight architectures.
5. Cross-condition transfer evaluation on HUSTbearing and CWRU.

### Evaluation Protocol

The study uses transductive unsupervised domain adaptation. Training uses labeled source samples and unlabeled target samples. Evaluation uses the labels of those same target samples.

## 8. License and Contributions

The authors retain copyright. The code is for academic research and teaching only. Commercial use, redistribution, relicensing, sale, or integration into commercial products or services requires prior written permission from the authors.

Each dataset is subject to its provider’s terms of use.

Report issues via [GitHub Issues](https://github.com/orangecat2233/FSRB-Net/issues) and submit code changes via pull requests.
