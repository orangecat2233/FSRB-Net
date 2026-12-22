# FSRB-Net: A Lightweight Fourier Spectral Residual Network for Cross-Condition Bearing Fault Diagnosis

## 1. Description

FSRB-Net classifies bearing faults across operating conditions. It converts vibration windows into continuous wavelet transform (CWT) images and uses a domain-adversarial neural network (DANN) to adapt a classifier trained on a labeled source condition to an unlabeled target condition.

[Source code and raw data](https://github.com/orangecat2233/FSRB-Net) · [Run the experiments](#5-usage-instructions) · [Evaluation protocol](#6-methodology)

## 2. Dataset Information

The repository includes the raw records used in the experiments. Cloning it provides both datasets. The preparation script generates the images locally.

### 2.1 HUSTbearing

**The raw HUSTbearing files (`.xls`) used in this study are included in this repository.**

[Raw files by operating condition](https://github.com/orangecat2233/FSRB-Net/tree/main/data/HUST/raw) · [Example files at 65 Hz](https://github.com/orangecat2233/FSRB-Net/tree/main/data/HUST/raw/65Hz)

**Original source** — [HUSTbearing](https://github.com/CHAOZHAO-1/HUSTbearing-dataset)

The study uses 65, 70, 75 and 80 Hz. Each condition has nine classes. These comprise healthy bearings and two severity levels for each of four faults (inner race, outer race, rolling element and combined inner and outer races).

For example, the `65Hz` directory contains the following files:

    data/HUST/raw/65Hz/
    ├── 0.5X_B_65Hz.xls
    ├── 0.5X_C_65Hz.xls
    ├── 0.5X_I_65Hz.xls
    ├── 0.5X_O_65Hz.xls
    ├── B_65Hz.xls
    ├── C_65Hz.xls
    ├── H_65Hz.xls
    ├── I_65Hz.xls
    └── O_65Hz.xls

### 2.2 CWRU

**The raw CWRU files (`.mat`) used in this study are included in this repository.**

[Raw files by operating condition](https://github.com/orangecat2233/FSRB-Net/tree/main/data/CWRU/raw) · [Example files at 0 HP](https://github.com/orangecat2233/FSRB-Net/tree/main/data/CWRU/raw/0HP)

**Original source** — Case Western Reserve University, Bearing Data Center. *Download a Data File*. [CWRU bearing vibration data](https://engineering.case.edu/bearingdatacenter/download-data-file).

The study uses drive-end signals at 0, 1, 2 and 3 HP. The ten classes comprise healthy bearings and three fault locations (inner race, rolling element and outer race), each with defect diameters of 0.007, 0.014 and 0.021 inches.

For example, the `0HP` directory contains the following files:

    data/CWRU/raw/0HP/
    ├── 1-normal_0.mat
    ├── 2-IR007_0.mat
    ├── 3-B007_0.mat
    ├── 4-OR007@6_0.mat
    ├── 5-IR014_0.mat
    ├── 6-B014_0.mat
    ├── 7-OR014@6_0.mat
    ├── 8-IR021_0.mat
    ├── 9-B021_0.mat
    └── 10-OR021@6_0.mat

The `1HP`, `2HP`, and `3HP` directories contain the corresponding data files for the other load conditions.

## 3. Code Information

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

| Entry point | Input | Function and output |
| --- | --- | --- |
| `run_prepare.py` | Condition folders under `data/<dataset>/raw/` | Scans the raw records or converts signal windows to images in `--output-dir`. |
| `run_train.py` | Image directory, model and adaptation settings | Trains on transfer tasks, evaluates each task and writes checkpoints, metrics and summaries. |
| `run_evaluate.py` | Trained checkpoint and evaluation data | Evaluates an existing model independently of training. |
| `run_complexity.py` | Model and input dimensions | Measures the computational cost of the network. |

## 4. Requirements

The experiments ran on Linux with an Intel Core i7-14700, an NVIDIA GeForce RTX 5060 Ti (16 GB), PyTorch 2.9.0 and CUDA 12.8. The Python dependencies are listed in [requirements.txt](https://github.com/orangecat2233/FSRB-Net/blob/main/requirements.txt).

## 5. Usage Instructions

### 5.1 Install the project

Run the following commands in a terminal. Run all subsequent commands from the repository root.

```bash
git clone https://github.com/orangecat2233/FSRB-Net.git
cd FSRB-Net
python -m pip install -r requirements.txt
```

### 5.2 HUSTbearing

The first command scans the Excel files. The second generates CWT images. The third reads those images and trains FSRB-Net with DANN.

```bash
python -u run_prepare.py --dataset HUST --raw-dir ./data/HUST/raw --output-dir ./data/HUST/images/cwt --image-way cwt --scan-only
python -u run_prepare.py --dataset HUST --raw-dir ./data/HUST/raw --output-dir ./data/HUST/images/cwt --image-way cwt --skip-existing
python -u run_train.py --dataset HUST --experiment custom --model fsrb_net --da dann --data-dir ./data/HUST/images/cwt --image-way cwt --output-dir ./outputs/HUST/run1 --seed 0 --epochs 30 --batch-size 40 --num-workers 4
```

### 5.3 CWRU

Use the same workflow with the MATLAB records and the CWRU image directory.

```bash
python -u run_prepare.py --dataset CWRU --raw-dir ./data/CWRU/raw --output-dir ./data/CWRU/images/cwt --image-way cwt --scan-only
python -u run_prepare.py --dataset CWRU --raw-dir ./data/CWRU/raw --output-dir ./data/CWRU/images/cwt --image-way cwt --skip-existing
python -u run_train.py --dataset CWRU --experiment custom --model fsrb_net --da dann --data-dir ./data/CWRU/images/cwt --image-way cwt --output-dir ./outputs/CWRU/run1 --seed 0 --epochs 30 --batch-size 40 --num-workers 4
```

### 5.4 Training outputs and evaluation

Each training command illustrates one run. The script evaluates each task automatically. The example output directories are `outputs/HUST/run1/` and `outputs/CWRU/run1/`. Each contains the corresponding checkpoints, task-level metrics and summary results.

For the three independent runs, repeat the training step with a different `--seed` and `--output-dir` for each run. Reuse the generated images. Section 6 describes how to aggregate the task metrics.

For the command-line options of each script, including standalone evaluation and complexity analysis, run:

```bash
python run_prepare.py --help
python run_train.py --help
python run_evaluate.py --help
python run_complexity.py --help
```

### 5.5 Comparative experiments

| Experiment | Dataset | Configuration |
| --- | --- | --- |
| Image representation | HUSTbearing | Keep FSRB-Net and DANN fixed. Use `cwt`, `stft`, `chirplet`, `rp`, `wsst`, `gadf` or `mssi`. |
| Adaptation | HUSTbearing | Compare source-only training, MMD, CORAL, MK-MMD, JMMD, DACL and DANN with CWT and FSRB-Net. |
| Ablation | HUSTbearing | A1 disables adaptation. A2 replaces FSRB with standard convolutions. A3 removes FourierSR. A4 replaces FourierSR with a standard convolution. A5 removes CoordAtt. A6 uses the complete model. |
| Backbone | Both | Compare FSRB-Net with ResNet18, MobileNetV3-Small, EfficientNet-B0, FasterNet-T0, TinyViT-5M, MobileViT-XXS, RepViT-M1.1 and SwiftFormer-XS using DANN. |

For example, generate STFT images and train on them with the following commands. The preparation output directory becomes the training input directory.

```bash
python -u run_prepare.py --dataset HUST --raw-dir ./data/HUST/raw --output-dir ./data/HUST/images/stft --image-way stft --skip-existing
python -u run_train.py --dataset HUST --experiment custom --model fsrb_net --da dann --data-dir ./data/HUST/images/stft --image-way stft --output-dir ./outputs/HUST/stft/run1 --seed 0 --epochs 30 --batch-size 40 --num-workers 4
```

## 6. Methodology

### 6.1 Signal processing and data partitioning

| Quantity | HUSTbearing | CWRU |
| --- | ---: | ---: |
| Sampling rate | 25.6 kHz | 12 kHz |
| Samples retained from the start of each record | 204,800 | 102,400 |
| Samples per non-overlapping window | 1,024 | 512 |
| Windows per class and condition | 200 | 200 |
| Labeled source training windows per task | 1,440 | 1,600 |
| Source test windows per task | 360 | 400 |
| Target windows per task | 360 | 400 |

Split each retained signal chronologically before segmentation. Reserve the first 20% of the source signal for testing and use the remaining 80% for training. Use the final 20% of the target signal for adaptation and evaluation. For the CWT experiments, transform each window into a three-channel time–frequency image resized to 128 × 128 pixels.

### 6.2 Transfer tasks

Each ordered pair denotes source → target. Task identifiers match the manuscript.

| Task | HUSTbearing (Hz) | CWRU (HP) |
| --- | --- | --- |
| T1 | 65 → 70 | 0 → 1 |
| T2 | 65 → 75 | 0 → 2 |
| T3 | 65 → 80 | 0 → 3 |
| T4 | 70 → 65 | 1 → 0 |
| T5 | 70 → 75 | 1 → 2 |
| T6 | 70 → 80 | 1 → 3 |
| T7 | 75 → 65 | 2 → 0 |
| T8 | 75 → 70 | 2 → 1 |
| T9 | 75 → 80 | 2 → 3 |
| T10 | 80 → 65 | 3 → 0 |
| T11 | 80 → 70 | 3 → 1 |
| T12 | 80 → 75 | 3 → 2 |

### 6.3 Model and optimization

FSRB-A and FSRB-B extract spectral residual features. FourierSR enhances frequency-domain features, and coordinate attention (CoordAtt) recalibrates features along the two spatial axes. The classification loss uses source labels. DANN uses domain labels and gradient reversal to reduce the discrepancy between source and target features.

Train for 30 epochs with Adam, a batch size of 40 and weight decay of 1 × 10⁻⁵. Cosine annealing reduces the learning rate from 1 × 10⁻⁴ to 1 × 10⁻⁶.

### 6.4 Evaluation and reporting

The study uses transductive unsupervised domain adaptation. The same target windows used without class labels during adaptation are scored after training. Target class labels are used only for evaluation.

Target accuracy is the percentage of correctly classified target windows. For each task, report the mean and standard deviation over three runs. For the overall result, first average the 12 task accuracies within each run, then calculate the mean and standard deviation of the three run averages.

For complexity comparisons, report trainable parameters, FLOPs for one forward pass on a 3 × 128 × 128 input, and the size of the saved model weights in MB.

## 7. Citations

1. Zhao, C., Zio, E., & Shen, W. (2024). Domain generalization for cross-domain fault diagnosis: An application-oriented perspective and a benchmark study. *Reliability Engineering & System Safety*, 245, 109964. [DOI](https://doi.org/10.1016/j.ress.2024.109964) · [HUSTbearing dataset](https://github.com/CHAOZHAO-1/HUSTbearing-dataset)
2. Smith, W. A., & Randall, R. B. (2015). Rolling element bearing diagnostics using the Case Western Reserve University data: A benchmark study. *Mechanical Systems and Signal Processing*, 64–65, 100–131. [DOI](https://doi.org/10.1016/j.ymssp.2015.04.021) · [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter/download-data-file)

## 8. License and Contribution Guidelines

The authors retain copyright. The code is for academic research and teaching only. Commercial use, redistribution, relicensing, sale, or integration into commercial products or services requires prior written permission from the authors.

Each dataset is subject to its provider’s terms of use.

Report issues via [GitHub Issues](https://github.com/orangecat2233/FSRB-Net/issues) and submit code changes via pull requests.
