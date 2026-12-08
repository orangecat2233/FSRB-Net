# FSRB-Net: A Lightweight Fourier Spectral Residual Network for Cross-Condition Bearing Fault Diagnosis

## 1. Overview

FSRB-Net is a lightweight deep-learning framework for cross-condition bearing fault diagnosis. It combines frequency-oriented feature extraction, spectral feature enhancement, coordinate attention, and domain-adversarial learning.

The repository provides the implementation and scripts for data preparation, image-representation generation, model training, evaluation, and model-complexity analysis.

The main components are:

- **FSRB-A and FSRB-B:** Complementary spectral-residual feature extraction blocks.
- **FourierSR:** Fourier-based spectral feature enhancement.
- **CoordAtt:** Coordinate attention for direction-aware feature recalibration.
- **DANN:** Domain-adversarial learning for unsupervised cross-condition adaptation.

## 2. Repository Contents

```text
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
```

## 3. Datasets

This study uses the HUSTbearing and Case Western Reserve University (CWRU) bearing datasets.

### 3.1 HUSTbearing

The HUSTbearing dataset contains bearing vibration signals collected under different operating conditions and health states.

- Original data format: Excel files (`.xls`/`.xlsx`).
- Sampling frequency: 25.6 kHz.
- Dataset description: Nine health states and eleven operating conditions.

The original data used in the experiments are organized under:

```text
data/HUST/raw/
```

### 3.2 CWRU

The CWRU bearing dataset contains vibration signals collected under different loads and bearing health conditions.

- Original data format: MATLAB files (`.mat`).
- The dataset includes normal and faulty bearing conditions.
- The experiments cover multiple operating conditions.

The raw data used in the experiments are organized under:

```text
data/CWRU/raw/
```

For example, the 0 HP subset is available at:

https://github.com/orangecat2233/FSRB-Net/tree/main/data/CWRU/raw/0HP

## 4. Installation and Requirements

The project is implemented using Python and PyTorch.

Install the required dependencies using:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The experimental environment reported in the manuscript includes PyTorch 2.9.0 and CUDA 12.8. The exact package requirements are specified in `requirements.txt`.

A CUDA-capable GPU is recommended for model training.

## 5. Data Preparation and Image Representations

The `run_prepare.py` script is used to inspect raw datasets, preprocess vibration signals, and generate image representations.

### 5.1 Inspect the Raw Datasets

HUSTbearing:

```bash
python -u run_prepare.py --dataset HUST --raw-dir ./data/HUST/raw --output-dir ./data/HUST/images/cwt --image-way cwt --scan-only
```

CWRU:

```bash
python -u run_prepare.py --dataset CWRU --raw-dir ./data/CWRU/raw --output-dir ./data/CWRU/images/cwt --image-way cwt --scan-only
```

### 5.2 Generate CWT Images

```bash
python -u run_prepare.py --dataset HUST --raw-dir ./data/HUST/raw --output-dir ./data/HUST/images/cwt --image-way cwt --skip-existing

python -u run_prepare.py --dataset CWRU --raw-dir ./data/CWRU/raw --output-dir ./data/CWRU/images/cwt --image-way cwt --skip-existing
```

### 5.3 Image Representations Evaluated in the Study

Seven image representations are compared:

1. Continuous Wavelet Transform (CWT)
2. Short-Time Fourier Transform (STFT)
3. Chirplet Transform
4. Recurrence Plot (RP)
5. Wavelet Synchrosqueezed Transform (WSST)
6. Gramian Angular Difference Field (GADF)
7. Multi-Scale Spectral Image (MSSI)

The examples above show CWT generation. To generate another representation, specify its supported name using `--image-way` and set the corresponding output directory.

Available representation names include:

```text
cwt
stft
chirplet
rp
wsst
gadf
mssi
```

For additional options:

```bash
python run_prepare.py --help
```

## 6. Model Training

The `run_train.py` script provides the training interface for bearing fault diagnosis and domain adaptation.

The main training settings reported in the manuscript are:

| Setting | Value |
|---|---:|
| Input image size | 128 × 128 |
| Batch size | 40 |
| Training epochs | 30 |
| Optimizer | Adam |
| Initial learning rate | 1 × 10⁻⁴ |
| Weight decay | 1 × 10⁻⁵ |
| Domain adaptation | DANN |
| Independent experimental runs | 3 |

### 6.1 HUSTbearing

```bash
python -u run_train.py --dataset HUST --experiment custom --model fsrb_net --da dann --data-dir ./data/HUST/images/cwt --image-way cwt --output-dir ./outputs --seed 0 --epochs 30 --batch-size 40 --num-workers 4
```

### 6.2 CWRU

```bash
python -u run_train.py --dataset CWRU --experiment custom --model fsrb_net --da dann --data-dir ./data/CWRU/images/cwt --image-way cwt --output-dir ./outputs --seed 0 --epochs 30 --batch-size 40 --num-workers 4
```

The commands above illustrate a single training run. To reproduce the reported results, repeat each experimental configuration independently using the three random seeds adopted in the corresponding experiments.

For other image representations, change `--data-dir` and `--image-way` to the corresponding image directory and representation name.

For additional training options:

```bash
python run_train.py --help
```

## 7. Evaluation and Performance Metrics

The training and evaluation scripts provide task-level evaluation and experiment summaries.

The checkpoint evaluation interface is:

```bash
python run_evaluate.py --help
```

The diagnostic performance metrics include:

- Accuracy (ACC)
- Precision
- Recall
- F1-score
- Area Under the ROC Curve (AUC)

Model complexity is assessed using:

- Number of trainable parameters (Params)
- Floating-point operations (FLOPs)
- Model size

The experimental evaluation includes:

1. Comparison of seven image representations.
2. Comparison of domain-adaptation strategies.
3. Ablation studies of the proposed network components.
4. Comparison with representative CNN and lightweight architectures.
5. Cross-condition transfer evaluation on HUSTbearing and CWRU.

### Evaluation Protocol

The study adopts a transductive unsupervised domain-adaptation (UDA) setting. Labeled source-domain samples provide fault-class supervision, while unlabeled target-domain samples are used for domain adaptation. The same target-domain subset is subsequently evaluated using its labels. Target-domain labels are reserved for evaluation and are not used as training supervision.

## 8. Reproducibility

To reproduce the experiments:

1. Obtain the repository and install the required dependencies.
2. Prepare the HUSTbearing Excel files and CWRU MAT files in their corresponding raw-data directories.
3. Inspect the raw datasets using the data preparation script.
4. Generate the required image representations.
5. Train the specified models and domain-adaptation configurations using the experimental settings.
6. Repeat each experimental configuration using its three independent random seeds.
7. Evaluate the trained checkpoints and aggregate the task-level results.

## 9. License

This code is provided for academic research and educational purposes only. Commercial use requires prior written permission from the authors.

Copyright remains with the authors. Redistribution, relicensing, sale, or incorporation into commercial products or services requires prior written authorization.
