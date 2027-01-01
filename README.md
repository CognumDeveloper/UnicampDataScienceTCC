# FAULT DETECTION

Explore Machine Learning (M1) and Deep Learning (M2) for faults detection using the dataset CWRU BEARINGS

## Project Structure

```
/fault_detection
├── artifacts/                    # Production packages
├── config/                       # Configuration folder
|   └── params.yaml               # Parameters
├── data/                         # Input data
│   ├── preprocessed/             # Dataset with windowing, normalization and splits
│   ├── processed/                # Feature-engineered data
│   └── raw/                      # Raw dataset and metadata
├── logs/                         # Application logs
├── metrics/                      # Metrics of the whole pipeline (tables, reports and graphics)
├── experiments/                  # Predictions and training records (used by evaluate_models)
├── src/                          # Source code modules
│   ├── core/                     # Main scripts
│   │   ├── load_data.py          # Dataset loading and preparation
│   │   ├── preprocess_data.py    # Data windowing, normalization and splits
│   │   ├── engineer_features.py  # Attribute engineering step for M1 (Random Forest) and M2 (1D-CNN WDCNN-style), from the SAME source
│   │   ├── train_models.py       # Training of M1 (Random Forest + features) and M2 (1D-CNN on the raw signal) in E1-E4
│   │   └── evaluate_models.py    # Evaluation of the trained models: metrics, confusion matrices, comparisons and figures
│   ├── components/               # Components for modeling
│   │   ├── features.py           # M1 (Random Forest) extraction of classic features by window (time domain + energy per FFT band)
│   │   ├── models.py             # Definition and training of M1 (Random Forest) and M2 (1D-CNN WDCNN-style)
│   │   ├── metrics.py            # Definition of metrics: accuracy, macro F1, macro AUROC (one vs all), and confusion matrix
│   │   └── splits.py             # E1-E4 partitions (by seed), internal validation within the scheme unit, training balancing, and leakage auditing
│   └── tools/                    # Support tools
│       └── load_params.py        # Parameters read
├── .dockerignore                 # Docker ignore rules
├── .gitignore                    # Git ignore rules
├── Dockerfile                    # Docker build instructions
├── docker-compose.yml            # Docker compose
├── pyproject.toml                # Python dependencies and project metadata
└── README.md                     # Project documentation
```

## Features

- **Data Pipeline**: Complete ETL pipeline from raw data to model-ready features
- **Machine Learning**: Scikit-learn model with configurable architecture
- **Neural Network**: TensorFlow/Keras deep learning model with configurable architecture
- **Artifact Management**: Self-contained production packages (trained model + `model_card.json` with the preprocessing needed for inference)
- **Evaluation Metrics**: Comprehensive model performance analysis

## Dependencies

The project requires Python 3.12+ and the packages informed in `pyproject.toml`.

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd fault_detection
```

2. Install dependencies:
```bash
pip install -e .
```

## Configuration

All parameters settings are configured in `config/params.yaml`.

## Model Architecture

M1 (Machine Learning - Random Forest) and M2 (Deep Learning - 1D-CNN WDCNN-style)

## Where each file is saved

Each folder has one purpose. A script only writes to the folders listed for it. `data/*`, `artifacts` and `experiments` are recreated on every run of the step that writes them; `metrics` is shared by all steps and is not cleaned, so a file from a previous run can remain there.

| Folder              | Purpose                                                                                                     | Written by          |
|---------------------|-------------------------------------------------------------------------------------------------------------|---------------------|
| `data/raw`          | Original `.mat` files and `cwru_metadata.csv`                                                               | `load_data`         |
| `data/preprocessed` | Windows (`X.npy`, `meta.parquet`) and, per scheme and seed, `idx_train.npy`, `idx_test.npy` and `norm.json` | `preprocess_data`   |
| `data/processed`    | Per scheme and seed: `split.npz`, `m1_features.npz`, `m2_inputs.npz`, `manifest.json`                       | `engineer_features` |
| `artifacts`         | Production packages (see below)                                                                             | `train_models`      |
| `experiments`       | Per-run records used only by the evaluation (see below)                                                     | `train_models`      |
| `metrics`           | Reports, tables and figures of the whole pipeline (see below)                                               | all steps           |
| `logs`              | Application logs                                                                                            | -                   |

The folders `data`, `artifacts`, `experiments`, `metrics` and `logs` are not versioned (`.gitignore`).

## Artifacts

`artifacts/<scheme>/seed_<seed>/<model>/` holds a self-contained package per trained model. It contains only what is needed to run the model in production:

- `M1.joblib` (Random Forest) or `M2.keras` (1D-CNN): the trained model.
- `model_card.json`: everything needed to reproduce the inference:
  - `classes`: class names, in the same order as the model output columns;
  - `preprocessing`: sensor, sampling frequency, window size and the normalization (`mu`, `sigma`) computed on the training pool;
  - `features` (M1): number of FFT bands and feature names, or `input_shape` (M2);
  - `hyperparameters`: parameters used in the training;
  - `lineage`: hashes of the fit, validation and test partitions and their sizes;
  - `versions`: Python, numpy, scikit-learn and TensorFlow versions (the `.joblib` file only loads with a compatible scikit-learn).

Inference: split the signal into windows of `window_size` samples, normalize with `(x - mu) / sigma`, extract the features with `n_bands` (M1) or use the normalized window directly (M2), and apply the model. None of the 40 packages (4 schemes x 5 seeds x 2 models) is a production candidate by itself: the choice of which one to promote is made after the evaluation.

## Experiments

`experiments/<scheme>/seed_<seed>/<model>/` holds what only the evaluation needs:

- `predictions.npz`: test window indices, true labels, predicted probabilities and class names.
- `training.json`: training record (partition sizes, time, classes, and, in `info`, the M2 training history or the M1 feature importances).

## Metrics

Tables, reports and figures are saved to `metrics/`.

Generated by `preprocess_data`:
- `audit_splits_summary.csv` and `audit_splits_summary.txt`: leakage audit per scheme and seed.
- `normalizations_summary.json`: normalization (`mu`, `sigma`) per scheme and seed.

Generated by `engineer_features`:
- `features_summary.csv`: mean and standard deviation of each feature, per class.
- `features_manifests.json`: sizes and hashes of the partitions.

Generated by `train_models`:
- `train_summary.csv`: status, time and partition sizes of each run.

Generated by `evaluate_models`:
- `runs.csv`: accuracy, macro F1 and macro AUROC of each run.
- `summary.csv` and `summary_table.csv`: mean and standard deviation across seeds, per scheme and model (the second, formatted as `mean ± std` with the leakage beside it).
- `per_class.csv` and `confusion/`: per-class metrics and confusion matrices (sum over seeds and normalized).
- `degradation.csv`: drop in performance relative to E1, and M2 - M1 differences.
- `model_comparison.csv`: M2 versus M1 per scheme (paired t-test across seeds).
- `training_diagnostics.csv` and `m1_feature_importance.csv`: training diagnostics and Random Forest feature importances.
- `performance_by_scheme.png`, `confusion_matrices.png`, `learning_curves_m2.png` and `m1_feature_importance.png`: figures.
- `evaluation_summary.txt`: readable summary, with warnings about missing or inconsistent runs.

## Usage

### Training and evaluate the Models

Run the complete ML pipeline (for proper logging to the terminal, run as modules with `python -m`):

```bash
# 1. Dataset loading and preparation
python -m src.core.load_data

# 2. Data windowing, normalization and splits
python -m src.core.preprocess_data

# 3. Attribute engineering step for M1 (Random Forest) and M2 (1D-CNN WDCNN-style), from the SAME source
python -m src.core.engineer_features

# 4. Training  M1 (Random Forest + features) and M2 (1D-CNN on the raw signal) in E1-E4
python -m src.core.train_models

# 5. Evaluate Models in E1-E4
python -m src.core.evaluate_models
```

### Docker

You can instead build and run the application using Docker:

#### Build the Docker image

```bash
docker build -t fault_detection .
```

#### Run the Docker container

```bash
docker run fault_detection
```