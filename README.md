# FAULT DETECTION

Explore Machine Learning (M1) and Deep Learning (M2) for faults detection using the dataset CWRU BEARINGS

## Project Structure

```
/fault_detection
├── artifacts/                    # Artifacts
├── config/                       # Configuration folder
|   └── load_params.py            # Load parameters
|   └── params.yaml               # Parameters
├── data/                         # Data storage
│   ├── preprocessed/             # Dataset with windowing, normalization and splits
│   ├── processed/                # Feature-engineered data
│   └── raw/                      # Raw dataset and metadata
├── logs/                         # Application logs
├── metrics/                      # Model performance metrics
├── models/                       # Trained model
├── src/                          # Source code modules
│   ├── core/                     # Main scripts
│   │   ├── load_data.py          # Dataset loading and preparation
│   │   ├── preprocess_data.py    # Data windowing, normalization and splits
│   │   ├── engineer_features.py  # Attribute engineering step for M1 (Random Forest) and M2 (1D-CNN WDCNN-style), from the SAME source
│   │   └── train_models.py       # Training and evaluation of M1 (Random Forest + features) and M2 (1D-CNN on the raw signal) in E1-E4
│   ├── components/               # Components for modeling
│   │   ├── features.py           # M1 (Random Forest) extraction of classic features by window (time domain + energy per FFT band)
│   │   ├── models.py             # Definition and training of M1 (Random Forest) and M2 (1D-CNN WDCNN-style)
│   │   ├── metrics.py            # Definition of metrics: accuracy, macro F1, macro AUROC (one vs all), and confusion matrix
│   │   └── splits.py             # E1-E4 partitions (by seed), internal validation within the scheme unit, training balancing, and leakage auditing
│   └── tools/                    # Components for modeling
│       └── load_params.py        # Parameters read
├── .dockerignore                 # Docker ignore rules
├── .gitignore                    # Git ignore rules
├── Dockerfile                    # Docker build instructions
├── docker-compose.yml            # Docker compose
├── pyproject.toml                # Python dependencies and project metadata
└── README.md                     # Project documentation
```

## Features (@@@@@@@@@@)

- **Data Pipeline**: Complete ETL pipeline from raw data to model-ready features
- **Neural Network**: TensorFlow/Keras deep learning model with configurable architecture
- **Web Interface**: Flask-based web application for making predictions
- **Artifact Management**: Serialized models and preprocessors for deployment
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

## Artifacts (@@@@@@@@@@)

The training process generates the following files:

In the `models/` directory:
- `model.keras`: Trained TensorFlow model

In the `artifacts/` directory:
- `[features]_mean_imputer.joblib`: Feature imputer for missing values
- `[features]_scaler.joblib`: Standard scaler for feature normalization
- `[target]_one_hot_encoder.joblib`: One-hot encoder for target labels

## Metrics (@@@@@@@@@@)

Model performance metrics are saved to:
- `metrics/training.json`: Training history and validation metrics
- `metrics/evaluation.json`: Test set performance and confusion matrix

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

# 4. Training and evaluation of M1 (Random Forest + features) and M2 (1D-CNN on the raw signal) in E1-E4
python -m src.core.train_models
```

### Docker

You can instead build and run the application using Docker:

#### Build the Docker image

```bash
docker build -t fault_detection .
```

#### Run the Docker container (@@@@@@@)

```bash
docker run -p 5001:5001 ml-classifier
```

The web application will be available at `http://localhost:5001`.