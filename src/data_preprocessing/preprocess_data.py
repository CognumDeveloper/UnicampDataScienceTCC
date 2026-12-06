import logging

import os
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.io import loadmat

from config.load_params import load_params

logger = logging.getLogger("src.data_preprocessing.preprocess_data")

params_load_data = load_params("load_data")
params_build_data = load_params("build_data")
params_preprocess_data = load_params("preprocess_data")

def load_signal(filepath, sensor):
    
    # Reads the .mat file and finds the variable by its suffix (sensor)
    m = loadmat(filepath)
    key = next(k for k in m if k.endswith(sensor))
    return m[key].ravel()

def make_windows(x, size, overlap):

    # Returns the windows (n, size) and the initial sample for each one
    step = int(size * (1 - overlap))
    starts = np.arange(0, len(x) - size + 1, step)
    w = np.stack([x[s:s + size] for s in starts])
    return w, starts

def build_dataset(meta_files):
    
    matlab_directory = params_load_data["dataset_directory"]
    
    sensor = params_build_data["sensor"]
    window_size = params_build_data["size"]
    window_overlap = params_build_data["overlap"]

    X_parts, meta_parts = [], []
    for _, r in meta_files.iterrows():
        x = load_signal(filepath=f"{matlab_directory}/{r.file_id}.mat",sensor=sensor)
        w, starts = make_windows(x=x, size=window_size, overlap=window_overlap)

        m = pd.DataFrame({
            "file_id": r.file_id,
            "label": r.fault_type,        
            "fault_size_in": r.fault_size_in,
            "load_hp": r.load_hp,
            "rpm": r.rpm,
            "fs": r.fs,
            "or_position": r.or_position,      
            "bearing_id": r.bearing_id,        # rolamento físico (usado no split E4)
            "window_idx": np.arange(len(w)),   # 0, 1, 2, ... dentro do arquivo
            "start_sample": starts,            # posição da janela no sinal original
        })
        X_parts.append(w.astype(np.float32))
        meta_parts.append(m)

    X = np.concatenate(X_parts)
    meta = pd.concat(meta_parts, ignore_index=True)
    assert len(X) == len(meta)
    return X, meta

def split_by_file(meta, test_size, seed):

    """
    Separa ARQUIVOS inteiros entre treino e teste, em cada classe.
    Todas as janelas de um arquivo ficam do mesmo lado.
    """

    rng = np.random.default_rng(seed)
    test_files = []
    for _, g in meta.groupby("label"):
        files = np.asarray(g["file_id"].unique(), dtype=object).copy()
        rng.shuffle(files)
        n_test = max(1, int(round(len(files) * test_size)))
        test_files += list(files[:n_test])

    is_test = meta["file_id"].isin(test_files).to_numpy()
    return np.where(~is_test)[0], np.where(is_test)[0]

def split_by_load(meta, train_loads=(0, 1, 2), test_loads=(3,)):

    """
    Treina em algumas cargas e testa em outra (teste de generalização).
    """
    
    idx_train = np.where(meta["load_hp"].isin(train_loads))[0]
    idx_test = np.where(meta["load_hp"].isin(test_loads))[0]
    return idx_train, idx_test

def check_no_leak(meta, idx_train, idx_test):
    
    ftr = set(meta.loc[idx_train, "file_id"])
    fte = set(meta.loc[idx_test, "file_id"])
    inter = ftr & fte
    
    if inter:
        msg = f"Leakage: files in training and testing: {inter}"
        logger.error(msg)
        raise AssertionError(msg)

    logger.info(
        f"Leak-proof | workout: {len(idx_train)} windows, "
        f"{len(ftr)} files | test: {len(idx_test)} windows, {len(fte)} files"
    )

def main() -> None:

    logger.info("Starting dataset preprocessing")
    
    # Load data

    metadata_directory = params_load_data["metadata_directory"]
    metadata_file = params_load_data["metadata_file"]
    metadata_filepath = os.path.join(metadata_directory, metadata_file)
    
    frequency = params_build_data["frequency"]
    
    meta_files = pd.read_csv(metadata_filepath)
    meta_files = meta_files[meta_files.fs == frequency]

    # Build dataset

    X, meta = build_dataset(meta_files)
    logger.info(f"X: {X.shape} | windows by class:\n{meta['label'].value_counts()}")
    logger.info(meta["label"].value_counts())

    # Split

    seed = params_preprocess_data["seed"]
    test_size = params_preprocess_data["test_size"]
    
    idx_train, idx_test = split_by_file(meta, test_size=test_size, seed=seed)
    # idx_train, idx_test = split_by_load(meta, train_loads=(0, 1, 2), test_loads=(3,))

    check_no_leak(meta, idx_train, idx_test)

    # Normalization
    # Statistics based only on the training set 
    # (prevents information leakage from the test set)

    mu, sigma = X[idx_train].mean(), X[idx_train].std()
    X_norm = (X - mu) / sigma

    # Save preprocessed files
    # X.npy          -> (N_total, SIZE)  janelas brutas
    # X_norm.npy     -> (N_total, SIZE)  janelas normalizadas ???????
    # meta.parquet   -> (N_total, k)     metadados alinhados linha a linha com X
    # idx_train.npy / idx_test.npy       índices do split

    preprocess_directory = Path(params_preprocess_data["preprocess_directory"])
    preprocess_directory.mkdir(parents=True, exist_ok=True)

    np.save(preprocess_directory / "X.npy", X)
    np.save(preprocess_directory / "X_norm.npy", X_norm)
    meta.to_parquet(preprocess_directory / "meta.parquet")
    np.save(preprocess_directory / "idx_train.npy", idx_train)
    np.save(preprocess_directory / "idx_test.npy", idx_test)

    logger.info("Dataset preprocessing completed!")

if __name__ == "__main__":
    main()