import logging

import hashlib 
import json

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.io import loadmat
from scipy.signal import resample_poly

from src.components.splits import audit_split, split_by_window, split_by_file, split_by_load, split_by_bearing

from src.tools.load_params import load_params

logger = logging.getLogger("src.core.preprocess_data")

params = load_params("general")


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
    
    matlab_directory = params["infra"]["raw_directory"]
    
    sensor = params["build_data"]["sensor"]
    window_size = params["build_data"]["size"]
    window_overlap = params["build_data"]["overlap"]

    X_parts, meta_parts = [], []
    for _, r in meta_files.iterrows():
        x = load_signal(filepath=f"{matlab_directory}/{r.file_id}.mat",sensor=sensor)

        logger.info(f"{r.file_id}: {len(x)} samples @ {r.fs_original} Hz = {len(x)/r.fs_original:.1f} s")

        factor = int(r.fs_original // r.fs)
        if factor > 1:
            x = resample_poly(x, up=1, down=factor)   # 48 kHz -> 12 kHz, with FIR anti-aliasing filter

        w, starts = make_windows(x=x, size=window_size, overlap=window_overlap)

        m = pd.DataFrame({
            "file_id": r.file_id,
            "label": r.fault_type,        
            "fault_size_in": r.fault_size_in,
            "load_hp": r.load_hp,
            "rpm": r.rpm,
            "fs": r.fs,
            "or_position": r.or_position,      
            "bearing_id": r.bearing_id,        # physical rolling (used in split E4)
            "window_idx": np.arange(len(w)),   # 0, 1, 2, ... inside the file
            "start_sample": starts,            # window position for the original signal
        })
        X_parts.append(w.astype(np.float32))
        meta_parts.append(m)

    X = np.concatenate(X_parts)
    meta = pd.concat(meta_parts, ignore_index=True)
    return X, meta


def main() -> None:

    logger.info("Starting dataset preprocessing")

    preprocess_directory = Path(params["infra"]["preprocess_directory"])

    metrics_directory = Path(params["infra"]["metrics_directory"])
    metrics_directory.mkdir(parents=True, exist_ok=True)
    
    if preprocess_directory.exists():
        shutil.rmtree(preprocess_directory)

    preprocess_directory.mkdir(parents=True)
    
    audit_summary = []

    # Load data

    frequency = params["build_data"]["frequency"]
    
    meta_files = pd.read_csv(Path(params["infra"]["raw_directory"]) / "cwru_metadata.csv")
    meta_files = meta_files[meta_files.fs % frequency == 0]

    # Build dataset

    logger.info("Starting build dataset")

    X, meta = build_dataset(meta_files=meta_files)

    audit_summary.append(
        f"X (shape): {X.shape} \n\nWindows by class:\n{meta['label'].value_counts()}"        
    )

    np.save(preprocess_directory / "X.npy", X)
    meta.to_parquet(preprocess_directory / "meta.parquet")

    """
    Splits

    E1 Random by window, stratified by class
       Windows from the same file (and the same bearing) are assigned to both training
       and testing sets
       
       Negative control: expected to cause information leakage and inflate accuracy

    E2 By file
       Entire files are assigned to the test set, sampled within each class
       All windows from a single file remain on the same side (training or testing)
       Measures the performance drop when no windows in the test set originate from 
       a previously seen file

    E3 By load
       Training on 0, 1, and 2 HP; testing on 3 HP
       Generalization across loads, while still using the same physical bearings

    E4 By bearing
       Distinct bearing_id values ​​for training and testing sets
       (covering fault type, size, position, and location)
       Generalization to a previously unseen bearing

       The "Normal" class has only one bearing_id, so it cannot be separated by bearing.

       normal_policy:

           "exclude": removes the "Normal" class from both training and testing 
                      (includes only fault classes)
       
           "by_file": retains the "Normal" class and separates it by FILE (note: this approach 
                      still results in leakage between training and testing sets)

           Test both hypotheses and demonstrate the unexpected leakage 
           that occurs when normal_policy = "by_file"
    """
    
    logger.info("Starting splits")

    seeds = params["preprocess_data"]["seeds"]
    test_size = params["preprocess_data"]["test_size"]
    window_size = params["build_data"]["size"]

    audit_rows = []
    test_hashes = {}    # (scheme, test hash) -> seed, to detect repeated partitions
    norm_rows = []

    for seed in seeds:

        logger.info(f"Splits and audit (seed={seed})")

        splits = {
            "E1": split_by_window(meta=meta, test_size=test_size, seed=seed),
            "E2": split_by_file(meta=meta, test_size=test_size, seed=seed),
            "E3": split_by_load(meta=meta, train_loads=(0, 1, 2), test_loads=(3,)),   # deterministic
            "E4": split_by_bearing(meta=meta, test_size=test_size, seed=seed, normal_policy="exclude"),

            # Only to demonstrate the leakage (not saved, not used to train)
            "E4_byFile": split_by_bearing(meta=meta, test_size=test_size, seed=seed, normal_policy="by_file")
        }

        # Audit
        for scheme, (idx_train, idx_test) in splits.items():

            res_csv, res_txt = audit_split(meta=meta, idx_train=idx_train, idx_test=idx_test,
                                            size=window_size, scheme=scheme, seed=seed)

            audit_summary.append(res_txt)

            audit_rows.append({"scheme": scheme, "seed": seed, "n_train": len(idx_train), 
                               "n_test": len(idx_test), **res_csv})

        # Normalization (train-only statistics) and save
        norm = {}
        for scheme, (idx_train, idx_test) in splits.items():

            if scheme == "E4_byFile":
                continue
            
            seed_directory = preprocess_directory / scheme / f"seed_{seed}"
            seed_directory.mkdir(parents=True, exist_ok=True)

            norm = {"scheme": scheme, 
                    "seed": seed,
                    "mu": float(X[idx_train].mean(dtype=np.float64)),
                    "sigma": float(X[idx_train].std(dtype=np.float64))}
            (seed_directory / "norm.json").write_text(json.dumps(norm, indent=1))

            norm_rows.append(norm)

            np.save(seed_directory / "idx_train.npy", idx_train)
            np.save(seed_directory / "idx_test.npy", idx_test)

            h = hashlib.sha1(np.ascontiguousarray(idx_test)).hexdigest()[:12]
            if scheme != "E3" and (scheme, h) in test_hashes:
                logger.warning(f"{scheme}: seeds {test_hashes[(scheme, h)]} and {seed} produced the same test set")
            test_hashes[(scheme, h)] = seed

    # Summary of normalization
    (metrics_directory / "normalizations_summary.json").write_text(json.dumps(norm_rows, indent=1))

    # Table with leakage per scheme/seed (mean ± std computed)
    pd.DataFrame(audit_rows).to_csv(metrics_directory / "audit_splits_summary.csv", index=False)

    # Summary of audit_split
    final_text = "".join(audit_summary)
    if final_text.strip():
        filepath = metrics_directory / "audit_splits_summary.txt"
        with open(filepath, "w", encoding="utf-8") as file:
            file.write(final_text)

    logger.info("Dataset preprocessing completed!")


if __name__ == "__main__":
    main()