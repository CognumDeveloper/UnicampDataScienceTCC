import logging

import os
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.io import loadmat
from scipy.signal import resample_poly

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

def build_dataset(meta_files, frequency):
    
    matlab_directory = params_load_data["dataset_directory"]
    
    sensor = params_build_data["sensor"]
    window_size = params_build_data["size"]
    window_overlap = params_build_data["overlap"]

    X_parts, meta_parts = [], []
    for _, r in meta_files.iterrows():
        x = load_signal(filepath=f"{matlab_directory}/{r.file_id}.mat",sensor=sensor)

        logger.info(f"{r.file_id}: {len(x)} samples @ {r.fs} Hz = {len(x)/r.fs:.1f} s")

        factor = int(r.fs // frequency)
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
    assert len(X) == len(meta)
    return X, meta

def split_by_window(meta, test_size, seed):

    # (E1) Random by window

    rng = np.random.default_rng(seed)
    idx_test = []
    for _, g in meta.groupby("label"):
        idx = g.index.to_numpy().copy()
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_size)))
        idx_test += list(idx[:n_test])

    is_test = np.zeros(len(meta), dtype=bool)
    is_test[np.asarray(idx_test, dtype=int)] = True
    return np.where(~is_test)[0], np.where(is_test)[0]

def split_by_file(meta, test_size, seed):

    # (E2) Separate entire FILES into training and testing sets, for each class
        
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

    # (E3) Train using certain loads and test using a different one (generalization test)
    
    idx_train = np.where(meta["load_hp"].isin(train_loads))[0]
    idx_test = np.where(meta["load_hp"].isin(test_loads))[0]
    return idx_train, idx_test


def split_by_bearing(meta, test_size, seed, normal_policy):

    # E4: separate physical bearings between training and testing

    rng = np.random.default_rng(seed)

    test_bearings = []
    test_files = []

    # Identifies the Normal class by the label field
    is_normal = meta["label"].eq("Normal").to_numpy()

    for label, g in meta.groupby("label"):

        if label == "Normal":

            if normal_policy == "by_file":
                files = np.array(g["file_id"].unique(), dtype=object).copy()
                rng.shuffle(files)

                if len(files) >= 2:
                    n_test = min(
                        max(1, int(round(len(files) * test_size))),
                        len(files) - 1
                    )
                    test_files.extend(files[:n_test])

            # In the exclude mode, the Normal class will be removed
            continue

        # Other classes: separation by bearing_id
        bearings = np.array(
            g["bearing_id"].unique(),
            dtype=object
        )

        if len(bearings) < 2:
            raise ValueError(
                f"Class {label} has only {len(bearings)} "
                "bearing_id. Cannot split by bearing."
            )

        rng.shuffle(bearings)

        n_test = min(
            max(1, int(round(len(bearings) * test_size))),
            len(bearings) - 1
        )

        test_bearings.extend(bearings[:n_test])

    # Identifies the windows intended for testing
    is_test = (
        meta["bearing_id"].isin(test_bearings)
        | meta["file_id"].isin(test_files)
    ).to_numpy()

    if normal_policy == "exclude":
        keep = ~is_normal
        idx_train = np.where(keep & ~is_test)[0]
        idx_test = np.where(keep & is_test)[0]

    else:
        idx_train = np.where(~is_test)[0]
        idx_test = np.where(is_test)[0]

    return idx_train, idx_test

def _frac_test_seen(meta, idx_train, idx_test, key):

    """
    Fraction of test windows for which the key value also exists in the training set
    """

    seen = set(meta.loc[idx_train, key])
    shared = meta.loc[idx_test, key].isin(seen)
    return shared.mean(), len(seen & set(meta.loc[idx_test, key]))

def _frac_test_overlapping(meta, idx_train, idx_test, size):

    """
    Fraction of test windows that overlap with any training window from the same file—that is,
    they share SAMPLES from the original signal (|start_test - start_train| < size)
    """

    tr = meta.loc[idx_train, ["file_id", "start_sample"]]
    te = meta.loc[idx_test, ["file_id", "start_sample"]]
    train_starts = {f: np.sort(g["start_sample"].to_numpy()) for f, g in tr.groupby("file_id")}
    hit = np.zeros(len(te), dtype=bool)
    for i, (f, st) in enumerate(zip(te["file_id"].to_numpy(), te["start_sample"].to_numpy())):
        arr = train_starts.get(f)
        if arr is None:
            continue
        j = np.searchsorted(arr, st)
        near = []
        if j > 0:
            near.append(arr[j - 1])
        if j < len(arr):
            near.append(arr[j])
        hit[i] = any(abs(st - n) < size for n in near)

    return hit.mean()

def audit_split(meta, idx_train, idx_test, size, scheme, normal_policy=""):

    """
    scheme ("E1", "E2", "E3" and "E4"): 

    1) Compares against the expected leak-free state (EXPECTED_CLEAN)
    2) If a path that should be clean exhibits a leak, it only issues a warning 
       (it does not interrupt processing)
    3) Paths that leak by design are treated as "expected"
    4) Returns a dictionary containing the fractions, to be saved in the 
       preprocessed_summary.txt file
    """

    EXPECTED_CLEAN = {
        "E1": {"file_id": False, "load_hp": False, "bearing_id": False, "overlap": False},
        "E2": {"file_id": True,  "load_hp": False, "bearing_id": False, "overlap": True},
        "E3": {"file_id": True,  "load_hp": True,  "bearing_id": False, "overlap": True},
        "E4": {"file_id": True,  "load_hp": False, "bearing_id": True,  "overlap": True},
    }

    idx_train, idx_test = np.asarray(idx_train), np.asarray(idx_test)
    assert not (set(idx_train) & set(idx_test)), "Mesma janela em treino e teste"

    res = {}
    for key in ("file_id", "load_hp", "bearing_id"):
        res[key], _ = _frac_test_seen(meta, idx_train, idx_test, key)
    res["overlap"] = _frac_test_overlapping(meta, idx_train, idx_test, size)

    save_preprocessed_summary(
        f"\n* Split audit {scheme} {normal_policy} | train: {len(idx_train)} windows | "
        f"test: {len(idx_test)} windows"
    )

    problems = []

    for via, frac in res.items():

        status = ""

        if scheme in EXPECTED_CLEAN:

            should_be_clean = EXPECTED_CLEAN[scheme][via]

            if should_be_clean and frac > 0:
                status = "  <-- UNEXPECTED LEAK"
                problems.append(via)

            elif should_be_clean:
                status = "  OK"

            else:
                status = (
                    "  (leakage due to construction)"
                    if frac > 0
                    else "  (no sharing)"
                )

        message = f"  {via:<11}: {frac:6.1%} from the test windows{status}"

        save_preprocessed_summary(message)

    if problems:
        msg = f"\n  Warning! Leakage due to construction in {problems}"
        save_preprocessed_summary(msg)

    return res

def save_preprocessed_summary(message):

    preprocess_directory = Path(params_preprocess_data["preprocess_directory"])
    filepath = preprocess_directory / "preprocessed_summary.txt"
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with filepath.open("a", encoding="utf-8") as summary_file:
        summary_file.write(f"{message}\n")

def delete_preprocessed_summary():

    preprocess_directory = Path(params_preprocess_data["preprocess_directory"])
    filepath = preprocess_directory / "preprocessed_summary.txt"

    if filepath.exists():
        filepath.unlink()

def main() -> None:

    logger.info("Starting dataset preprocessing")

    delete_preprocessed_summary()
    
    # Load data

    metadata_directory = params_load_data["metadata_directory"]
    metadata_file = params_load_data["metadata_file"]
    metadata_filepath = os.path.join(metadata_directory, metadata_file)
    
    frequency = params_build_data["frequency"]
    
    meta_files = pd.read_csv(metadata_filepath)
    meta_files = meta_files[meta_files.fs % frequency == 0]

    # Build dataset

    logger.info("Starting build dataset")

    X, meta = build_dataset(meta_files=meta_files, frequency=frequency)

    save_preprocessed_summary(f"X (shape): {X.shape} \n\nWindows by class:\n{meta['label'].value_counts()}")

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

    seed = params_preprocess_data["seed"]
    test_size = params_preprocess_data["test_size"]
    
    e1_idx_train, e1_idx_test = split_by_window(meta=meta, test_size=test_size, seed=seed)
    e2_idx_train, e2_idx_test = split_by_file(meta=meta, test_size=test_size, seed=seed)
    e3_idx_train, e3_idx_test = split_by_load(meta=meta, train_loads=(0, 1, 2), test_loads=(3,))
    
    e4_idx_train, e4_idx_test = split_by_bearing(meta=meta, test_size=test_size, seed=seed, normal_policy="exclude")

    # For data leak demonstration purposes only
    e4_byFile_idx_train, e4_byFile_idx_test = split_by_bearing(meta=meta, test_size=test_size, seed=seed, normal_policy="by_file")

    """
    Audits ANY split (E1 to E4) and measures leakage via four channels:
    
    file_id    : test windows originating from a file that is also present in the training set
    load_hp    : test windows with a load condition that is also present in the training set
    bearing_id : test windows from a bearing that is also present in the training set
    overlap    : test windows that share signal samples with a training window 
                   from the same file (50% overlap)

    Each number represents the fraction of TEST windows affected (0% = no leakage).    
    """

    logger.info("Starting audit splits")

    window_size = params_build_data["size"]

    audit_split(meta=meta, idx_train=e1_idx_train, idx_test=e1_idx_test, size=window_size, scheme="E1")
    audit_split(meta=meta, idx_train=e2_idx_train, idx_test=e2_idx_test, size=window_size, scheme="E2")
    audit_split(meta=meta, idx_train=e3_idx_train, idx_test=e3_idx_test, size=window_size, scheme="E3")
    audit_split(meta=meta, idx_train=e4_idx_train, idx_test=e4_idx_test, size=window_size, scheme="E4", normal_policy="(exclude)")
    audit_split(meta=meta, idx_train=e4_byFile_idx_train, idx_test=e4_byFile_idx_test, size=window_size, scheme="E4", normal_policy="(by_file)")

    # Normalization and Save preprocessed files
    # Statistics based only on the training set 
    # (prevents information leakage from the test set)

    logger.info("Normalization and save preprocessed files")

    preprocess_directory = Path(params_preprocess_data["preprocess_directory"])
    preprocess_directory.mkdir(parents=True, exist_ok=True)

    # X.npy -> (N_total, SIZE) - raw windows
    np.save(preprocess_directory / "X.npy", X)

    # meta.parquet -> (N_total, k) - metadata aligned line-by-line with X
    meta.to_parquet(preprocess_directory / "meta.parquet")

    # X_norm_e1.npy -> (N_total, SIZE)   - windows standardized for E1
    # idx_train_e1.npy / idx_test_e1.npy - split indices for E1
    e1_mu, e1_sigma = X[e1_idx_train].mean(), X[e1_idx_train].std()
    e1_X_norm = (X - e1_mu) / e1_sigma

    np.save(preprocess_directory / "e1_X_norm.npy", e1_X_norm)
    np.save(preprocess_directory / "e1_idx_train.npy", e1_idx_train)
    np.save(preprocess_directory / "e1_idx_test.npy", e1_idx_test)

    # X_norm_e2.npy -> (N_total, SIZE)   - windows standardized for E2
    # idx_train_e2.npy / idx_test_e2.npy - split indices for E2
    e2_mu, e2_sigma = X[e2_idx_train].mean(), X[e2_idx_train].std()
    e2_X_norm = (X - e2_mu) / e2_sigma

    np.save(preprocess_directory / "e2_X_norm.npy", e2_X_norm)
    np.save(preprocess_directory / "e2_idx_train.npy", e2_idx_train)
    np.save(preprocess_directory / "e2_idx_test.npy", e2_idx_test)

    # X_norm_e3.npy -> (N_total, SIZE)   - windows standardized for E3
    # idx_train_e3.npy / idx_test_e3.npy - split indices for E3
    e3_mu, e3_sigma = X[e3_idx_train].mean(), X[e3_idx_train].std()
    e3_X_norm = (X - e3_mu) / e3_sigma

    np.save(preprocess_directory / "e3_X_norm.npy", e3_X_norm)
    np.save(preprocess_directory / "e3_idx_train.npy", e3_idx_train)
    np.save(preprocess_directory / "e3_idx_test.npy", e3_idx_test)

    # X_norm_e4.npy -> (N_total, SIZE)   - windows standardized for E4
    # idx_train_e4.npy / idx_test_e4.npy - split indices for E4
    e4_mu, e4_sigma = X[e4_idx_train].mean(), X[e4_idx_train].std()
    e4_X_norm = (X - e4_mu) / e4_sigma

    np.save(preprocess_directory / "e4_X_norm.npy", e4_X_norm)
    np.save(preprocess_directory / "e4_idx_train.npy", e4_idx_train)
    np.save(preprocess_directory / "e4_idx_test.npy", e4_idx_test)

    logger.info("Dataset preprocessing completed!")

if __name__ == "__main__":
    main()