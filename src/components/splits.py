from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import json
from pathlib import Path


@dataclass
class Split:
    scheme: str
    seed: int
    train: np.ndarray            # janelas de treino (antes do balanceamento) -> estatísticas de normalização
    test: np.ndarray
    fit: np.ndarray = field(default=None)   # treino efetivo (balanceado, sem a validação)
    val: np.ndarray = field(default=None)   # validação interna (só M2, parada antecipada)
    classes: list = field(default=None)     # classes do esquema, em ordem (índice = rótulo inteiro)


def _group_split(meta: pd.DataFrame, pool: np.ndarray, group_col: str, frac: float,
                 rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:

    """
    Sorteia, DENTRO de cada classe, grupos inteiros (arquivo ou rolamento) para o segundo conjunto.
    Retorna (resto, sorteado). Cada classe mantém >= 1 grupo em cada lado quando possível.
    """

    sub = meta.iloc[pool]
    chosen = []
    for _, d in sub.groupby("label"):
        groups = np.array(sorted(d[group_col].unique(), key=str))
        n = len(groups)
        if n < 2:
            continue                                   # classe com 1 grupo: tudo fica no primeiro conjunto
        k = int(np.clip(round(frac * n), 1, n - 1))
        chosen.extend(rng.choice(groups, size=k, replace=False).tolist())
    mask = sub[group_col].isin(chosen).to_numpy()
    return pool[~mask], pool[mask]


def load_saved_split(meta: pd.DataFrame, data_dir, scheme: str, seed: int) -> Split:
    
    """
    Usa os índices gravados por preprocess_data.py (e{n}_idx_train/test.npy).
    """

    tr = np.load(Path(data_dir) / scheme / f"seed_{seed}" / "idx_train.npy")
    te = np.load(Path(data_dir) / scheme / f"seed_{seed}" / "idx_test.npy")
    classes = sorted(meta["label"].iloc[np.concatenate([tr, te])].unique(), key=str)
    return Split(scheme, seed, np.sort(tr), np.sort(te), classes=classes)


def split_validation(meta: pd.DataFrame, split: Split, val_size: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    
    """
    Separa validação interna do treino, na unidade do esquema (nunca toca o teste).
    """

    tr = split.train
    rng = np.random.default_rng(seed + 10_000)
    if split.scheme == "E1":
        fit, val = train_test_split(tr, test_size=val_size, stratify=meta["label"].iloc[tr], random_state=seed)
    elif split.scheme == "E2":
        fit, val = _group_split(meta, tr, "file_id", val_size, rng)
    elif split.scheme == "E3":                          # maior carga do treino (ex.: 2 HP)
        loads = meta["load_hp"].iloc[tr]
        is_val = (loads == loads.max()).to_numpy()
        fit, val = tr[~is_val], tr[is_val]
    else:                                               # E4: rolamentos do treino
        fit, val = _group_split(meta, tr, "bearing_id", val_size, rng)
    return np.sort(fit), np.sort(val)


def balance_train(meta: pd.DataFrame, idx: np.ndarray, seed: int, max_per_class: int | None = None) -> np.ndarray:
    
    """
    Limita o número de janelas por classe ao da menor classe
    """

    rng = np.random.default_rng(seed + 20_000)
    lab = meta["label"].iloc[idx].to_numpy()
    counts = pd.Series(lab).value_counts()
    cap = int(counts.min())
    if max_per_class:
        cap = min(cap, int(max_per_class))
    keep = []
    for c in counts.index:
        ids = idx[lab == c]
        keep.append(rng.choice(ids, size=cap, replace=False))
    return np.sort(np.concatenate(keep))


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


def audit_split(meta, idx_train, idx_test, size, scheme, seed=None):

    """
    scheme ("E1", "E2", "E3", "E4" and "E4_byFile"): 

    1) Compares against the expected leak-free state (EXPECTED_CLEAN)
    2) If a path that should be clean exhibits a leak, it only issues a warning 
       (it does not interrupt processing)
    3) Paths that leak by design are treated as "expected"
    4) Returns a dictionary containing the fractions and text of analises, to be saved in the 
       audit_summary.csv and audit_summary.txt files
    """

    audit_analise = []

    EXPECTED_CLEAN = {
        "E1": {"file_id": False, "load_hp": False, "bearing_id": False, "overlap": False},
        "E2": {"file_id": True,  "load_hp": False, "bearing_id": False, "overlap": True},
        "E3": {"file_id": True,  "load_hp": True,  "bearing_id": False, "overlap": True},
        "E4": {"file_id": True,  "load_hp": False, "bearing_id": True,  "overlap": True},

        "E4_byFile": {"file_id": True,  "load_hp": False, "bearing_id": False,  "overlap": True},
    }

    idx_train, idx_test = np.asarray(idx_train), np.asarray(idx_test)
    
    if set(idx_train) & set(idx_test):
        audit_analise.append("\n*** Same window in training and testing! ***")

    res_audit_csv = {}
    for key in ("file_id", "load_hp", "bearing_id"):
        res_audit_csv[key], _ = _frac_test_seen(meta, idx_train, idx_test, key)
    res_audit_csv["overlap"] = _frac_test_overlapping(meta, idx_train, idx_test, size)

    audit_analise.append(
        f"\n\n* Split audit {scheme} | seed {seed} | train: {len(idx_train)} windows | "
        f"test: {len(idx_test)} windows"
    )

    problems = []

    for via, frac in res_audit_csv.items():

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

        message = f"\n  {via:<11}: {frac:6.1%} from the test windows{status}"
        audit_analise.append(message)

    if problems:
        msg = f"\n\n  Warning! Leakage due to construction in {problems}"
        audit_analise.append(msg)

    res_audit_txt = ""
    if audit_analise:
        res_audit_txt = "".join(audit_analise)

    return res_audit_csv, res_audit_txt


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


def prepare_run(dir: Path, meta: pd.DataFrame, X_raw: np.ndarray, scheme: str, val_size: float, seed: int):

    split = load_saved_split(meta, dir, scheme, seed)
    norm = json.loads((dir / scheme / f"seed_{seed}" / "norm.json").read_text())
    get = lambda idx: ((X_raw[idx] - norm["mu"]) / norm["sigma"]).astype(np.float32)

    fit, val = split_validation(meta, split, val_size, seed)
    fit = balance_train(meta, fit, seed, None)
    split.fit, split.val = fit, val

    cls_index = {c: i for i, c in enumerate(split.classes)}
    enc = lambda idx: meta["label"].iloc[idx].map(cls_index).to_numpy().astype(np.int64)
    data = {
        "Xfit": get(split.fit), "yfit": enc(split.fit),
        "Xval": get(split.val), "yval": enc(split.val),
        "Xtest": get(split.test), "ytest": enc(split.test),
    }

    return split, data
