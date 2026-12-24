"""
Leitura das partições E1-E4 gravadas por preprocess_data.py, validação interna na unidade do 
esquema, balanceamento do treino e auditoria de vazamento.

Todas as funções operam apenas sobre `meta` (DataFrame de metadados por janela) e devolvem 
índices de linha de X. Com isso M1 e M2 recebem exatamente as mesmas instâncias.
"""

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

    from pathlib import Path
    n = scheme[1]
    tr = np.load(Path(data_dir) / f"seed_{seed}" / f"e{n}_idx_train.npy")
    te = np.load(Path(data_dir) / f"seed_{seed}" / f"e{n}_idx_test.npy")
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
    Limita o número de janelas por classe ao da menor classe (e a `max_per_class`, se dado).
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


def audit_split(meta: pd.DataFrame, train: np.ndarray, test: np.ndarray, window: int) -> dict:
    
    """
    Fração das janelas de teste que compartilham com o treino: arquivo, carga, rolamento e amostras.
    """
    
    mtr, mte = meta.iloc[train], meta.iloc[test]
    out = {
        "leak_file": float(mte["file_id"].isin(set(mtr["file_id"])).mean()),
        "leak_load": float(mte["load_hp"].isin(set(mtr["load_hp"])).mean()),
        "leak_bearing": float(mte["bearing_id"].isin(set(mtr["bearing_id"])).mean()),
    }
    starts = {f: np.sort(g["start_sample"].to_numpy()) for f, g in mtr.groupby("file_id")}
    hit = np.zeros(len(mte), dtype=bool)
    for i, (f, s) in enumerate(zip(mte["file_id"].to_numpy(), mte["start_sample"].to_numpy())):
        arr = starts.get(f)
        if arr is None:
            continue
        j = np.searchsorted(arr, s)
        near = [arr[k] for k in (j - 1, j) if 0 <= k < len(arr)]
        hit[i] = any(abs(s - a) < window for a in near)
    out["leak_overlap"] = float(hit.mean())
    return out


def prepare_run(dir: Path, meta: pd.DataFrame, X_raw: np.ndarray, scheme: str, val_size: float, seed: int):

    """
    Lê a partição e a X normalizada gravadas por preprocess_data.py (e{n}_idx_*.npy, e{n}_X_norm.npy).
    A semente só afeta a validação interna, o balanceamento do treino e a inicialização dos modelos.
    """

    split = load_saved_split(meta, dir, scheme, seed)
    norm = json.loads((dir / f"seed_{seed}" / "norm.json").read_text())[scheme]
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
