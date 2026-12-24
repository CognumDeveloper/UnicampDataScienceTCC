"""
Para cada esquema (E1-E4) e semente, o script:
  1. gera a partição (treino / validação interna / teste) com as mesmas funções do treino;
  2. normaliza com as estatísticas do treino do esquema;
  3. M1: extrai os atributos clássicos (RMS, curtose, assimetria, fator de crista, pico a pico e
     energia por banda de FFT) de cada split;
  4. M2: grava a matriz X normalizada de cada split, sem extração (a CNN aprende as características);
  5. confere que M1 e M2 usam exatamente as mesmas janelas e rótulos.

Saída em <features.dir>/<run_name>/<esquema>/seed_<s>/:
  split.npz         índices (treino, fit, val, teste), rótulos, classes, estatísticas de normalização
  m1_features.npz   F_fit, F_val, F_test, y_*, feature_names
  m2_inputs.npz     X_fit, X_val, X_test (N, 2048) float32, y_*
  e <dir>/<run_name>/manifest.json e feature_summary.csv (média/desvio dos atributos por classe)

Os scripts de treino (src/training/train_models.py) não são alterados por esta etapa;
use load_m1() e load_m2() abaixo quando forem ligados a ela.
"""

import logging

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.components.features import extract_features, feature_names
from src.components.splits import (Split, prepare_run)

from src.tools.load_params import load_params

logger = logging.getLogger("src.engineer_features")

params = load_params("general")


def _hash(a: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(a)).hexdigest()[:12]


def check_run(split, data, F: dict) -> None:

    """
    Verificações de consistência entre M1 e M2 e contra vazamento de índices.
    """

    for a, b in (("fit", "val"), ("fit", "test"), ("val", "test")):
        assert not set(getattr(split, a)) & set(getattr(split, b)), f"{a} e {b} compartilham janelas"
    
    for part in ("fit", "val", "test"):
        n = len(getattr(split, part))
        assert F[part].shape[0] == data[f"X{part}"].shape[0] == data[f"y{part}"].shape[0] == n, \
            f"M1 e M2 com tamanhos diferentes em {part}"
        assert np.isfinite(F[part]).all(), f"atributos não finitos em {part}"
        assert np.isfinite(data[f"X{part}"]).all(), f"X não finita em {part}"


def make_feature_engineering(meta, X_raw, scheme: str, val_size: float, seed: int, preprocess_directory: Path, artifacts_directory: Path) -> list[dict]:
    
    split, data = prepare_run(preprocess_directory, meta, X_raw, scheme, val_size, seed)
    nb = params["m1_random_forest"]["n_bands"]
    names = feature_names(nb)
    F = {p: extract_features(data[f"X{p}"], nb) for p in ("fit", "val", "test")}
    
    check_run(split, data, F)

    dir = artifacts_directory / scheme / f"seed_{seed}"
    dir.mkdir(parents=True, exist_ok=True)
    
    y = {p: data[f"y{p}"] for p in ("fit", "val", "test")}
    
    np.savez(dir / "split.npz", idx_train=split.train, idx_fit=split.fit, idx_val=split.val,
             idx_test=split.test, classes=np.array(split.classes, dtype=str),
             y_fit=y["fit"], y_val=y["val"], y_test=y["test"])
    np.savez(dir / "m1_features.npz", F_fit=F["fit"], F_val=F["val"], F_test=F["test"],
             y_fit=y["fit"], y_val=y["val"], y_test=y["test"], feature_names=np.array(names))

    np.savez(dir / "m2_inputs.npz", X_fit=data["Xfit"], X_val=data["Xval"], X_test=data["Xtest"],
             y_fit=y["fit"], y_val=y["val"], y_test=y["test"])
    
    rows = []
    for c, cname in enumerate(split.classes):
        m = y["fit"] == c
        r = {"scheme": scheme, "seed": seed, "class": cname, "n_fit": int(m.sum())}
        for j, n in enumerate(names):
            r[f"{n}_mean"] = float(F["fit"][m, j].mean()) if m.any() else np.nan
            r[f"{n}_std"] = float(F["fit"][m, j].std()) if m.any() else np.nan
        rows.append(r)

    manifest = {
        "scheme": scheme, "seed": seed, "classes": list(map(str, split.classes)),
        "n_train_pool": int(len(split.train)), "n_fit": int(len(split.fit)),
        "n_val": int(len(split.val)), "n_test": int(len(split.test)),
        "hash_fit": _hash(split.fit), "hash_val": _hash(split.val), "hash_test": _hash(split.test),
        "n_features_m1": len(names), "m2_input_shape": [int(data["Xfit"].shape[1]), 1],
    }
    (dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    
    return rows


def main():

    logger.info("starting feature engineering")

    preprocess_directory = Path(params["preprocess_data"]["preprocess_directory"])

    processed_directory = Path(params["train"]["processed_directory"])
    processed_directory.mkdir(parents=True, exist_ok=True)

    artifacts_directory = Path(params["artifacts"]["artifacts_directory"])
    artifacts_directory.mkdir(parents=True, exist_ok=True)

    meta = pd.read_parquet(preprocess_directory / "meta.parquet").reset_index(drop=True)
    X_raw = np.load(preprocess_directory / "X.npy")
    assert len(meta) == len(X_raw), "X.npy e meta.parquet têm tamanhos diferentes"

    schemes, seeds, val_size = params["train"]["schemes"], params["train"]["seeds"], params["train"]["validation_size"]
    
    summary, manifests = [], []
    
    for scheme in schemes:
        for seed in seeds:
            mf = artifacts_directory / scheme / f"seed_{seed}" / "manifest.json"
            if mf.exists():
                manifests.append(json.loads(mf.read_text())); logger.info(f"[{scheme} seed={seed}] já existe, pulando")
                continue

            t0 = time.time()
            summary += make_feature_engineering(meta, X_raw, scheme, val_size, seed, preprocess_directory, artifacts_directory)
            manifests.append(json.loads(mf.read_text()))
            m = manifests[-1]
        
            logger.info(f"[{scheme} seed={seed}] fit={m['n_fit']} val={m['n_val']} test={m['n_test']} "
                  f"classes={m['classes']}  ({time.time() - t0:.1f}s)")

    (artifacts_directory / "manifest.json").write_text(json.dumps(manifests, indent=1))
    
    if summary:
        path = processed_directory / "feature_summary.csv"
        new = pd.DataFrame(summary)

        if path.exists():
            old = pd.read_csv(path)
            new = pd.concat([old, new]).drop_duplicates(["scheme", "seed", "class"], keep="last")
        
        new.to_csv(path, index=False)

    logger.info("Feature engineering completed!")    


if __name__ == "__main__":
    main()