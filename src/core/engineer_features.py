import logging

import hashlib
import json
import time

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.components.features import extract_features, feature_names
from src.components.splits import prepare_run

from src.tools.load_params import load_params

logger = logging.getLogger("src.core.engineer_features")

params = load_params("general")


def _hash(a: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(a)).hexdigest()[:12]


def check_run(split, data, F: dict) -> None:

    """
    Verificações de consistência entre M1 e M2 e contra vazamento de índices.
    """

    for a, b in (("fit", "val"), ("fit", "test"), ("val", "test")):
        if set(getattr(split, a)) & set(getattr(split, b)):
            logger.error(f"{a} and {b} they share windows!")
    
    for part in ("fit", "val", "test"):
        n = len(getattr(split, part))
        if not (F[part].shape[0] == data[f"X{part}"].shape[0] == data[f"y{part}"].shape[0] == n):
            logger.error(f"M1 and M2 with different sizes in {part}!")
        
        if not np.isfinite(F[part]).all():
            logger.error(f"Non-finite attributes in {part}!")
        
        if not np.isfinite(data[f"X{part}"]).all():
            logger.error(f"X unfinished at {part}!")


def make_feature_engineering(meta, X_raw, scheme: str, val_size: float, seed: int, preprocess_directory: Path, processed_directory: Path) -> list[dict]:
    
    split, data = prepare_run(preprocess_directory, meta, X_raw, scheme, val_size, seed)
    nb = params["m1_random_forest"]["n_bands"]
    names = feature_names(nb)
    F = {p: extract_features(data[f"X{p}"], nb) for p in ("fit", "val", "test")}
    
    check_run(split, data, F)

    dir = processed_directory / scheme / f"seed_{seed}"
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

    preprocess_directory = Path(params["infra"]["preprocess_directory"])
    
    processed_directory =  Path(params["infra"]["processed_directory"])

    if processed_directory.exists():
        shutil.rmtree(processed_directory)

    processed_directory.mkdir(parents=True)

    metrics_directory = Path(params["infra"]["metrics_directory"])
    metrics_directory.mkdir(parents=True, exist_ok=True)

    meta = pd.read_parquet(preprocess_directory / "meta.parquet").reset_index(drop=True)
    X_raw = np.load(preprocess_directory / "X.npy")

    if len(meta) != len(X_raw):
        logger.error("X.npy and meta.parquet they have different sizes!")

    schemes, seeds, val_size = params["features"]["schemes"], params["features"]["seeds"], params["features"]["validation_size"]
    
    summary, manifests = [], []
    
    for scheme in schemes:
        for seed in seeds:

            t0 = time.time()
            summary += make_feature_engineering(meta, X_raw, scheme, val_size, seed, preprocess_directory,processed_directory)
            mf = processed_directory / scheme / f"seed_{seed}" / "manifest.json"
            manifests.append(json.loads(mf.read_text()))
            m = manifests[-1]
        
            logger.info(
                f"[{scheme} seed={seed}] fit={m['n_fit']} val={m['n_val']} test={m['n_test']} "
                f"classes={m['classes']}  ({time.time() - t0:.1f}s)")

    (metrics_directory / "features_manifests.json").write_text(json.dumps(manifests, indent=1))
    
    if summary:
        filepath = metrics_directory / "features_summary.csv"
        df = pd.DataFrame(summary)
        df.to_csv(filepath, index=False)

    logger.info("Feature engineering completed!")    


if __name__ == "__main__":
    main()