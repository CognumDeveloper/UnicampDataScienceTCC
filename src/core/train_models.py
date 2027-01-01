import logging

import hashlib
import json
import platform
import time

import shutil
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from src.components.models import RUNNERS, release_m2, save_model

from src.tools.load_params import load_params

logger = logging.getLogger("src.core.train_models")

params = load_params("general")

PARAMS_KEY = {"M1": "m1_random_forest", "M2": "m2_cnn1d"}


def _hash(a: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(a)).hexdigest()[:12]


def library_versions() -> dict:

    """
    Versões das bibliotecas que influenciam os resultados (para reprodutibilidade).
    """

    versions = {}
    for package in ("numpy", "scikit-learn", "tensorflow", "tensorflow-cpu"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass

    return versions


def check_inputs(scheme: str, seed: int, split: dict, manifest: dict, m1: dict | None, m2: dict | None) -> bool:

    """
    Confere se os recursos de engineer_features.py estão íntegros e coerentes entre M1 e M2.
    Registra cada problema e devolve False se houver algum (a execução é então pulada).
    """

    ok = True
    tag = f"[{scheme} seed={seed}]"

    for part in ("fit", "val", "test"):
        if _hash(split[f"idx_{part}"]) != manifest[f"hash_{part}"]:
            logger.error(f"{tag} idx_{part} does not match the manifest hash!")
            ok = False

    for name, data, key in (("M1", m1, "F"), ("M2", m2, "X")):
        if data is None:
            continue
        for part in ("fit", "val", "test"):
            n = len(split[f"idx_{part}"])
            if not (len(data[f"{key}_{part}"]) == len(data[f"y_{part}"]) == n):
                logger.error(f"{tag} {name} with a different size in {part}!")
                ok = False
            if not np.array_equal(data[f"y_{part}"], split[f"y_{part}"]):
                logger.error(f"{tag} {name} labels differ from split.npz in {part}!")
                ok = False
            if not np.isfinite(data[f"{key}_{part}"]).all():
                logger.error(f"{tag} {name} has non-finite values in {part}!")
                ok = False

    n_classes = len(split["classes"])
    if n_classes < 2 or len(np.unique(split["y_fit"])) < 2:
        logger.error(f"{tag} fewer than 2 classes in the training set!")
        ok = False

    return ok


def load_inputs(processed_directory: Path, preprocess_directory: Path, scheme: str, seed: int, models: list[str]) -> dict | None:

    """
    Lê os recursos de um esquema e semente e monta, por modelo, os argumentos do treino.
    Devolve None se os recursos estiverem ausentes ou inconsistentes.
    """

    directory = processed_directory / scheme / f"seed_{seed}"

    try:
        norm = json.loads((preprocess_directory / scheme / f"seed_{seed}" / "norm.json").read_text())
        manifest = json.loads((directory / "manifest.json").read_text())
        with np.load(directory / "split.npz") as z:
            split = {k: z[k] for k in z.files}

        m1 = m2 = None
        if "M1" in models:
            with np.load(directory / "m1_features.npz") as z:
                m1 = {k: z[k] for k in z.files}
        if "M2" in models:
            with np.load(directory / "m2_inputs.npz") as z:
                m2 = {k: z[k] for k in z.files}
    except FileNotFoundError as error:
        logger.error(f"[{scheme} seed={seed}] missing input: {error.filename}")
        return None

    if not check_inputs(scheme, seed, split, manifest, m1, m2):
        return None

    inputs = {
        "classes": [str(c) for c in split["classes"]],
        "idx_test": split["idx_test"],
        "y_test": split["y_test"],
        "norm": {"mu": norm["mu"], "sigma": norm["sigma"]},
        "hashes": {k: manifest[k] for k in ("hash_fit", "hash_val", "hash_test")},
        "sizes": {"n_fit": len(split["idx_fit"]), "n_val": len(split["idx_val"]), "n_test": len(split["idx_test"])},
    }

    if m1 is not None:
        inputs["M1"] = {"kwargs": dict(Ffit=m1["F_fit"], yfit=m1["y_fit"], Ftest=m1["F_test"]),
                        "feature_names": [str(n) for n in m1["feature_names"]]}
    if m2 is not None:
        inputs["M2"] = {"kwargs": dict(Xfit=m2["X_fit"], yfit=m2["y_fit"], Xtest=m2["X_test"],
                                       Xval=m2["X_val"], yval=m2["y_val"])}
    
    return inputs


def train_model(model, scheme, seed, inputs, artifacts_directory, experiments_directory):

    bundle_directory = artifacts_directory / scheme / f"seed_{seed}" / model
    run_directory = experiments_directory / scheme / f"seed_{seed}" / model
    bundle_directory.mkdir(parents=True)
    run_directory.mkdir(parents=True)

    cfg = params[PARAMS_KEY[model]]
    n_classes = len(inputs["classes"])

    t0 = time.time()
    proba, trained, info = RUNNERS[model](n_classes=n_classes, seed=seed, cfg=cfg, **inputs[model]["kwargs"])
    seconds = round(time.time() - t0, 1)

    if "feature_names" in inputs[model]:
        info["feature_names"] = inputs[model]["feature_names"]

    # Experimento: só serve à avaliação
    np.savez_compressed(run_directory / "predictions.npz", test_idx=inputs["idx_test"],
                        y_true=inputs["y_test"], proba=proba, classes=np.array(inputs["classes"], dtype=str))

    record = {"scheme": scheme, "model": model, "seed": seed, "classes": inputs["classes"], **inputs["sizes"], "seconds": seconds, "info": info}
    (run_directory / "training.json").write_text(json.dumps(record, indent=1))

    # Produção: modelo + tudo o que a inferência precisa
    model_file = save_model(model, trained, bundle_directory)

    card = {
        "model": model, "scheme": scheme, "seed": seed, "model_file": model_file,
        "classes": inputs["classes"],
        "preprocessing": {
            "sensor": params["build_data"]["sensor"], "frequency": params["build_data"]["frequency"],
            "window_size": params["build_data"]["size"], "normalization": inputs["norm"],
        },
        "hyperparameters": cfg,
        "lineage": {**inputs["hashes"], **inputs["sizes"]},
        "versions": {"python": platform.python_version(), **library_versions()},
    }
    if model == "M1":
        card["features"] = {"n_bands": params["m1_random_forest"]["n_bands"],
                            "names": inputs["M1"]["feature_names"]}
    else:
        card["input_shape"] = [params["build_data"]["size"], 1]

    (bundle_directory / "model_card.json").write_text(json.dumps(card, indent=1))

    if model == "M2":
        release_m2()

    return {"scheme": scheme, "model": model, "seed": seed, "status": "ok", "seconds": seconds,
            **inputs["sizes"]}


def main():

    logger.info("Starting models training")

    processed_directory = Path(params["infra"]["processed_directory"])

    preprocess_directory = Path(params["infra"]["preprocess_directory"])
    
    artifacts_directory = Path(params["infra"]["artifacts_directory"])

    if artifacts_directory.exists():
        shutil.rmtree(artifacts_directory)

    artifacts_directory.mkdir(parents=True, exist_ok=True)

    experiments_directory = Path(params["infra"]["experiments_directory"])

    if experiments_directory.exists():
        shutil.rmtree(experiments_directory)

    experiments_directory.mkdir(parents=True, exist_ok=True)

    metrics_directory = Path(params["infra"]["metrics_directory"])
    metrics_directory.mkdir(parents=True, exist_ok=True)

    schemes, seeds, models = params["train"]["schemes"], params["train"]["seeds"], params["train"]["models"]

    summary = []

    for scheme in schemes:
        for seed in seeds:

            inputs = load_inputs(processed_directory, preprocess_directory, scheme, seed, models)

            if inputs is None:
                summary += [{"scheme": scheme, "model": m, "seed": seed, "status": "inputs error"} for m in models]
                continue

            for model in models:
                row = train_model(model, scheme, seed, inputs, artifacts_directory, experiments_directory)
                summary.append(row)

                logger.info(f"[{scheme} {model} seed={seed}] trained in {row['seconds']}s "
                            f"(fit={row['n_fit']} val={row['n_val']} test={row['n_test']})")

    filepath = metrics_directory / "train_summary.csv"
    df = pd.DataFrame(summary)
    df.to_csv(filepath, index=False)

    logger.info("Models training completed!")


if __name__ == "__main__":
    main()