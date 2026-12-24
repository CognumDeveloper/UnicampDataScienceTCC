"""Treino e avaliação de M1 (Random Forest + atributos) e M2 (1D-CNN no sinal bruto) em E1-E4.

Garantias de comparabilidade (para cada esquema x semente):
  - mesma matriz X e mesma partição, ambas lidas do que preprocess_data.py gravou
    (meta.parquet, e{n}_idx_train/test.npy, e{n}_X_norm.npy); este script não refaz o split;
  - UM conjunto de treino (balanceado) e UM de teste, entregues aos dois modelos;
  - mesma normalização (estatísticas só do treino do esquema, feita no pré-processamento);
  - M1 extrai os atributos da X normalizada do split; M2 recebe essa mesma X como sinal bruto.

Uso:
  python src/training/train_models.py --config config/params_train.yaml
  python src/training/train_models.py --schemes E1 E3 --models M1 --seeds 42 43
  python src/training/train_models.py --aggregate-only
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from src.components.metrics import evaluate                                            # noqa: E402
from src.components.models import RUNNERS                                              # noqa: E402
from src.components.splits import audit_split, balance_train, load_saved_split, split_validation  # noqa: E402


def load_m1(features_dir, run_name: str, scheme: str, seed: int) -> dict:
    z = np.load(Path(features_dir) / run_name / scheme / f"seed_{seed}" / "m1_features.npz")
    return {k: z[k] for k in z.files}


def load_m2(features_dir, run_name: str, scheme: str, seed: int) -> dict:
    z = np.load(Path(features_dir) / run_name / scheme / f"seed_{seed}" / "m2_inputs.npz")
    return {k: z[k] for k in z.files}


def run_all(cfg: dict, schemes, models, seeds, out_dir: Path):
    
    d = Path(cfg["data"]["dir"])
    meta = pd.read_parquet(d / "meta.parquet").reset_index(drop=True)
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)
    (out_dir / "preds").mkdir(exist_ok=True)

    for scheme in schemes:
        for seed in seeds:
            todo = [m for m in models if not (out_dir / "runs" / f"{scheme}_{m}_s{seed}.json").exists()]
            
            if not todo:
                continue
            
            z = np.load(artifacts_directory / scheme / f"seed_{seed}" / "split.npz")
            m1 = load_m1(artifacts_directory, scheme, seed)      # F_fit, F_val, F_test, y_*
            m2 = load_m2(artifacts_directory, scheme, seed)      # X_fit, X_val, X_test, y_*
            classes, idx_train, idx_test = list(z["classes"]), z["idx_train"], z["idx_test"]

            leak = audit_split(meta, idx_train, idx_test, window_size)
            n_cls = len(classes)
            y_true = z["y_test"]

            for m in todo:
                t0 = time.time()
                kw = dict(Xfit=data["Xfit"], yfit=data["yfit"], Xtest=data["Xtest"], n_classes=n_cls,
                          seed=seed, Xval=data["Xval"], yval=data["yval"])
                proba = RUNNERS[m](cfg=cfg["m1_random_forest" if m == "M1" else "m2_cnn1d"], **kw)
                res = evaluate(data["ytest"], proba)
                rec = {"scheme": scheme, "model": m, "seed": seed, "classes": split.classes,
                       "n_fit": int(len(split.fit)), "n_val": int(len(split.val)),
                       "n_test": int(len(split.test)), "seconds": round(time.time() - t0, 1),
                       **leak, **res}
                (out_dir / "runs" / f"{scheme}_{m}_s{seed}.json").write_text(json.dumps(rec, default=str))
                if cfg["output"]["save_predictions"]:
                    np.savez_compressed(out_dir / "preds" / f"{scheme}_{m}_s{seed}.npz",
                                        test_idx=split.test, y_true=data["ytest"], proba=proba)
                print(f"[{scheme} {m} seed={seed}] acc={res['accuracy']:.4f} f1={res['f1_macro']:.4f} "
                      f"auroc={res['auroc_macro']:.4f}  ({rec['seconds']}s)", flush=True)


def aggregate(out_dir: Path):
    recs = [json.loads(p.read_text()) for p in sorted((out_dir / "runs").glob("*.json"))]
    if not recs:
        print("nenhuma execução encontrada"); return
    df = pd.DataFrame(recs)
    metrics = ["accuracy", "f1_macro", "auroc_macro"]
    leaks = ["leak_file", "leak_load", "leak_bearing", "leak_overlap"]
    df.drop(columns=["confusion"]).to_csv(out_dir / "runs.csv", index=False)

    g = df.groupby(["scheme", "model"])
    summ = g[metrics + leaks].mean().add_suffix("_mean")
    std = g[metrics].std(ddof=1).add_suffix("_std")            # desvio amostral entre sementes
    summ = summ.join(std).join(g.size().rename("n_seeds")).reset_index()
    summ.to_csv(out_dir / "summary.csv", index=False)

    # tabela "média ± desvio" pronta para o artigo
    tbl = summ[["scheme", "model", "n_seeds"]].copy()
    for m in metrics:
        tbl[m] = [f"{a:.4f} ± {0 if pd.isna(b) else b:.4f}" for a, b in zip(summ[f"{m}_mean"], summ[f"{m}_std"])]
    for l in leaks:
        tbl[l] = (summ[f"{l}_mean"] * 100).round(1).astype(str) + "%"
    tbl.to_csv(out_dir / "summary_table.csv", index=False)

    # matrizes de confusão: soma entre sementes e versão normalizada por linha
    cm_dir = out_dir / "confusion"; cm_dir.mkdir(exist_ok=True)
    for (scheme, model), d in df.groupby(["scheme", "model"]):
        cms = np.array([np.array(c) for c in d["confusion"]])
        total = cms.sum(axis=0)
        rown = total / np.maximum(total.sum(axis=1, keepdims=True), 1)
        cls = d["classes"].iloc[0]
        pd.DataFrame(total, index=cls, columns=cls).to_csv(cm_dir / f"{scheme}_{model}_soma.csv")
        pd.DataFrame(rown, index=cls, columns=cls).round(4).to_csv(cm_dir / f"{scheme}_{model}_norm.csv")
    _plot_confusions(df, out_dir)
    print("\n" + tbl.to_string(index=False))


def _plot_confusions(df: pd.DataFrame, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    schemes, models = sorted(df["scheme"].unique()), sorted(df["model"].unique())
    fig, axes = plt.subplots(len(models), len(schemes), figsize=(3.6 * len(schemes), 3.4 * len(models)),
                             squeeze=False)
    for i, m in enumerate(models):
        for j, s in enumerate(schemes):
            ax = axes[i][j]; d = df[(df.scheme == s) & (df.model == m)]
            if d.empty:
                ax.axis("off"); continue
            total = np.array([np.array(c) for c in d["confusion"]]).sum(axis=0)
            rown = total / np.maximum(total.sum(axis=1, keepdims=True), 1)
            cls = d["classes"].iloc[0]
            ax.imshow(rown, vmin=0, vmax=1, cmap="Blues")
            ax.set_xticks(range(len(cls))); ax.set_xticklabels(cls, rotation=45, ha="right", fontsize=8)
            ax.set_yticks(range(len(cls))); ax.set_yticklabels(cls, fontsize=8)
            for a in range(len(cls)):
                for b in range(len(cls)):
                    ax.text(b, a, f"{rown[a, b]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if rown[a, b] > .5 else "black")
            ax.set_title(f"{s} · {m}", fontsize=10)
            if j == 0: ax.set_ylabel("verdadeira")
            if i == len(models) - 1: ax.set_xlabel("prevista")
    
    fig.tight_layout(); fig.savefig(out_dir / "confusion_matrices.png", dpi=200); plt.close(fig)


# --------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/params_train.yaml")
    ap.add_argument("--schemes", nargs="+"); ap.add_argument("--models", nargs="+")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--run-name"); ap.add_argument("--data-dir")
    ap.add_argument("--epochs", type=int, help="sobrescreve m2_cnn1d.epochs (teste rápido)")
    ap.add_argument("--aggregate-only", action="store_true")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    ex = cfg["experiment"]
    if a.run_name: ex["run_name"] = a.run_name
    if a.data_dir: cfg["data"]["dir"] = a.data_dir
    if a.epochs: cfg["m2_cnn1d"]["epochs"] = a.epochs
    schemes, models = a.schemes or ex["schemes"], a.models or ex["models"]
    seeds = a.seeds or ex["seeds"]
    if len(seeds) < 5:
        print(f"AVISO: {len(seeds)} sementes; o protocolo pede >= 5.")

    out_dir = Path(cfg["output"]["dir"]) / ex["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_used.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True))
    if not a.aggregate_only:
        run_all(cfg, schemes, models, seeds, out_dir)
    aggregate(out_dir)


if __name__ == "__main__":
    main()