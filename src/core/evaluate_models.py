"""
Avaliação de M1 (Random Forest + atributos) e M2 (1D-CNN no sinal bruto) em E1-E4.

Lê os recursos gravados por train_models.py (artifacts/<esquema>/seed_<s>/<modelo>/predictions.npz
e run.json) e a auditoria de vazamento de preprocess_data.py (audit_summary.csv). As métricas são
calculadas aqui, a partir das probabilidades, nunca durante o treino.

Grava em metrics/:
  runs.csv                  uma linha por esquema x modelo x semente (métricas, vazamento, tempos)
  summary.csv               média e desvio entre sementes, com o vazamento médio ao lado
  summary_table.csv         a mesma tabela em texto "média ± desvio", pronta para o artigo
  per_class.csv             precisão, revocação e F1 por classe (média e desvio entre sementes)
  confusion/                matrizes de confusão por esquema e modelo (soma entre sementes e normalizada)
  degradation.csv           queda de desempenho em relação ao E1, por modelo (H1) e entre modelos (H2)
  model_comparison.csv      M2 contra M1 por esquema, com teste t pareado entre as sementes
  training_summary.csv      tempo, melhor época e parâmetros de cada execução
  m1_feature_importance.csv importância dos atributos do Random Forest
  *.png                     figuras (desempenho, matrizes de confusão, curvas de treino, importâncias)
  evaluation_summary.txt    resumo legível com avisos (execuções ausentes ou inconsistentes)

Observações para a leitura dos resultados:
  - E3 tem partição fixa (carga de 3 HP no teste): o desvio entre sementes reflete só a inicialização,
    o balanceamento e a validação interna, e não é comparável ao de E1, E2 e E4 (coluna partition_varies).
  - E4 não tem a classe Normal (3 classes contra 4 nos demais): a queda E1 -> E4 mistura o efeito do
    particionamento com a mudança do problema (coluna n_classes).
  - Com poucas sementes, o teste t tem pouco poder: os valores de p são exploratórios.
"""

import logging

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from src.components.metrics import evaluate, per_class_from_confusion

from src.tools.load_params import load_params

logger = logging.getLogger("src.core.evaluate_models")

params = load_params("general")

METRICS = ["accuracy", "f1_macro", "auroc_macro"]
METRIC_TITLES = {"accuracy": "Accuracy", "f1_macro": "Macro F1", "auroc_macro": "Macro AUROC"}

LEAKS = ["leak_file", "leak_load", "leak_bearing", "leak_overlap"]
AUDIT_COLUMNS = {"file_id": "leak_file", "load_hp": "leak_load", "bearing_id": "leak_bearing", "overlap": "leak_overlap"}

FIXED_PARTITION = ("E3",)    # partição determinística (carga de 3 HP no teste)

# Visual tokens of the figures (light surface; categorical slots 1-2, blue sequential ramp)
SURFACE, TEXT, TEXT_SECONDARY, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
MODEL_COLORS = {"M1": "#257de0", "M2": "#f47230"}
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

PLOT_STYLE = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": TEXT, "axes.labelcolor": TEXT_SECONDARY, "axes.edgecolor": GRID,
    "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.size": 9, "axes.titlesize": 10, "legend.frameon": False,
}


# --------------------------------------------------------------------------- leitura e conferência
def load_runs(artifacts_directory: Path, schemes, models, seeds) -> tuple[list[dict], list[str]]:

    """
    Lê predictions.npz e run.json de cada combinação esperada. Devolve as execuções encontradas e a
    lista das ausentes.
    """

    runs, missing = [], []
    for scheme in schemes:
        for seed in seeds:
            for model in models:
                directory = artifacts_directory / scheme / f"seed_{seed}" / model
                if not (directory / "run.json").exists() or not (directory / "predictions.npz").exists():
                    missing.append(f"{scheme} {model} seed={seed}")
                    logger.warning(f"[{scheme} {model} seed={seed}] run not found in {directory}")
                    continue

                record = json.loads((directory / "run.json").read_text())
                with np.load(directory / "predictions.npz") as z:
                    prediction = {k: z[k] for k in z.files}

                runs.append({"scheme": scheme, "model": model, "seed": seed, "record": record, "pred": prediction})

    return runs, missing


def check_runs(runs: list[dict]) -> list[dict]:

    """
    Descarta execuções inválidas: probabilidades malformadas ou conjuntos de teste diferentes entre
    M1 e M2 no mesmo esquema e semente (a comparação só vale sobre as mesmas janelas).
    """

    valid = []
    for run in runs:
        tag = f"[{run['scheme']} {run['model']} seed={run['seed']}]"
        proba, y_true = run["pred"]["proba"], run["pred"]["y_true"]

        if proba.ndim != 2 or len(proba) != len(y_true) or proba.shape[1] != len(run["record"]["classes"]):
            logger.error(f"{tag} probabilities with an unexpected shape {proba.shape}, run discarded!")
            continue
        if not np.isfinite(proba).all() or not np.allclose(proba.sum(axis=1), 1.0, atol=1e-3):
            logger.error(f"{tag} probabilities are not finite or do not sum to 1, run discarded!")
            continue
        if y_true.min() < 0 or y_true.max() >= proba.shape[1]:
            logger.error(f"{tag} labels outside the class range, run discarded!")
            continue
        valid.append(run)

    groups = {}
    for run in valid:
        groups.setdefault((run["scheme"], run["seed"]), []).append(run)

    consistent = []
    for (scheme, seed), group in groups.items():
        reference = group[0]["pred"]
        same = all(np.array_equal(r["pred"]["test_idx"], reference["test_idx"])
                   and np.array_equal(r["pred"]["y_true"], reference["y_true"]) for r in group)
        if same:
            consistent += group
        else:
            logger.error(f"[{scheme} seed={seed}] models were evaluated on different test windows, runs discarded!")

    return consistent


def load_audit(preprocess_directory: Path) -> pd.DataFrame | None:

    """
    Lê o vazamento por esquema e semente medido em preprocess_data.py (audit_summary.csv).
    """

    filepath = preprocess_directory / "audit_summary.csv"
    if not filepath.exists():
        logger.warning(f"{filepath} not found, leakage columns will be omitted")
        return None

    audit = pd.read_csv(filepath).rename(columns=AUDIT_COLUMNS)
    return audit[["scheme", "seed"] + LEAKS]


# --------------------------------------------------------------------------- métricas
def score_runs(runs: list[dict], audit: pd.DataFrame | None) -> tuple[pd.DataFrame, dict, dict]:

    """
    Calcula as métricas de cada execução. Devolve a tabela por execução, as matrizes de confusão
    {(esquema, modelo): [(semente, matriz)]} e as classes de cada esquema.
    """

    rows, confusions, classes = [], {}, {}
    for run in runs:
        scheme, model, seed, record = run["scheme"], run["model"], run["seed"], run["record"]
        result = evaluate(run["pred"]["y_true"], run["pred"]["proba"])

        confusions.setdefault((scheme, model), []).append((seed, np.array(result.pop("confusion"))))
        classes[scheme] = record["classes"]

        info = record["info"]
        rows.append({
            "scheme": scheme, "model": model, "seed": seed, "n_classes": len(record["classes"]),
            "n_fit": record["n_fit"], "n_val": record["n_val"], "n_test": record["n_test"],
            **result, "seconds": record["seconds"],
            "best_epoch": info.get("best_epoch"), "epochs_run": info.get("epochs_run"),
            "n_params": info.get("n_params"),
        })

    df = pd.DataFrame(rows)
    if audit is not None:
        df = df.merge(audit, on=["scheme", "seed"], how="left")
    return df, confusions, classes


def summarize(df: pd.DataFrame, schemes: list[str]) -> pd.DataFrame:

    """
    Média e desvio amostral (ddof=1) entre sementes, por esquema e modelo, com o vazamento médio.
    """

    leaks = [c for c in LEAKS if c in df.columns]
    g = df.groupby(["scheme", "model"])

    summary = g[METRICS + leaks].mean().add_suffix("_mean")
    summary = summary.join(g[METRICS].std(ddof=1).add_suffix("_std"))
    summary = summary.join(g.size().rename("n_seeds")).join(g["n_classes"].first()).reset_index()
    summary["partition_varies"] = ~summary["scheme"].isin(FIXED_PARTITION)

    summary["scheme"] = pd.Categorical(summary["scheme"], categories=schemes, ordered=True)
    return summary.sort_values(["scheme", "model"]).reset_index(drop=True)


def format_table(summary: pd.DataFrame) -> pd.DataFrame:

    """
    Tabela "média ± desvio" para o artigo, com o vazamento (% das janelas de teste) ao lado.
    """

    table = summary[["scheme", "model", "n_seeds", "n_classes", "partition_varies"]].copy()
    for metric in METRICS:
        table[metric] = [f"{m:.4f} ± {s:.4f}" if pd.notna(s) else f"{m:.4f}"
                         for m, s in zip(summary[f"{metric}_mean"], summary[f"{metric}_std"])]
    for leak in LEAKS:
        if f"{leak}_mean" in summary:
            table[leak] = (summary[f"{leak}_mean"] * 100).round(1).astype(str) + "%"
    return table


def confusion_tables(confusions: dict, classes: dict, directory: Path) -> dict:

    """
    Grava a matriz de confusão de cada esquema e modelo (soma entre sementes e normalizada por linha)
    e devolve {(esquema, modelo): (soma, normalizada)} para as figuras.
    """

    directory.mkdir(parents=True, exist_ok=True)
    totals = {}
    for (scheme, model), items in confusions.items():
        total = np.sum([matrix for _, matrix in items], axis=0)
        normalized = total / np.maximum(total.sum(axis=1, keepdims=True), 1)
        labels = classes[scheme]

        pd.DataFrame(total, index=labels, columns=labels).to_csv(directory / f"{scheme}_{model}_sum.csv")
        pd.DataFrame(normalized, index=labels, columns=labels).round(4).to_csv(directory / f"{scheme}_{model}_normalized.csv")
        totals[(scheme, model)] = (total, normalized)
    return totals


def per_class_table(confusions: dict, classes: dict, schemes: list[str]) -> pd.DataFrame:

    """
    Precisão, revocação e F1 por classe: calculados em cada semente e depois agregados (média e desvio).
    """

    rows = []
    for (scheme, model), items in confusions.items():
        per_seed = [per_class_from_confusion(matrix) for _, matrix in items]
        for c, label in enumerate(classes[scheme]):
            row = {"scheme": scheme, "model": model, "class": label, "n_seeds": len(items),
                   "support_mean": float(np.mean([p["support"][c] for p in per_seed]))}
            for metric in ("precision", "recall", "f1"):
                values = np.array([p[metric][c] for p in per_seed], dtype=float)
                row[f"{metric}_mean"] = float(np.nanmean(values)) if np.isfinite(values).any() else np.nan
                row[f"{metric}_std"] = float(np.nanstd(values, ddof=1)) if np.isfinite(values).sum() > 1 else np.nan
            rows.append(row)

    table = pd.DataFrame(rows)
    table["scheme"] = pd.Categorical(table["scheme"], categories=schemes, ordered=True)
    return table.sort_values(["scheme", "model", "class"]).reset_index(drop=True)


def degradation_table(df: pd.DataFrame, schemes: list[str]) -> pd.DataFrame:

    """
    Queda de desempenho em relação ao E1 (E1 - esquema), pareada por semente, para cada modelo (H1).
    As linhas "M2 - M1" comparam a queda dos dois modelos (H2): positivo = M2 cai mais que M1.
    """

    if "E1" not in schemes or "E1" not in set(df["scheme"]):
        logger.warning("E1 not available, degradation table skipped")
        return pd.DataFrame()

    wide = {metric: df.pivot_table(index="seed", columns=["model", "scheme"], values=metric) for metric in METRICS}
    models = sorted(df["model"].unique())

    drops = {}
    for metric in METRICS:
        for model in models:
            if (model, "E1") not in wide[metric].columns:
                continue
            for scheme in schemes:
                if scheme == "E1" or (model, scheme) not in wide[metric].columns:
                    continue
                drops[(metric, model, scheme)] = (wide[metric][(model, "E1")] - wide[metric][(model, scheme)]).dropna()

    rows = []
    for (metric, model, scheme), delta in drops.items():
        rows.append(_delta_row(metric, model, scheme, delta))

    if {"M1", "M2"} <= set(models):
        for metric in METRICS:
            for scheme in schemes:
                if (metric, "M1", scheme) in drops and (metric, "M2", scheme) in drops:
                    difference = (drops[(metric, "M2", scheme)] - drops[(metric, "M1", scheme)]).dropna()
                    rows.append(_delta_row(metric, "M2 - M1", scheme, difference))

    table = pd.DataFrame(rows)
    classes = df.groupby("scheme")["n_classes"].first()
    table["n_classes_E1"], table["n_classes_scheme"] = classes.get("E1"), table["scheme"].map(classes)
    return table


def _delta_row(metric: str, model: str, scheme: str, delta: pd.Series) -> dict:
    return {"metric": metric, "model": model, "scheme": scheme, "n_seeds": len(delta),
            "drop_mean": float(delta.mean()), "drop_std": float(delta.std(ddof=1)) if len(delta) > 1 else np.nan}


def comparison_table(df: pd.DataFrame, schemes: list[str]) -> pd.DataFrame:

    """
    M2 contra M1 em cada esquema, pareado por semente (mesmas partições e mesmos conjuntos de teste).
    diff = M2 - M1. O teste t pareado é exploratório: com poucas sementes tem pouco poder.
    """

    alternative = params["evaluate"]["alternative"]
    rows = []
    for metric in METRICS:
        wide = df.pivot_table(index=["scheme", "seed"], columns="model", values=metric)
        if not {"M1", "M2"} <= set(wide.columns):
            continue
        for scheme in schemes:
            if scheme not in wide.index.get_level_values("scheme"):
                continue
            pair = wide.loc[scheme][["M1", "M2"]].dropna()
            diff = pair["M2"] - pair["M1"]

            row = {"metric": metric, "scheme": scheme, "n_seeds": len(pair),
                   "M1_mean": float(pair["M1"].mean()), "M2_mean": float(pair["M2"].mean()),
                   "diff_mean": float(diff.mean()), "diff_std": float(diff.std(ddof=1)) if len(diff) > 1 else np.nan,
                   "t_statistic": np.nan, "p_value": np.nan, "alternative": alternative}

            if len(pair) > 1 and diff.std(ddof=1) > 0:
                test = stats.ttest_rel(pair["M2"], pair["M1"], alternative=alternative)
                row["t_statistic"], row["p_value"] = float(test.statistic), float(test.pvalue)
            rows.append(row)
    return pd.DataFrame(rows)


def importance_table(runs: list[dict], schemes: list[str]) -> pd.DataFrame:

    """
    Importância dos atributos do Random Forest (média e desvio entre sementes), por esquema.
    """

    rows = []
    for run in runs:
        info = run["record"]["info"]
        if run["model"] != "M1" or "feature_importances" not in info:
            continue
        for name, value in zip(info["feature_names"], info["feature_importances"]):
            rows.append({"scheme": run["scheme"], "seed": run["seed"], "feature": name, "importance": value})

    if not rows:
        return pd.DataFrame()

    g = pd.DataFrame(rows).groupby(["scheme", "feature"], sort=False)["importance"]
    table = g.agg(importance_mean="mean", importance_std=lambda v: v.std(ddof=1) if len(v) > 1 else np.nan).reset_index()
    table["scheme"] = pd.Categorical(table["scheme"], categories=schemes, ordered=True)
    return table.sort_values(["scheme", "importance_mean"], ascending=[True, False]).reset_index(drop=True)


# --------------------------------------------------------------------------- figuras
def plot_performance(summary: pd.DataFrame, schemes: list[str], filepath: Path) -> None:

    """
    Barras de acurácia, F1 macro e AUROC macro por esquema, com o desvio entre sementes.
    """

    models = sorted(summary["model"].unique())
    present = [s for s in schemes if s in set(summary["scheme"])]
    width = 0.36

    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, len(METRICS), figsize=(4.2 * len(METRICS), 3.8), squeeze=False)
        for ax, metric in zip(axes[0], METRICS):
            for k, model in enumerate(models):
                sub = summary[summary["model"] == model].set_index("scheme")
                x = np.array([present.index(s) for s in sub.index if s in present], dtype=float)
                means = np.array([sub.loc[s, f"{metric}_mean"] for s in sub.index if s in present])
                stds = np.nan_to_num(np.array([sub.loc[s, f"{metric}_std"] for s in sub.index if s in present]))
                offset = (k - (len(models) - 1) / 2) * width
                ax.bar(x + offset, means, width * 0.92, color=MODEL_COLORS[model], edgecolor=SURFACE, linewidth=1.5,
                       label=model)
                ax.errorbar(x + offset, means, yerr=stds, fmt="none", ecolor=TEXT_SECONDARY, elinewidth=1, capsize=2)
                for xi, m, s in zip(x + offset, means, stds):
                    ax.text(xi, min(m + s + 0.02, 1.07), f"{m:.2f}", ha="center", va="bottom", fontsize=7, color=TEXT)

            ax.set_xticks(range(len(present)))
            ax.set_xticklabels([f"{s}*" if s in FIXED_PARTITION else s for s in present])
            ax.set_ylim(0, 1.12)
            ax.set_title(METRIC_TITLES[metric], loc="left")
            ax.grid(axis="x", visible=False)

        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.985, 0.995), ncol=len(models), fontsize=8)
        fig.text(0.01, 0.01, "Bars: mean across seeds; whiskers: standard deviation.  * fixed partition: the "
                 "deviation reflects training only.", fontsize=7, color=TEXT_SECONDARY)
        fig.tight_layout(rect=(0, 0.04, 1, 0.94))
        fig.savefig(filepath, dpi=200)
        plt.close(fig)


def plot_confusions(totals: dict, classes: dict, schemes: list[str], filepath: Path) -> None:

    """
    Matrizes de confusão normalizadas por linha (soma das sementes), em uma grade modelo x esquema.
    """

    cmap = LinearSegmentedColormap.from_list("blue_sequential", SEQUENTIAL)
    models = sorted({m for _, m in totals})
    present = [s for s in schemes if any((s, m) in totals for m in models)]

    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(len(models), len(present), figsize=(3.4 * len(present), 3.3 * len(models)),
                                 squeeze=False)
        for i, model in enumerate(models):
            for j, scheme in enumerate(present):
                ax = axes[i][j]
                ax.grid(False)
                if (scheme, model) not in totals:
                    ax.axis("off")
                    continue

                normalized = totals[(scheme, model)][1]
                labels = classes[scheme]
                ax.imshow(normalized, vmin=0, vmax=1, cmap=cmap)
                ax.set_xticks(range(len(labels)))
                ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
                ax.set_yticks(range(len(labels)))
                ax.set_yticklabels(labels, fontsize=8)
                for a in range(len(labels)):
                    for b in range(len(labels)):
                        ax.text(b, a, f"{normalized[a, b]:.2f}", ha="center", va="center", fontsize=8,
                                color="#ffffff" if normalized[a, b] > 0.5 else TEXT)
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.set_title(f"{scheme} · {model}", loc="left")
                if j == 0:
                    ax.set_ylabel("true")
                if i == len(models) - 1:
                    ax.set_xlabel("predicted")

        fig.tight_layout()
        fig.savefig(filepath, dpi=200)
        plt.close(fig)


def plot_learning_curves(runs: list[dict], schemes: list[str], filepath: Path) -> bool:

    """
    Curvas de perda de treino e validação do M2 (uma linha por semente) com a melhor época marcada.
    Devolve False se não houver histórico.
    """

    m2 = [r for r in runs if r["model"] == "M2" and "history" in r["record"]["info"]]
    present = [s for s in schemes if any(r["scheme"] == s for r in m2)]
    if not present:
        return False

    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, len(present), figsize=(3.6 * len(present), 3.4), squeeze=False, sharey=True)
        for ax, scheme in zip(axes[0], present):
            for run in [r for r in m2 if r["scheme"] == scheme]:
                info = run["record"]["info"]
                epochs = np.arange(1, len(info["history"]["val_loss"]) + 1)
                ax.plot(epochs, info["history"]["loss"], color=TEXT_SECONDARY, linewidth=1.2, linestyle="--", alpha=0.6)
                ax.plot(epochs, info["history"]["val_loss"], color=MODEL_COLORS["M1"], linewidth=1.8)
                best = info["best_epoch"]
                ax.plot(best, info["history"]["val_loss"][best - 1], "o", markersize=5, markerfacecolor=SURFACE,
                        markeredgecolor=MODEL_COLORS["M1"], markeredgewidth=1.5)
            ax.set_title(scheme, loc="left")
            ax.set_xlabel("epoch")
            ax.grid(axis="x", visible=False)

        axes[0][0].set_ylabel("loss")
        axes[0][0].plot([], [], color=MODEL_COLORS["M1"], linewidth=1.8, label="validation")
        axes[0][0].plot([], [], color=TEXT_SECONDARY, linewidth=1.2, linestyle="--", label="training")
        axes[0][0].plot([], [], "o", markerfacecolor=SURFACE, markeredgecolor=MODEL_COLORS["M1"], label="best epoch")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.995, 0.995), ncol=3, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(filepath, dpi=200)
        plt.close(fig)
    return True


def plot_importance(importance: pd.DataFrame, schemes: list[str], filepath: Path) -> None:

    """
    Importância dos atributos do M1 por esquema (média e desvio entre sementes), na mesma ordem.
    """

    order = importance.groupby("feature")["importance_mean"].mean().sort_values(ascending=True).index.tolist()
    present = [s for s in schemes if s in set(importance["scheme"])]

    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, len(present), figsize=(3.2 * len(present), 3.6), squeeze=False, sharey=True)
        for ax, scheme in zip(axes[0], present):
            sub = importance[importance["scheme"] == scheme].set_index("feature").reindex(order)
            ax.barh(range(len(order)), sub["importance_mean"], height=0.62, color=MODEL_COLORS["M1"])
            ax.errorbar(sub["importance_mean"], range(len(order)), xerr=sub["importance_std"].fillna(0), fmt="none",
                        ecolor=TEXT_SECONDARY, elinewidth=1, capsize=2)
            ax.set_yticks(range(len(order)))
            ax.set_yticklabels(order, fontsize=8)
            ax.set_title(scheme, loc="left")
            ax.set_xlabel("importance")
            ax.grid(axis="y", visible=False)
            ax.grid(axis="x", visible=True)

        fig.tight_layout()
        fig.savefig(filepath, dpi=200)
        plt.close(fig)


# --------------------------------------------------------------------------- relatório
def build_report(runs_found: int, runs_expected: int, missing: list[str], table: pd.DataFrame,
                 comparison: pd.DataFrame, degradation: pd.DataFrame) -> str:

    """
    Texto legível com a cobertura das execuções, a tabela de desempenho e as comparações.
    """

    lines = [f"Runs evaluated: {runs_found} of {runs_expected} expected"]
    if missing:
        lines.append("\nMissing or discarded runs:")
        lines += [f"  - {item}" for item in missing]

    lines.append("\n\nPerformance (mean ± std across seeds) and leakage (% of test windows):\n")
    lines.append(table.to_string(index=False))

    lines.append("\n\nNotes:")
    lines.append("  - E3 has a fixed partition: its deviation reflects training only (partition_varies = False).")
    lines.append("  - E4 has no Normal class (n_classes = 3): compare with E1-E3 with this in mind.")

    if not comparison.empty:
        lines.append("\n\nM2 vs M1, paired by seed (diff = M2 - M1; p-values are exploratory):\n")
        lines.append(comparison.round(4).to_string(index=False))

    if not degradation.empty:
        lines.append("\n\nDrop relative to E1 (E1 - scheme), paired by seed; 'M2 - M1' rows compare the drops:\n")
        lines.append(degradation.round(4).to_string(index=False))

    return "\n".join(lines) + "\n"


def main():

    logger.info("starting model evaluation")

    artifacts_directory = Path(params["infra"]["artifacts_directory"])
    metrics_directory = Path(params["infra"]["metrics_directory"])
    preprocess_directory = Path(params["infra"]["preprocess_directory"])

    schemes, seeds, models = params["train"]["schemes"], params["train"]["seeds"], params["train"]["models"]

    if metrics_directory.exists():
        shutil.rmtree(metrics_directory)

    metrics_directory.mkdir(parents=True)

    runs, missing = load_runs(artifacts_directory, schemes, models, seeds)
    expected = len(schemes) * len(seeds) * len(models)

    runs = check_runs(runs)
    if not runs:
        logger.error("no valid runs found, evaluation aborted!")
        return

    found = {f"{r['scheme']} {r['model']} seed={r['seed']}" for r in runs}
    discarded = [f"{s} {m} seed={d} (discarded: invalid or inconsistent)" for s in schemes for d in seeds for m in models
                 if f"{s} {m} seed={d}" not in found and f"{s} {m} seed={d}" not in missing]

    audit = load_audit(preprocess_directory)
    df, confusions, classes = score_runs(runs, audit)

    # Performance
    summary = summarize(df, schemes)
    table = format_table(summary)

    df.to_csv(metrics_directory / "runs.csv", index=False)
    summary.to_csv(metrics_directory / "summary.csv", index=False)
    table.to_csv(metrics_directory / "summary_table.csv", index=False)

    # Confusion matrices and per-class metrics
    totals = confusion_tables(confusions, classes, metrics_directory / "confusion")
    per_class_table(confusions, classes, schemes).to_csv(metrics_directory / "per_class.csv", index=False)

    # Comparisons between schemes (H1, H2) and between models
    degradation = degradation_table(df, schemes)
    comparison = comparison_table(df, schemes)
    if not degradation.empty:
        degradation.to_csv(metrics_directory / "degradation.csv", index=False)
    if not comparison.empty:
        comparison.to_csv(metrics_directory / "model_comparison.csv", index=False)

    # Training diagnostics
    training = df[["scheme", "model", "seed", "n_fit", "n_val", "n_test", "seconds", "best_epoch", "epochs_run", "n_params"]].copy()
    training[["best_epoch", "epochs_run", "n_params"]] = training[["best_epoch", "epochs_run", "n_params"]].astype("Int64")
    training.to_csv(metrics_directory / "training_summary.csv", index=False)

    importance = importance_table(runs, schemes)
    if not importance.empty:
        importance.to_csv(metrics_directory / "m1_feature_importance.csv", index=False)

    # Figures
    plot_performance(summary, schemes, metrics_directory / "performance_by_scheme.png")
    plot_confusions(totals, classes, schemes, metrics_directory / "confusion_matrices.png")
    if not plot_learning_curves(runs, schemes, metrics_directory / "learning_curves_m2.png"):
        logger.warning("no M2 history found, learning curves skipped")
    if not importance.empty:
        plot_importance(importance, schemes, metrics_directory / "m1_feature_importance.png")

    report = build_report(len(runs), expected, missing + discarded, table, comparison, degradation)
    (metrics_directory / "evaluation_summary.txt").write_text(report, encoding="utf-8")

    logger.info(f"{len(runs)} of {expected} runs evaluated, results saved in {metrics_directory}")
    logger.info("Model evaluation completed!")


if __name__ == "__main__":
    main()