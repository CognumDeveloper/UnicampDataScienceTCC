import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score


def macro_auroc_ovr(y_true: np.ndarray, proba: np.ndarray) -> float:
    
    """
    Média das AUROC um-contra-todos por classe. Classes sem positivos ou sem negativos no teste
    são ignoradas (e a média é feita sobre as demais).
    """

    aucs = []
    
    for c in range(proba.shape[1]):
        pos = y_true == c
        if pos.sum() == 0 or pos.sum() == len(y_true):
            continue
        aucs.append(roc_auc_score(pos.astype(int), proba[:, c]))

    return float(np.mean(aucs)) if aucs else float("nan")


def per_class_from_confusion(confusion) -> dict:

    """
    Precisão, revocação e F1 de cada classe a partir de uma matriz de confusão (linhas = verdadeira,
    colunas = prevista). Classe sem janelas no teste (suporte 0) fica com NaN nas três métricas,
    o mesmo critério do F1 macro (só classes presentes no teste).
    """

    cm = np.asarray(confusion, dtype=float)
    tp = np.diag(cm)
    support, predicted = cm.sum(axis=1), cm.sum(axis=0)

    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)

    absent = support == 0
    precision[absent], recall[absent], f1[absent] = np.nan, np.nan, np.nan
    return {"precision": precision, "recall": recall, "f1": f1, "support": support}


def evaluate(y_true: np.ndarray, proba: np.ndarray) -> dict:
    
    n_classes = proba.shape[1]
    y_pred = proba.argmax(axis=1)
    labels = np.arange(n_classes)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        # F1 macro sobre as classes presentes no teste (mesmo critério da AUROC)
        "f1_macro": float(f1_score(y_true, y_pred, labels=np.unique(y_true), average="macro", zero_division=0)),
        "auroc_macro": macro_auroc_ovr(y_true, proba),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }