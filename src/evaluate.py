# src/evaluate.py
"""
Evaluation helpers: precision/recall/f1, PR-AUC, Precision@K, export metrics CSV.
"""
from typing import Dict, Any
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, f1_score, average_precision_score
import torch

def compute_node_metrics(model, name: str, data, pos_label: int = 1) -> Dict[str, Any]:
    """
    Returns dict with Precision (illicit), Recall (illicit), F1 (illicit), F1_micro, PR_AUC
    """
    model.eval()
    with torch.no_grad():
        out, _ = model((data.x, data.edge_index))
        probs = torch.softmax(out, dim=1)[:, pos_label].cpu().numpy()
        preds = out.argmax(dim=1).cpu().numpy()
        y_true = data.y.cpu().numpy()

    mask = (y_true >= 0)  # only consider labeled nodes
    if mask.sum() == 0:
        return {"model": name, "Precision": np.nan, "Recall": np.nan, "F1": np.nan, "F1 Micro AVG": np.nan, "PR-AUC": np.nan}

    y_true_masked = y_true[mask]
    preds_masked = preds[mask]
    probs_masked = probs[mask]

    prec, rec, f1, _ = precision_recall_fscore_support(y_true_masked, preds_masked, average='binary', pos_label=pos_label)
    f1_micro = f1_score(y_true_masked, preds_masked, average='micro')
    try:
        pr_auc = average_precision_score((y_true_masked == pos_label).astype(int), probs_masked)
    except Exception:
        pr_auc = np.nan

    return {"model": name, "Precision": float(prec), "Recall": float(rec), "F1": float(f1), "F1 Micro AVG": float(f1_micro), "PR-AUC": float(pr_auc)}


def precision_at_k(probs: np.ndarray, labels: np.ndarray, k: int = 100, pos_label: int = 1) -> float:
    """
    Returns precision among top-k highest scoring nodes.
    """
    idx_sorted = np.argsort(probs)[::-1]
    topk = idx_sorted[:k]
    return float((labels[topk] == pos_label).sum()) / max(1, len(topk))


def save_metrics_csv(metrics_list: list, out_path: str):
    df = pd.DataFrame(metrics_list)
    df.to_csv(out_path, index=False)
    print(f"Saved metrics to {out_path}")
