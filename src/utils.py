# src/utils.py
"""
Utility functions: seeding, config loading, plotting helpers, compute_metrics adapter used by main.py
"""
import os
import random
import yaml
import numpy as np
import torch
import matplotlib.pyplot as plt
from argparse import Namespace

from sklearn.metrics import precision_recall_fscore_support, f1_score

class AttributeDict(dict):
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_config(path: str = "config.yaml"):
    if not os.path.exists(path):
        return AttributeDict({})
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return AttributeDict(cfg)

def accuracy(pred_y, y):
    return ((pred_y == y).sum() / len(y)).item()

def compute_metrics(model, name, data, df=None):
    """
    Adapter used by older main.py code. Returns a dict (model, Precision, Recall, F1, F1 Micro AVG)
    """
    model.eval()
    with torch.no_grad():
        out, _ = model((data.x, data.edge_index))
        _, y_pred = out.to("cpu").max(dim=1)
        y_true = data.y.to("cpu")
    # mask to test set
    mask = getattr(data, "test_mask", None)
    if mask is None:
        mask = torch.ones_like(y_true, dtype=torch.bool)
    try:
        prec, rec, f1, _ = precision_recall_fscore_support(y_true[mask], y_pred[mask], average='binary', pos_label=0)
        f1_micro = f1_score(y_true[mask], y_pred[mask], average='micro')
    except Exception:
        # fallback if binary not possible
        prec, rec, f1 = 0.0, 0.0, 0.0
        f1_micro = 0.0

    return {'model': name, 'Precision': np.round(prec, 3), 'Recall': np.round(rec, 3), 'F1': np.round(f1, 3), 'F1 Micro AVG': np.round(f1_micro, 3)}

def plot_results(df):
    if df is None or df.empty:
        print("No metrics to plot")
        return
    labels = df['model'].to_numpy()
    precision = df['Precision'].to_numpy()
    recall = df['Recall'].to_numpy()
    f1 = df['F1'].to_numpy()
    f1_micro = df['F1 Micro AVG'].to_numpy()

    x = np.arange(len(labels))
    width = 0.15
    _, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x - width/2, precision, width, label='Precision')
    ax.bar(x + width/2, recall, width, label='Recall')
    ax.bar(x - (3/2)*width, f1, width, label='F1')
    ax.bar(x + (3/2)*width, f1_micro, width, label='F1 Micro AVG')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.legend()
    plt.tight_layout()
    plt.show()

def aggregate_plot(df):
    if df is None or df.empty:
        return
    labels = df['model'].to_numpy()
    f1 = df['F1'].to_numpy()
    maf1 = df['F1 Micro AVG'].to_numpy()
    x = np.arange(len(labels))
    width = 0.55
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.bar(x, f1, width, label='F1 Score')
    ax.bar(x , maf1, width, label='M.A. F1 Score', bottom=f1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90)
    ax.legend()
    plt.tight_layout()
    plt.show()
