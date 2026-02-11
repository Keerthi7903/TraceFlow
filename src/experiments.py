# src/experiments.py
"""
Simple experiment runner to grid-search small hyperparameters and save metrics.
This is minimal and intended for local experimentation only.
"""
import os
from models.models import get_model
from src.loader import load_data, data_to_pyg
from train import train, test
from src.evaluate import compute_node_metrics, save_metrics_csv
import torch
import itertools
from datetime import datetime

def run_grid(data_dir="data/test", out_dir="experiments/runs", grid=None):
    if grid is None:
        grid = {
            "model": ["cheb", "sage", "transformer"],
            "hidden": [64, 128],
            "lr": [0.005, 0.001],
            "layers": [2, 3]
        }
    param_names = list(grid.keys())
    combos = list(itertools.product(*(grid[k] for k in param_names)))
    os.makedirs(out_dir, exist_ok=True)
    df_nodes, df_edges, df_classes = load_data(data_dir)
    data = data_to_pyg(df_nodes, df_edges)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = data.to(device)
    results = []
    for combo in combos:
        params = dict(zip(param_names, combo))
        model_name = params["model"]
        hidden = params["hidden"]
        lr = params["lr"]
        layers = params["layers"]
        print("Running:", params)
        model = get_model(model_name, data.num_node_features, hidden, int(data.y.max().item())+1, num_layers=layers).to(device)
        train_args = {"lr": lr, "weight_decay": 5e-4, "epochs": 30, "save_path": None}
        trained = train(train_args, model, data)
        acc = test(trained, data)
        metrics = compute_node_metrics(trained, f"{model_name}-h{hidden}-l{layers}-lr{lr}", data)
        metrics["test_acc"] = float(acc)
        metrics.update(params)
        results.append(metrics)
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    out_csv = os.path.join(out_dir, f"grid_{timestamp}.csv")
    save_metrics_csv(results, out_csv)
    return out_csv
