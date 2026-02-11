"""
Root entry point for TraceFlow-AML.

Usage:
  # benchmark mode
  python main.py --data data/raw --benchmark

  # single-model
  python main.py --data data/raw --model cheb --epochs 100 --lr 0.005
"""

import argparse
import os
import sys

# --------------------------------------------------
# Ensure repo root is on PYTHONPATH
# --------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# --------------------------------------------------
# Imports
# --------------------------------------------------
import torch
import pandas as pd

from src.loader import load_data, data_to_pyg
from src.train import train, test
import src.utils as u
from models.models import get_model


# --------------------------------------------------
# CLI
# --------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="TraceFlow-AML")

    parser.add_argument("--data", type=str, default="data/test",
                        help="Path to data directory (CSV files)")
    parser.add_argument("--model", type=str, default="cheb",
                        choices=["gcn", "gat", "sage", "cheb", "gatv2", "custom_gat", "transformer"],
                        help="Model to train (single-model mode)")
    parser.add_argument("--benchmark", action="store_true",
                        help="Run benchmark across multiple models")

    # training hyperparams (CLI overrides config.yaml)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--hidden", type=int, default=None)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--heads", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--cheb_k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)

    return parser.parse_args()


# --------------------------------------------------
# Config merge
# --------------------------------------------------
def merge_config(cli_args):
    cfg = u.get_config("config.yaml")

    # CLI wins over config
    for k, v in vars(cli_args).items():
        if v is None and k in cfg:
            setattr(cli_args, k, cfg[k])

    # hard defaults if still missing
    cli_args.epochs = int(getattr(cli_args, "epochs", cfg.get("epochs", 100)))
    cli_args.lr = float(getattr(cli_args, "lr", cfg.get("lr", 0.005)))
    cli_args.weight_decay = float(getattr(cli_args, "weight_decay", cfg.get("weight_decay", 5e-4)))
    cli_args.hidden = int(getattr(cli_args, "hidden", cfg.get("hidden_units", 128)))
    cli_args.layers = int(getattr(cli_args, "layers", cfg.get("num_layers", 3)))
    cli_args.heads = int(getattr(cli_args, "heads", 2))
    cli_args.dropout = float(getattr(cli_args, "dropout", 0.6))
    cli_args.cheb_k = int(getattr(cli_args, "cheb_k", 3))
    cli_args.seed = int(getattr(cli_args, "seed", 42))

    return cli_args


# --------------------------------------------------
# Model builder
# --------------------------------------------------
def build_model_for_data(name: str, data, args):
    in_channels = int(data.num_node_features)
    out_channels = int(data.y.max().item()) + 1  # must be >= 2

    return get_model(
        name=name,
        in_channels=in_channels,
        hidden_channels=args.hidden,
        out_channels=out_channels,
        num_layers=args.layers,
        heads=args.heads,
        dropout=args.dropout,
        cheb_K=args.cheb_k,
    )


# --------------------------------------------------
# Main
# --------------------------------------------------
def main():
    cli = parse_args()
    args = merge_config(cli)

    # reproducibility
    u.seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ----------------------------
    # Load data
    # ----------------------------
    print("Loading dataset from:", args.data)
    features_df, edges_df, classes_df = load_data(args.data)

    # 🔴 IMPORTANT FIX: pass classes_df into data_to_pyg
    data = data_to_pyg(features_df, edges_df, classes_df=classes_df)
    data = data.to(device)

    print(
        f"Nodes: {data.num_nodes}, "
        f"Edges: {data.num_edges}, "
        f"Node-features: {data.num_node_features}"
    )

    # sanity check
    unique_labels, counts = torch.unique(data.y, return_counts=True)
    print("Label distribution:", dict(zip(unique_labels.tolist(), counts.tolist())))

    train_args = {
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "epochs": args.epochs,
        "use_focal": True,
        "focal_gamma": 2.0,
        "early_stop_patience": 50,
    }

    # ----------------------------
    # Benchmark mode
    # ----------------------------
    if args.benchmark:
        print("Running benchmark across models...")
        models_to_try = ["gcn", "gat", "sage", "cheb", "gatv2", "custom_gat", "transformer"]
        results = []

        for name in models_to_try:
            print("-" * 60)
            print(f"Training model: {name}")

            model = build_model_for_data(name, data, args).to(device)
            trained = train(train_args, model, data)
            test(trained, data)

            metrics = u.compute_metrics(trained, name, data, None)
            results.append(metrics)

        out_csv = os.path.join(args.data, "metrics_benchmark.csv")
        pd.DataFrame(results).to_csv(out_csv, index=False)
        print("Benchmark results saved to:", out_csv)

    # ----------------------------
    # Single model
    # ----------------------------
    else:
        print(f"Single-model mode → {args.model}")
        model = build_model_for_data(args.model, data, args).to(device)
        print(model)

        trained = train(train_args, model, data)
        acc = test(trained, data)
        print(f"Final test accuracy: {acc * 100:.2f}%")

        os.makedirs("saved_models", exist_ok=True)
        save_path = os.path.join("saved_models", f"{args.model}.pt")
        torch.save(trained.state_dict(), save_path)
        print("Saved model to:", save_path)


# --------------------------------------------------
if __name__ == "__main__":
    main()
