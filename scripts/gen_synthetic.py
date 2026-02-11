#!/usr/bin/env python3
"""
gen_synthetic.py

Generate a synthetic "smurfing" graph (small), useful for frontend testing and unit tests.

Outputs:
 - nodes CSV (Wallet_ID,label) where label in {'illicit','licit','unknown'}
 - edges CSV (Source_Wallet_ID,Dest_Wallet_ID,Timestamp,Amount,Token_Type)
 - optionally synthetic_small.graphml

Usage:
    python scripts/gen_synthetic.py --out data/test --n_sources 2 --fanout 8 --fanin 4 --noise 50
"""

import argparse
import os
import random
import csv
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict
import pandas as pd
import networkx as nx
import numpy as np

TOKEN_TYPES = ["BTC", "ETH", "USDT"]

def generate_smurf_pattern(source_id, start_ts, fanout, fanin, depth=2, base_amount=1000.0):
    """
    Returns list of nodes and list of edges representing:
      source -> many mules (fanout)
      mules -> intermediate (optional multi-hop)
      intermediates -> collectors (fanin)
    Includes slight peeling (reducing amount) per hop.
    """
    nodes = set()
    edges = []
    # create mule nodes
    mules = [f"{source_id}_m{i}" for i in range(fanout)]
    collectors = [f"{source_id}_c{i}" for i in range(fanin)]

    nodes.update(mules)
    nodes.update(collectors)
    nodes.add(source_id)

    # timestamps spaced by minutes
    ts = start_ts
    # source -> mules (small amounts)
    for m in mules:
        amt = round(base_amount / (fanout * random.uniform(1.0, 2.5)), 6)
        token = random.choice(TOKEN_TYPES)
        edges.append((source_id, m, int(ts.timestamp()), amt, token))
        ts += timedelta(seconds=random.randint(30, 300))

    # mules -> intermediates (maybe 1 or 2 hops)
    intermediates = []
    for i, m in enumerate(mules):
        # each mule pays to 1 or 2 intermediates
        k = random.choice([1, 2])
        for j in range(k):
            inter = f"{source_id}_i{random.randint(0, max(1, fanout//3))}"
            intermediates.append(inter)
            amt = round(random.uniform(0.5, 0.95) * next(e[3] for e in edges if e[1] == m), 6)
            token = random.choice(TOKEN_TYPES)
            edges.append((m, inter, int(ts.timestamp()), amt, token))
            ts += timedelta(seconds=random.randint(30, 600))
    nodes.update(intermediates)

    # intermediates -> collectors (convergence)
    for inter in set(intermediates):
        # pick 1 collector
        c = random.choice(collectors)
        amt = round(random.uniform(0.3, 0.99) * sum(e[3] for e in edges if e[1] == inter), 6)
        token = random.choice(TOKEN_TYPES)
        edges.append((inter, c, int(ts.timestamp()), amt, token))
        ts += timedelta(seconds=random.randint(60, 600))

    return nodes, edges

def generate_synthetic(out_dir: Path, n_sources=2, fanout=8, fanin=4, noise_edges=50, start_date=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    if start_date is None:
        start_date = datetime.utcnow()

    all_nodes = set()
    all_edges = []
    labels = {}  # wallet_id -> label

    # create a handful of illicit sources (seed wallets)
    for s in range(n_sources):
        source_id = f"seed_{s}"
        labels[source_id] = "illicit"
        nodes, edges = generate_smurf_pattern(source_id, start_date + timedelta(minutes=10*s), fanout, fanin)
        for n in nodes:
            all_nodes.add(n)
            if n not in labels:
                labels[n] = "unknown"  # default: unknown until collectors/others set to licit
        all_edges.extend(edges)

    # collectors -> mark some collectors as licit (or unknown)
    # find collectors by pattern '_c' in id
    collectors = [n for n in all_nodes if "_c" in n]
    for c in collectors:
        if random.random() < 0.5:
            labels[c] = "licit"
        else:
            labels[c] = "unknown"

    # Add some noise wallets (legit activity)
    noise_nodes = [f"noise_{i}" for i in range(max(10, noise_edges // 2))]
    for n in noise_nodes:
        all_nodes.add(n)
        labels[n] = "licit"

    # Random noise edges between noise nodes and random mules
    current_ts = int(start_date.timestamp()) + 10000
    for i in range(noise_edges):
        src = random.choice(list(all_nodes))
        dst = random.choice(list(all_nodes))
        if src == dst:
            continue
        amt = round(random.uniform(0.1, 5000), 6)
        token = random.choice(TOKEN_TYPES)
        current_ts += random.randint(10, 1000)
        all_edges.append((src, dst, current_ts, amt, token))

    # Build node dataframe
    node_rows = []
    for node in sorted(all_nodes):
        node_rows.append({"Wallet_ID": node, "label": labels.get(node, "unknown")})
    nodes_df = pd.DataFrame(node_rows)

    # Build edge dataframe
    edges_df = pd.DataFrame(all_edges, columns=["Source_Wallet_ID", "Dest_Wallet_ID", "Timestamp", "Amount", "Token_Type"])

    # Save CSVs
    nodes_csv = out_dir / "synthetic_small_nodes.csv"
    edges_csv = out_dir / "synthetic_small_edges.csv"
    nodes_df.to_csv(nodes_csv, index=False)
    edges_df.to_csv(edges_csv, index=False)
    print(f"Saved nodes -> {nodes_csv}, edges -> {edges_csv}")

    # Also write GraphML for visualization convenience
    G = nx.DiGraph()
    for n in all_nodes:
        G.add_node(n, label=labels.get(n, "unknown"))
    for s,d,t,amt,token in all_edges:
        G.add_edge(s, d, timestamp=int(t), amount=float(amt), token=token)
    graphml_path = out_dir / "synthetic_small.graphml"
    nx.write_graphml(G, graphml_path)
    print(f"Saved graphml -> {graphml_path}")

    return nodes_csv, edges_csv, graphml_path

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic smurfing graphs for testing")
    parser.add_argument("--out", type=str, default="data/test", help="Output folder")
    parser.add_argument("--n_sources", type=int, default=2, help="Number of illicit seed sources")
    parser.add_argument("--fanout", type=int, default=8, help="Number of mules (fan-out) per source")
    parser.add_argument("--fanin", type=int, default=4, help="Number of collectors (fan-in) per source")
    parser.add_argument("--noise", type=int, default=50, help="Number of random noise edges to add")
    args = parser.parse_args()

    out_dir = Path(args.out)
    generate_synthetic(out_dir, n_sources=args.n_sources, fanout=args.fanout, fanin=args.fanin, noise_edges=args.noise)

if __name__ == "__main__":
    main()
