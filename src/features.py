# src/features.py
"""
Feature engineering helpers:
 - fanout/fanin motif detector
 - small_amount_fraction
 - compute pagerank (networkx)
 - helper to append features to Data or node dataframe
"""
from typing import Tuple, Dict, List
import pandas as pd
import numpy as np
import networkx as nx
import torch
from collections import Counter, defaultdict

SMALL_AMOUNT_QUANTILE = 0.1  # tunable


def compute_basic_structural_features(edges_df: pd.DataFrame, amount_col: str = "Amount") -> pd.DataFrame:
    """
    Given an edges dataframe with Source_Wallet_ID and Dest_Wallet_ID and Amount,
    return a node-level dataframe with aggregated features: in_deg, out_deg, in_sum, out_sum, small_frac_out.
    """
    src_col = [c for c in edges_df.columns if "source" in c.lower() or "from" in c.lower()][0]
    dst_col = [c for c in edges_df.columns if "dest" in c.lower() or "to" in c.lower()][0]
    amount_col_real = amount_col if amount_col in edges_df.columns else [c for c in edges_df.columns if "amount" in c.lower()][0]

    nodes = set(edges_df[src_col].astype(str).tolist()) | set(edges_df[dst_col].astype(str).tolist())
    rows = {nid: {"Wallet_ID": nid, "in_deg": 0, "out_deg": 0, "in_sum": 0.0, "out_sum": 0.0, "small_out_frac": 0.0} for nid in nodes}

    # compute small-amount threshold
    amounts = edges_df[amount_col_real].dropna().astype(float)
    if len(amounts) == 0:
        small_thr = 0.0
    else:
        small_thr = float(np.quantile(amounts, SMALL_AMOUNT_QUANTILE))

    small_out_counts = defaultdict(int)
    out_counts = defaultdict(int)

    for _, row in edges_df.iterrows():
        s = str(row[src_col]); d = str(row[dst_col])
        amt = float(row[amount_col_real]) if not pd.isna(row[amount_col_real]) else 0.0
        rows[s]["out_deg"] += 1
        rows[s]["out_sum"] += amt
        rows[d]["in_deg"] += 1
        rows[d]["in_sum"] += amt
        out_counts[s] += 1
        if amt <= small_thr:
            small_out_counts[s] += 1

    for nid in rows:
        rows[nid]["small_out_frac"] = small_out_counts[nid] / max(1, out_counts[nid])

    df = pd.DataFrame(list(rows.values()))
    return df


def detect_fanout_fanin(edges_df: pd.DataFrame, fanout_min: int = 4, fanin_min: int = 3, small_amount_quantile: float = 0.1, time_window_secs: int = None) -> pd.DataFrame:
    """
    Approximate detector for smurfing-like fanout -> fanin structure.
    Returns candidate source nodes with counters for fanout and convergence_count.

    Produces DataFrame with columns: Wallet_ID, fanout_count, converge_count, small_fraction_out
    """
    src_col = [c for c in edges_df.columns if "source" in c.lower() or "from" in c.lower()][0]
    dst_col = [c for c in edges_df.columns if "dest" in c.lower() or "to" in c.lower()][0]
    amount_col = [c for c in edges_df.columns if "amount" in c.lower()][0]

    # compute small amount threshold
    amounts = edges_df[amount_col].dropna().astype(float)
    thr = float(np.quantile(amounts, small_amount_quantile)) if len(amounts) > 0 else 0.0

    # build adjacency per time bucket (optionally)
    outs = defaultdict(list)  # source -> list of dests (recent)
    edges_iter = edges_df.to_dict("records")
    for e in edges_iter:
        s = str(e[src_col]); d = str(e[dst_col]); amt = float(e[amount_col]) if not pd.isna(e[amount_col]) else 0.0
        if amt <= thr:
            outs[s].append(d)

    results = []
    for s, dests in outs.items():
        unique_mules = set(dests)
        if len(unique_mules) < fanout_min:
            continue
        # see if these mules later send to a small set of collectors
        second_level = []
        for mule in unique_mules:
            # find rows where mule is source
            rows = edges_df[edges_df[src_col].astype(str) == mule]
            for _, r in rows.iterrows():
                second_level.append(str(r[dst_col]))
        counts = Counter(second_level)
        convergence_nodes = [n for n, c in counts.items() if c >= fanin_min]
        if convergence_nodes:
            results.append({
                "Wallet_ID": s,
                "fanout_count": len(unique_mules),
                "converge_count": len(convergence_nodes),
                "small_fraction_out": len(dests) / max(1, len(edges_df[edges_df[src_col].astype(str) == s])),
                "top_convergence": ",".join(convergence_nodes[:5])
            })
    return pd.DataFrame(results)


def merge_node_features(df_nodes: pd.DataFrame, engineered: pd.DataFrame) -> pd.DataFrame:
    """
    Left-join engineered features into df_nodes on Wallet_ID (or txId fallback).
    """
    left_on = "Wallet_ID" if "Wallet_ID" in df_nodes.columns else df_nodes.columns[0]
    merged = df_nodes.merge(engineered, left_on=left_on, right_on="Wallet_ID", how="left")
    # fillna numeric with zeros
    for c in merged.columns:
        if merged[c].dtype.kind in "fiu" and merged[c].isna().any():
            merged[c] = merged[c].fillna(0)
    return merged
