# src/loader.py
"""
Data loading utilities for TraceFlow-AML.

Functions:
 - load_data(data_path, noAgg=False) -> (features_df, edges_df, classes_df_or_None)
 - data_to_pyg(features_df, edges_df, classes_df=None, seed=42) -> torch_geometric.data.Data

Behavior:
 - Accepts several common filenames for features/edges/classes (Elliptic dataset layout).
 - Maps class encodings into {-1,0,1} where -1 = unknown, 0 = licit, 1 = illicit.
 - Creates stratified train/val/test masks that try to include illicit nodes in each split.
"""

from typing import Tuple, Optional
import os
import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data

# -------------------------
# Helpers: file detection
# -------------------------
def _find_file(data_path: str, candidates):
    for name in candidates:
        p = os.path.join(data_path, name)
        if os.path.exists(p):
            return p
    return None

def load_data(data_path: str, noAgg: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Load dataset CSVs from data_path.
    Returns (features_df, edges_df, classes_df_or_None).
    """
    feat_candidates = [
        "elliptic_txs_features.csv",
        "features.csv",
        "nodes.csv",
        "node_features.csv",
        "transactions.csv",
    ]
    edge_candidates = [
        "elliptic_txs_edgelist.csv",
        "elliptic_txs_edgelist.csv.gz",
        "edgelist.csv",
        "edges.csv",
        "edge_list.csv",
        "transactions_edgelist.csv",
    ]
    class_candidates = [
        "elliptic_txs_classes.csv",
        "classes.csv",
        "node_classes.csv",
        "labels.csv",
    ]

    feat_file = _find_file(data_path, feat_candidates)
    edge_file = _find_file(data_path, edge_candidates)
    class_file = _find_file(data_path, class_candidates)

    if feat_file is None or edge_file is None:
        raise FileNotFoundError(
            f"Could not find features or edges in {data_path}. "
            f"Tried feature names: {feat_candidates} and edge names: {edge_candidates}"
        )

    # Read CSVs (let pandas infer compression)
    features = pd.read_csv(feat_file)
    edges = pd.read_csv(edge_file)
    classes = None
    if class_file:
        classes = pd.read_csv(class_file)
        print(f"Loaded separate classes CSV: {os.path.basename(class_file)}")

    # normalize column names (strip only; keep original casing for detection heuristics)
    features.columns = [c.strip() for c in features.columns]
    edges.columns = [c.strip() for c in edges.columns]
    if classes is not None:
        classes.columns = [c.strip() for c in classes.columns]

    return features, edges, classes


# -------------------------
# Helpers: column detection
# -------------------------
def _detect_id_column(df: pd.DataFrame, prefer=None) -> str:
    if prefer is None:
        prefer = ["txId", "txid", "id", "node", "transactionId", "tx_id"]
    cols = df.columns.tolist()
    for p in prefer:
        for c in cols:
            if c.lower() == p.lower():
                return c
    # fallback common names
    for c in cols:
        if c.lower() in ("txid", "id", "node", "transactionid", "tx_id"):
            return c
    # fallback to first column
    return cols[0]

def _detect_edge_cols(edges_df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    src_candidates = ["src", "source", "from", "txid1", "sender"]
    dst_candidates = ["dst", "dest", "to", "txid2", "recipient", "target"]

    src, dst = None, None
    for c in edges_df.columns:
        if src is None and c.lower() in src_candidates:
            src = c
        if dst is None and c.lower() in dst_candidates:
            dst = c

    if src is None or dst is None:
        # fallback: use first two columns if available
        cols = list(edges_df.columns)
        if len(cols) >= 2:
            src, dst = cols[0], cols[1]
        else:
            return None, None
    return src, dst


# -------------------------
# Class mapping heuristics
# -------------------------
def _map_class_values(raw_series: pd.Series) -> pd.Series:
    """
    Map arbitrary class encodings into {-1, 0, 1}.
      -1 : unknown / unlabeled
       0 : licit / clean
       1 : illicit / fraud
    Heuristics handle numeric (1/2, 0/1/2) and string labels.
    """
    s = raw_series.fillna(-999).copy()

    # first try numeric cast
    try:
        numeric = pd.to_numeric(s, errors="coerce")
        if numeric.notna().all():
            unique_vals = set(int(v) for v in numeric.unique().tolist())
            # Elliptic original: 1 -> licit, 2 -> illicit
            if unique_vals.issubset({1, 2}):
                return s.map(lambda x: 0 if int(x) == 1 else 1).astype(int)
            # if 0,1,2 -> map 0->-1, 1->0, 2->1
            if unique_vals.issuperset({0}) and unique_vals.issubset({0, 1, 2}):
                return s.map(lambda x: -1 if int(x) == 0 else (0 if int(x) == 1 else 1)).astype(int)
            # if already -1/0/1
            if unique_vals.issubset({-1, 0, 1}):
                return s.astype(int)
    except Exception:
        pass

    # string labels
    lowered = s.astype(str).str.strip().str.lower()
    def map_str(v: str) -> int:
        if v in ("-1", "-1.0", "nan", "none", "unknown", "unlabeled", "na", "null"):
            return -1
        if any(k in v for k in ("illicit", "fraud", "criminal", "risky", "suspicious", "scam")):
            return 1
        if any(k in v for k in ("licit", "clean", "legit", "normal", "benign")):
            return 0
        # numeric-like strings
        try:
            iv = int(float(v))
            if iv == 2:
                return 1
            if iv == 1:
                return 0
            if iv == 0:
                return -1
        except Exception:
            pass
        # default unknown
        return -1

    return lowered.map(map_str).astype(int)


# -------------------------
# Main converter
# -------------------------
def data_to_pyg(
    features_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    classes_df: Optional[pd.DataFrame] = None,
    seed: int = 42,
) -> Data:
    """
    Convert features & edges (and optional classes_df) into a torch_geometric.data.Data object.

    Returns Data with attributes:
      x, edge_index, y, train_mask, val_mask, test_mask, num_node_features
    """

    # reproducible shuffling
    np.random.seed(seed)
    torch.manual_seed(seed)

    # detect id / edge columns
    id_col = _detect_id_column(features_df)
    src_col, dst_col = _detect_edge_cols(edges_df)
    if src_col is None or dst_col is None:
        raise RuntimeError("Could not detect source/destination columns in edges file")

    # node id list and mapping to index
    node_ids = features_df[id_col].astype(str).tolist()
    id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    n_nodes = len(node_ids)

    # build node feature matrix (exclude id & class-like columns)
    exclude = {id_col}
    candidate_numeric_cols = []
    for c in features_df.columns:
        if c in exclude:
            continue
        # do not include obvious class columns
        if c.lower() in ("class", "label", "txclass", "type", "is_illicit"):
            continue
        if pd.api.types.is_numeric_dtype(features_df[c]):
            candidate_numeric_cols.append(c)

    if len(candidate_numeric_cols) == 0:
        # fallback: use all columns except id and class-likes
        candidate_numeric_cols = [c for c in features_df.columns if c not in exclude and c.lower() not in ("class", "label", "txclass", "type", "is_illicit")]

    if len(candidate_numeric_cols) == 0:
        raise RuntimeError("No feature columns detected in features_df")

    x_np = features_df[candidate_numeric_cols].fillna(0).to_numpy(dtype=np.float32)
    x = torch.from_numpy(x_np)

    # build edge_index (filter edges to nodes that exist in features)
    src_series = edges_df[src_col].astype(str)
    dst_series = edges_df[dst_col].astype(str)

    src_idx = []
    dst_idx = []
    for s, d in zip(src_series, dst_series):
        if s in id_to_idx and d in id_to_idx:
            src_idx.append(id_to_idx[s])
            dst_idx.append(id_to_idx[d])
    if len(src_idx) == 0:
        # allow empty edge_index but warn
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    else:
        edge_index = torch.tensor([src_idx, dst_idx], dtype=torch.long)

    # initialize labels to unknown (-1)
    y = torch.full((n_nodes,), -1, dtype=torch.long)

    # detect class column inside features_df
    class_col = None
    for c in features_df.columns:
        if c.lower() in ("class", "label", "txclass", "type", "is_illicit"):
            class_col = c
            break

    if class_col is not None:
        # map and assign
        mapped = _map_class_values(features_df[class_col])
        y = torch.from_numpy(mapped.to_numpy()).long()
    elif classes_df is not None:
        # use external classes_df: merge by id
        cls_id_col = _detect_id_column(classes_df)
        # pick class column in classes_df
        cls_col = None
        for c in classes_df.columns:
            if c.lower() in ("class", "label", "txclass", "type"):
                cls_col = c
                break
        if cls_col is None:
            # fallback to second column if first is id
            cols = list(classes_df.columns)
            if len(cols) >= 2:
                cls_col = cols[1]
            else:
                raise RuntimeError("Could not detect class column in classes_df")

        # ensure id column strings
        classes_df = classes_df.copy()
        classes_df[cls_id_col] = classes_df[cls_id_col].astype(str)

        # map labels to -1/0/1
        classes_df[cls_col] = _map_class_values(classes_df[cls_col])

        id_to_label = dict(zip(classes_df[cls_id_col].astype(str).tolist(), classes_df[cls_col].tolist()))

        y_list = [int(id_to_label.get(nid, -1)) for nid in node_ids]
        y = torch.tensor(y_list, dtype=torch.long)

    # build Data object
    data = Data(x=x, edge_index=edge_index, y=y)

    # set num_node_features attribute
    try:
        data.num_node_features = data.x.shape[1]
    except Exception:
        data.num_node_features = data.x.size(1) if hasattr(data.x, "size") else 0

    # -------------------------
    # Create stratified train/val/test masks
    # -------------------------
    # We want at least one illicit (1) node in each split if possible.
    idx_all = torch.arange(n_nodes)
    idx_illicit = idx_all[data.y == 1]
    idx_licit = idx_all[data.y == 0]

    # shuffle indices
    if len(idx_illicit) > 0:
        idx_illicit = idx_illicit[torch.randperm(len(idx_illicit))]
    if len(idx_licit) > 0:
        idx_licit = idx_licit[torch.randperm(len(idx_licit))]

    if len(idx_illicit) == 0:
        # fall back to standard split on all nodes (but will produce no illicit in splits)
        n = n_nodes
        n_train = int(0.6 * n)
        n_val = int(0.2 * n)
        train_idx = idx_all[:n_train]
        val_idx = idx_all[n_train:n_train + n_val]
        test_idx = idx_all[n_train + n_val:]
    else:
        # allocate illicit nodes across splits
        n_i = len(idx_illicit)
        n_train_i = max(1, int(0.6 * n_i))
        n_val_i = max(1, int(0.2 * n_i))
        # rest into test
        train_i = idx_illicit[:n_train_i]
        val_i = idx_illicit[n_train_i:n_train_i + n_val_i]
        test_i = idx_illicit[n_train_i + n_val_i:]

        # split licit nodes by ratio
        n_l = len(idx_licit)
        n_train_l = int(0.6 * n_l)
        n_val_l = int(0.2 * n_l)

        train_l = idx_licit[:n_train_l] if n_l > 0 else torch.tensor([], dtype=torch.long)
        val_l = idx_licit[n_train_l:n_train_l + n_val_l] if n_l > 0 else torch.tensor([], dtype=torch.long)
        test_l = idx_licit[n_train_l + n_val_l:] if n_l > 0 else torch.tensor([], dtype=torch.long)

        # combine
        train_idx = torch.cat([train_i, train_l]) if train_l.numel() > 0 else train_i
        val_idx = torch.cat([val_i, val_l]) if val_l.numel() > 0 else val_i
        test_idx = torch.cat([test_i, test_l]) if test_l.numel() > 0 else test_i

    # create boolean masks
    train_mask = torch.zeros(n_nodes, dtype=torch.bool)
    val_mask = torch.zeros(n_nodes, dtype=torch.bool)
    test_mask = torch.zeros(n_nodes, dtype=torch.bool)

    if train_idx.numel() > 0:
        train_mask[train_idx] = True
    if val_idx.numel() > 0:
        val_mask[val_idx] = True
    if test_idx.numel() > 0:
        test_mask[test_idx] = True

    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask

    return data
