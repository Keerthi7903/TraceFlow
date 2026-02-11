# explainability/visualize.py
"""
Visualization helpers:
 - extract_k_hop_subgraph(data, node_idx, k): returns (sub_x, sub_edge_index, mapping, inv_mapping)
 - render_pyvis_explanation: renders a pyvis HTML highlighting important nodes/edges and returns the html path
 - fallback to networkx/matplotlib if pyvis not available
"""

from typing import Tuple, List, Dict, Any
import os
import json
import tempfile

import torch
from torch_geometric.utils import k_hop_subgraph, to_networkx
import networkx as nx

# PyVis optional
try:
    from pyvis.network import Network
    HAS_PYVIS = True
except Exception:
    HAS_PYVIS = False

def extract_k_hop_subgraph(node_idx: int, k: int, data) -> Tuple[torch.Tensor, torch.Tensor, List[int], Dict[int,int]]:
    """
    Returns sub_x, sub_edge_index, node_id_list, idx_map (original_idx -> sub_idx)
    node_id_list are original indices (ints)
    """
    subset, edge_index, mapping, edge_mask = k_hop_subgraph(node_idx, k, data.edge_index, relabel_nodes=True, num_nodes=data.num_nodes)
    sub_x = data.x[subset]
    # mapping: index of node_idx inside subset
    node_id_list = [int(n) for n in subset.tolist()]
    idx_map = {int(orig): int(i) for i, orig in enumerate(node_id_list)}
    return sub_x, edge_index, node_id_list, idx_map

def render_pyvis_explanation(output_path: str, data, node_list: List[int], edge_mask: List[int] = None, node_feat_importance: Dict[int, float] = None, title: str = "explanation"):
    """
    Render an interactive pyvis HTML. Provide:
      - data: full torch_geometric Data
      - node_list: list of original node indices to include
      - edge_mask: list or boolean mask aligned with data.edge_index columns (optional), indicates important edges
      - node_feat_importance: dict mapping node_idx -> score (float) (optional)
    Returns path to the html file.
    """
    out_dir = os.path.dirname(output_path)
    os.makedirs(out_dir, exist_ok=True)
    # Build networkx subgraph
    G = to_networkx(data, to_undirected=False)
    subG = G.subgraph([n for n in node_list]).copy()

    # annotate nodes
    for n in subG.nodes():
        subG.nodes[n]["label"] = str(data._idx2id[int(n)]) if hasattr(data, "_idx2id") else str(int(n))
        subG.nodes[n]["score"] = float(node_feat_importance.get(int(n), 0.0)) if node_feat_importance else 0.0

    if HAS_PYVIS:
        net = Network(directed=True, height="700px", width="100%", notebook=False)
        net.force_atlas_2based()
        for n, d in subG.nodes(data=True):
            color = "red" if d.get("score", 0.0) > 0 else None
            title = f"{d.get('label')}<br>score={d.get('score'):.4f}"
            net.add_node(str(n), label=d.get("label"), title=title)
        # add edges; color important edges
        all_edges = []
        for u, v, dat in subG.edges(data=True):
            # compute original edge index if available
            net.add_edge(str(u), str(v), title=str(dat) if dat is not None else "")
        net.show(output_path)
        return output_path
    else:
        # fallback: write a simple HTML listing nodes and edges
        html = ["<html><body>"]
        html.append(f"<h3>{title}</h3>")
        html.append("<h4>Nodes</h4><ul>")
        for n, d in subG.nodes(data=True):
            html.append(f"<li>{d.get('label')} (idx={n}) score={d.get('score',0.0):.4f}</li>")
        html.append("</ul><h4>Edges</h4><ul>")
        for u, v in subG.edges():
            html.append(f"<li>{u} -> {v}</li>")
        html.append("</ul></body></html>")
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(html))
        return output_path
