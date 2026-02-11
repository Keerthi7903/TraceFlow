# explainability/export.py
"""
Export an explanation bundle:
 - JSON description with method results
 - CSVs for subgraph nodes & edges
 - HTML visualization (from visualize.render_pyvis_explanation)
- Returns path to the saved bundle (directory)
"""
import os
import json
import csv
from pathlib import Path
from typing import Dict, Any
import pandas as pd

from .visualize import render_pyvis_explanation, extract_k_hop_subgraph

def export_explanation_bundle(out_dir: str, base_name: str, data, explanation: Dict[str, Any], k: int = 2) -> str:
    """
    explanation: output from explain_node(...) or explain_topk_nodes(...)
    Saves:
     - explanation.json
     - nodes.csv, edges.csv for k-hop subgraph
     - visualization.html
    Returns path to folder with artifacts.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / base_name

    # Save raw explanation JSON
    json_path = prefix.with_suffix(".explanation.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(explanation, f, indent=2)

    # find node_idx from explanation
    node_idx = int(explanation.get("node_idx", -1))
    if node_idx >= 0:
        sub_x, sub_edge_index, node_list, idx_map = extract_k_hop_subgraph(node_idx, k, data)
        # Write nodes csv
        nodes_csv = prefix.with_suffix(".nodes.csv")
        rows = []
        for orig in node_list:
            wallet = data._idx2id.get(int(orig), str(orig)) if hasattr(data, "_idx2id") else str(orig)
            rows.append({"orig_idx": int(orig), "wallet_id": wallet})
        pd.DataFrame(rows).to_csv(nodes_csv, index=False)

        # edges csv
        edges_csv = prefix.with_suffix(".edges.csv")
        # sub_edge_index is tensor [2, E]
        if sub_edge_index is not None and sub_edge_index.numel() > 0:
            srcs = sub_edge_index[0].cpu().numpy().tolist()
            dsts = sub_edge_index[1].cpu().numpy().tolist()
            e_rows = []
            for s, d in zip(srcs, dsts):
                e_rows.append({"src_idx": int(s), "dst_idx": int(d), "src_wallet": data._idx2id.get(int(s), str(s)), "dst_wallet": data._idx2id.get(int(d), str(d))})
            pd.DataFrame(e_rows).to_csv(edges_csv, index=False)
        else:
            pd.DataFrame([], columns=["src_idx", "dst_idx", "src_wallet", "dst_wallet"]).to_csv(edges_csv, index=False)

        # visualization
        html_path = str(prefix.with_suffix(".viz.html"))
        node_feat_imp = {}
        # attempt to obtain node importance from explanation
        ig = explanation.get("methods", {}).get("integrated_gradients")
        if ig and isinstance(ig, dict) and "node_feature_attributions" in ig:
            # aggregate to a single score (abs-sum)
            node_feat_imp[node_idx] = float(abs(ig["node_feature_attributions"]).sum())
        # edge mask from gnnexplainer
        edge_mask = None
        gnn = explanation.get("methods", {}).get("gnnexplainer")
        if gnn and isinstance(gnn, dict) and "edge_mask" in gnn:
            edge_mask = gnn["edge_mask"].tolist()
        render_pyvis_explanation(html_path, data, node_list, edge_mask=edge_mask, node_feat_importance=node_feat_imp, title=f"explanation_{base_name}")
    return str(out_dir.resolve())
