# models/explainers.py
"""
Simple wrappers for explainability:
 - GNNExplainer (PyG) for node explanations (subgraph + node feature importance)
 - attention_explanation: extract attention weights from GAT/GATv2/TransformerConv layers

Each function returns a dict with keys:
 - 'subgraph_edge_index', 'node_mask', 'edge_mask', 'feature_mask' (where available)
 - 'explanation_text' short human-readable reason
"""

from typing import Dict, Any, Optional, Tuple
import torch
import numpy as np

try:
    from torch_geometric.explain import GNNExplainer
    PYG_HAS_EXPLAIN = True
except Exception:
    GNNExplainer = None
    PYG_HAS_EXPLAIN = False


def explain_node_gnnexplainer(model, data, node_idx: int, epochs: int = 200, lr: float = 0.01) -> Dict[str, Any]:
    """
    Use PyG's GNNExplainer (if available) to explain prediction for node_idx.
    Returns dict with explanation (masks and small summary).
    """
    if not PYG_HAS_EXPLAIN:
        return {"error": "GNNExplainer not available (torch_geometric version may not include it)."}

    model.eval()
    explainer = GNNExplainer(model, epochs=epochs, lr=lr)
    # PyG's explain_node returns node_feat_mask, edge_mask
    node_feat_mask, edge_mask = explainer.explain_node(node_idx, (data.x, data.edge_index))
    # get important edges (top-k)
    edge_mask = edge_mask.detach().cpu().numpy()
    topk = int(max(1, (edge_mask > np.percentile(edge_mask, 90)).sum()))
    important_edges = (edge_mask.argsort()[-topk:])[::-1]

    return {
        "node_feat_mask": node_feat_mask.detach().cpu().numpy(),
        "edge_mask": edge_mask,
        "important_edges_idx": important_edges,
        "explanation_text": f"GNNExplainer computed. top_edge_count={len(important_edges)}"
    }


def extract_attention_scores(model, data, layer_idx: int = 0) -> Dict[str, Any]:
    """
    Try to extract attention scores from the first attention-like conv layer.
    Works for models using GATConv / GATv2Conv / TransformerConv.
    Returns per-edge attention weights if accessible.
    """
    attn = None
    for name, module in model.named_modules():
        # find first attention-like layer
        cls_name = module.__class__.__name__
        if cls_name in ("GATConv", "GATv2Conv", "TransformerConv"):
            # many attention modules store alpha or att in message passing; we attempt to forward with return_attention_weights
            try:
                # TransformerConv supports return_attention_weights in recent PyG
                # We will attempt to call and capture attn; this requires sample forward
                model.eval()
                with torch.no_grad():
                    out = module(data.x, data.edge_index, return_attention_weights=True)
                    # out is (out, (edge_index, attn_weights)) in some versions
                    if isinstance(out, tuple) and len(out) == 2:
                        (edge_att_idx, att_weights) = out[1]
                        attn = att_weights.detach().cpu().numpy()
                        return {"attention": attn, "layer": name}
            except Exception:
                continue
    return {"attention": None, "note": "Could not extract attention weights for model/version."}
