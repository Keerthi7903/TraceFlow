# explainability/explainers.py
"""
Explainability wrappers:
 - GNNExplainerWrapper: uses torch_geometric.explain.GNNExplainer (if available)
 - IntegratedGradientsWrapper: uses captum (if available) to attribute node features
 - attention_extractor: best-effort extraction of attention scores from GAT/GATv2/TransformerConv
 - explain_node: high-level orchestrator returning a dict with explanation artifacts
"""

from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import torch
import warnings

# conditional imports
try:
    from torch_geometric.explain import GNNExplainer
    PYG_HAS_GNNEXPLAINER = True
except Exception:
    GNNExplainer = None
    PYG_HAS_GNNEXPLAINER = False

try:
    from captum.attr import IntegratedGradients
    CAPTUM_AVAILABLE = True
except Exception:
    IntegratedGradients = None
    CAPTUM_AVAILABLE = False

# Helper: safe device
def _device_of(t):
    return t.device if hasattr(t, "device") else torch.device("cpu")

class GNNExplainerWrapper:
    def __init__(self, model: torch.nn.Module, epochs: int = 200, lr: float = 0.01):
        if not PYG_HAS_GNNEXPLAINER:
            raise RuntimeError("torch_geometric.explain.GNNExplainer not available in your PyG installation.")
        self.explainer = GNNExplainer(model, epochs=epochs, lr=lr)

    def explain_node(self, node_idx: int, data) -> Dict[str, Any]:
        """
        Returns a dict:
          - node_feat_mask: numpy array (num_features,)
          - edge_mask: numpy array (num_edges,)
          - important_edge_idx: array of edge indices considered important (top 10%)
        """
        model = self.explainer.model
        model.eval()
        node_feat_mask, edge_mask = self.explainer.explain_node(node_idx, (data.x, data.edge_index))
        edge_mask = edge_mask.detach().cpu().numpy()
        node_feat_mask = node_feat_mask.detach().cpu().numpy()
        # pick top edges by percentile
        try:
            threshold = np.percentile(edge_mask, 90)
            important_edges = np.where(edge_mask >= threshold)[0]
        except Exception:
            important_edges = np.argsort(edge_mask)[-10:][::-1]  # top 10 if percentile fails

        return {
            "method": "gnnexplainer",
            "node_feat_mask": node_feat_mask,
            "edge_mask": edge_mask,
            "important_edge_idx": important_edges,
        }


class IntegratedGradientsWrapper:
    def __init__(self, model: torch.nn.Module):
        if not CAPTUM_AVAILABLE:
            raise RuntimeError("captum not installed — install captum to use IntegratedGradients (pip install captum).")
        self.model = model
        self.ig = IntegratedGradients(self._forward_for_ig)

    def _forward_for_ig(self, inputs):
        # inputs: Tensor [num_nodes, num_features]; we compute attributions for a single node by masking out others
        # Captum expects a function (input) -> output; we'll compute logits for all nodes and return the target node's logit
        # But for efficiency we compute the full forward and return the node-targeted scores in the wrapper call below.
        raise RuntimeError("Don't call _forward_for_ig directly. Use attribute_node_features.")

    def attribute_node_features(self, data: torch.Tensor, target_node_idx: int, target_class: int = 1, baselines: Optional[torch.Tensor] = None, n_steps: int = 50) -> Dict[str, Any]:
        """
        Attributes the node features of the whole graph to the target node's predicted score for target_class.
        Returns:
          - attributions: numpy array shape (num_features,) per target node (summed / averaged across nodes).
        Notes:
          - Captum expects inputs shaped for the model; we will create a wrapper function that returns scalar for the target node.
        """
        model = self.model
        device = _device_of(data.x)
        model.eval()

        # define wrapper forward that takes input feature tensor and returns the scalar logit for the target node & class
        def forward_fn(x_tensor):
            out, _ = model((x_tensor, data.edge_index.to(device)))
            # out shape [num_nodes, num_classes]; pick target node and class
            return out[target_node_idx:target_node_idx + 1, target_class]

        # prepare inputs
        inputs = data.x.to(device).unsqueeze(0)  # Captum expects batch dim -> [1, N, F] but Transformer convs often expect [N,F], so we will flatten
        # workaround: we'll implement IG by interpolating ourselves (simple integrated grads along straight line)
        baseline = baselines if baselines is not None else torch.zeros_like(data.x).to(device)
        # We'll compute IG by summing gradients for intermediate steps (manual, avoids complex Captum shape issues)
        attributions = torch.zeros_like(data.x, device=device)
        m_steps = max(1, n_steps)
        for alpha in np.linspace(0.0, 1.0, m_steps):
            x_step = baseline * (1 - alpha) + data.x.to(device) * alpha
            x_step.requires_grad_(True)
            out, _ = model((x_step, data.edge_index.to(device)))
            score = out[target_node_idx, target_class]
            score.backward(retain_graph=True)
            if x_step.grad is None:
                continue
            attributions += x_step.grad.detach()  # gradient wrt input
            model.zero_grad()
        # approximate integral
        attributions = (data.x.to(device) - baseline) * (attributions / m_steps)
        # now aggregate to per-feature (sum across nodes?) We return attributions for the target node only.
        target_attr = attributions[target_node_idx].detach().cpu().numpy()
        return {
            "method": "integrated_gradients_manual",
            "node_feature_attributions": target_attr,  # shape (num_features,)
        }


def extract_attention_scores(model: torch.nn.Module, data, layer_idx: int = 0) -> Dict[str, Any]:
    """
    Best-effort extraction of attention scores.
    Tries to find the first attention-like layer (GATConv / GATv2Conv / TransformerConv), calls it with
    return_attention_weights=True (supported in recent PyG). If successful returns an array of attention weights aligned with edge_index.
    """
    model.eval()
    device = _device_of(data.x)
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)

    for name, module in model.named_modules():
        cls = module.__class__.__name__
        if cls in ("GATConv", "GATv2Conv", "TransformerConv"):
            try:
                # many versions of PyG accept return_attention_weights True and return (out, (edge_index, attn_weights))
                # We'll attempt to call safely
                out = module(x, edge_index, return_attention_weights=True)
                # out is (out, (edge_index, attn))
                if isinstance(out, tuple) and len(out) == 2:
                    att = out[1][1].detach().cpu().numpy()
                    eidx = out[1][0].detach().cpu().numpy()
                    # att shape [num_edges, heads] or [num_edges]
                    return {"layer": name, "attention_edge_index": eidx, "attention": att}
            except Exception:
                # fallback: some GATConv implementations store alpha in module._alpha during forward hook, but it's fragile
                continue
    return {"attention": None, "note": "No attention weights extracted (PyG version or layer type unsupported)."}


def explain_node(model: torch.nn.Module, data, node_idx: int, methods: Optional[List[str]] = None, ig_steps: int = 30) -> Dict[str, Any]:
    """
    High-level orchestrator. methods can include 'gnnexplainer', 'ig' (integrated gradients), 'attention'.
    Returns a dictionary with keys for each method present and a short human-readable summary.
    """
    if methods is None:
        methods = ["gnnexplainer", "ig", "attention"]

    results = {"node_idx": int(node_idx), "methods": {}}
    device = _device_of(data.x)

    # Ensure model on same device as data
    try:
        model.to(device)
    except Exception:
        pass

    for m in methods:
        try:
            if m == "gnnexplainer":
                if not PYG_HAS_GNNEXPLAINER:
                    results["methods"]["gnnexplainer"] = {"error": "GNNExplainer not available in this PyG build."}
                else:
                    gw = GNNExplainerWrapper(model)
                    expl = gw.explain_node(node_idx, data)
                    results["methods"]["gnnexplainer"] = expl
            elif m in ("ig", "integrated_gradients"):
                if not CAPTUM_AVAILABLE:
                    # fallback to manual IG implemented in wrapper
                    try:
                        igw = IntegratedGradientsWrapper(model)
                        expl = igw.attribute_node_features(data, node_idx, n_steps=ig_steps)
                        results["methods"]["integrated_gradients"] = expl
                    except RuntimeError as e:
                        results["methods"]["integrated_gradients"] = {"error": str(e)}
                else:
                    # if Captum available we still use manual wrapper (safer)
                    try:
                        igw = IntegratedGradientsWrapper(model)
                        expl = igw.attribute_node_features(data, node_idx, n_steps=ig_steps)
                        results["methods"]["integrated_gradients"] = expl
                    except Exception as e:
                        results["methods"]["integrated_gradients"] = {"error": str(e)}
            elif m == "attention":
                att = extract_attention_scores(model, data)
                results["methods"]["attention"] = att
            else:
                results["methods"][m] = {"error": "Unknown method"}
        except Exception as e:
            results["methods"][m] = {"error": str(e)}
    # produce short textual summary
    summary_parts = []
    if "gnnexplainer" in results["methods"] and isinstance(results["methods"]["gnnexplainer"], dict) and "important_edge_idx" in results["methods"]["gnnexplainer"]:
        cnt = len(results["methods"]["gnnexplainer"]["important_edge_idx"])
        summary_parts.append(f"GNNExplainer highlighted {cnt} important edges.")
    if "integrated_gradients" in results["methods"] and isinstance(results["methods"]["integrated_gradients"], dict) and "node_feature_attributions" in results["methods"]["integrated_gradients"]:
        summary_parts.append("Integrated gradients available for node feature contributions.")
    if "attention" in results["methods"] and results["methods"]["attention"].get("attention") is not None:
        summary_parts.append("Attention weights available from model layers.")
    results["summary"] = " ".join(summary_parts) if summary_parts else "No explanation artifacts available."
    return results


def explain_topk_nodes(model: torch.nn.Module, data, topk: int = 20, scorer: str = "prob", methods: Optional[List[str]] = None, device: Optional[torch.device] = None) -> Dict[str, Any]:
    """
    Compute top-k suspicious nodes (by model probability for illicit class) and run explain_node for each.
    Returns dict: {wallet_idx: {explanation...}, ...}
    """
    model.eval()
    device = device or _device_of(data.x)
    model.to(device)
    data = data
    with torch.no_grad():
        out, _ = model((data.x.to(device), data.edge_index.to(device)))
        if out.shape[1] == 1:
            probs = torch.sigmoid(out).squeeze().cpu().numpy()
        else:
            probs = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
    idx_sorted = np.argsort(probs)[::-1][:topk]
    explanations = {}
    for idx in idx_sorted:
        explanations[int(idx)] = explain_node(model, data, int(idx), methods=methods)
    return {"topk": idx_sorted.tolist(), "probs": probs[idx_sorted].tolist(), "explanations": explanations}
