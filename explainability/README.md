# explainability/

This folder provides a small explainability pipeline for GNN models used in TraceFlow-AML.

Files:
- `explainers.py` - wrappers for GNNExplainer, Integrated Gradients, attention extraction, plus `explain_node()` orchestrator.
- `visualize.py` - k-hop subgraph extractor and PyVis/HTML renderer.
- `export.py` - saves JSON + CSV + HTML bundles for audit evidence.
- `__init__.py` - exports helpers.

Quick usage example (from repo root):

```python
from models.models import get_model
from src.loader import load_data, data_to_pyg
from explainability import explain_node, export_explanation_bundle

# load data
df_nodes, df_edges, _ = load_data("data/test")
data = data_to_pyg(df_nodes, df_edges)

# load model
model = get_model("cheb", in_channels=data.num_node_features, hidden_channels=64, out_channels=2, num_layers=3)
model.load_state_dict(torch.load("saved_models/latest_model.pt", map_location="cpu"))
model.eval()

# explain
explanation = explain_node(model, data, node_idx=0, methods=["gnnexplainer","ig","attention"])
print(explanation["summary"])

# export bundle for regulator
bundle_dir = export_explanation_bundle("explanations", "case_seed0", data, explanation, k=2)
print("Saved bundle to:", bundle_dir)
