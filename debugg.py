import torch
import numpy as np
from src.loader import load_data, data_to_pyg
from models.models import get_model

data_path = "data/test"
print("Loading data from", data_path)

res = load_data(data_path)
# load_data may return either (df_nodes, df_edges) or (df_nodes, df_edges, df_classes)
if isinstance(res, tuple):
    if len(res) == 2:
        df_nodes, df_edges = res
        df_classes = None
    elif len(res) == 3:
        df_nodes, df_edges, df_classes = res
    else:
        raise ValueError(f"Unexpected return from load_data: tuple of length {len(res)}")
else:
    raise ValueError("load_data did not return a tuple")

if df_classes is not None:
    print("Loaded separate classes CSV")

data = data_to_pyg(df_nodes, df_edges)

print("Total nodes:", data.num_nodes)
print("Node-features dim:", data.num_node_features)

y = data.y
vals, counts = torch.unique(y, return_counts=True)
print("Unique labels in y:", dict(zip(vals.tolist(), counts.tolist())))

def show_split(name):
    mask = getattr(data, f"{name}_mask", None)
    if mask is None:
        print(f"{name}_mask: MISSING")
        return

    valid = mask & (y >= 0)
    print(f"{name}: mask.sum={mask.sum().item()}, valid(y>=0).sum={valid.sum().item()}")

    if valid.sum().item() > 0:
        v, c = torch.unique(y[valid], return_counts=True)
        print(" label counts:", dict(zip(v.tolist(), c.tolist())))
    else:
        print(" NO VALID LABELS")

for split in ["train", "val", "test"]:
    show_split(split)

model = get_model(
    name="cheb",
    in_channels=data.num_node_features,
    hidden_channels=128,
    out_channels=int(y[y >= 0].max().item()) + 1,
    num_layers=3,
)

model.eval()
out, _ = model((data.x, data.edge_index))
preds = out.argmax(dim=1)

for split in ["train", "val", "test"]:
    mask = getattr(data, f"{split}_mask", None)
    if mask is None:
        continue
    valid = mask & (y >= 0)
    if valid.sum().item() == 0:
        print(f"{split}: no valid samples")
        continue

    p = preds[valid]
    t = y[valid]

    print(f"\n{split.upper()} predictions:", torch.unique(p, return_counts=True))
    print(f"{split.upper()} ground truth:", torch.unique(t, return_counts=True))

    mism = (p != t).nonzero(as_tuple=False).flatten()
    if mism.numel() > 0:
        print(" Sample mismatches (pred, true):")
        for i in mism[:5]:
            print(" ", int(p[i]), int(t[i]))
    else:
        print(" All correct")
