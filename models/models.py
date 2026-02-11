# models/models.py
"""
Collection of GNN architectures (GCN, GAT, SAGE, Cheb, GATv2, CustomGAT, Transformer)
Each model implements forward(inputs) where inputs == (x, edge_index) and returns (logits, hidden)
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import (
    GCNConv,
    GATConv,
    SAGEConv,
    ChebConv,
    GATv2Conv,
    TransformerConv,
)

# Import GraphTransformer from the sibling file if available
try:
    from .graph_transformer import GraphTransformer
except Exception:
    GraphTransformer = None


class BaseGNN(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, inputs):
        raise NotImplementedError


# ----------------------
# GCN
# ----------------------
class GCNNet(BaseGNN):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5):
        super().__init__()
        assert num_layers >= 1
        self.convs = nn.ModuleList()
        if num_layers == 1:
            self.convs.append(GCNConv(in_channels, out_channels))
        else:
            self.convs.append(GCNConv(in_channels, hidden_channels))
            for _ in range(num_layers - 2):
                self.convs.append(GCNConv(hidden_channels, hidden_channels))
            self.convs.append(GCNConv(hidden_channels, out_channels))
        self.activation = F.relu
        self.dropout = dropout

    def forward(self, inputs):
        x, edge_index = inputs
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != len(self.convs) - 1:
                x = self.activation(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        logits = x
        hidden = x if len(self.convs) > 1 else None
        return logits, hidden


# ----------------------
# GAT
# ----------------------
class GATNet(BaseGNN):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, heads=2, dropout=0.6):
        super().__init__()
        self.heads = heads
        h = max(1, hidden_channels // heads)
        self.convs = nn.ModuleList()
        if num_layers == 1:
            self.convs.append(GATConv(in_channels, out_channels, heads=1, concat=False, dropout=dropout))
        else:
            self.convs.append(GATConv(in_channels, h, heads=heads, concat=True, dropout=dropout))
            for _ in range(num_layers - 2):
                self.convs.append(GATConv(h * heads, h, heads=heads, concat=True, dropout=dropout))
            self.convs.append(GATConv(h * heads, out_channels, heads=1, concat=False, dropout=dropout))
        self.activation = F.elu
        self.dropout = dropout

    def forward(self, inputs):
        x, edge_index = inputs
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != len(self.convs) - 1:
                x = self.activation(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x, x


# ----------------------
# GraphSAGE
# ----------------------
class SAGENet(BaseGNN):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5):
        super().__init__()
        assert num_layers >= 1
        self.convs = nn.ModuleList()
        if num_layers == 1:
            self.convs.append(SAGEConv(in_channels, out_channels))
        else:
            self.convs.append(SAGEConv(in_channels, hidden_channels))
            for _ in range(num_layers - 2):
                self.convs.append(SAGEConv(hidden_channels, hidden_channels))
            self.convs.append(SAGEConv(hidden_channels, out_channels))
        self.activation = F.relu
        self.dropout = dropout

    def forward(self, inputs):
        x, edge_index = inputs
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != len(self.convs) - 1:
                x = self.activation(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x, x


# ----------------------
# ChebNet
# ----------------------
class ChebNet(BaseGNN):
    def __init__(self, in_channels, hidden_channels, out_channels, K=3, num_layers=2, dropout=0.5):
        super().__init__()
        self.K = K
        self.convs = nn.ModuleList()
        if num_layers == 1:
            self.convs.append(ChebConv(in_channels, out_channels, K=self.K))
        else:
            self.convs.append(ChebConv(in_channels, hidden_channels, K=self.K))
            for _ in range(num_layers - 2):
                self.convs.append(ChebConv(hidden_channels, hidden_channels, K=self.K))
            self.convs.append(ChebConv(hidden_channels, out_channels, K=self.K))
        self.activation = F.relu
        self.dropout = dropout

    def forward(self, inputs):
        x, edge_index = inputs
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != len(self.convs) - 1:
                x = self.activation(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x, x


# ----------------------
# GATv2
# ----------------------
class GATv2Net(BaseGNN):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, heads=2, dropout=0.6):
        super().__init__()
        self.convs = nn.ModuleList()
        h = max(1, hidden_channels // heads)
        if num_layers == 1:
            self.convs.append(GATv2Conv(in_channels, out_channels, heads=1, concat=False))
        else:
            self.convs.append(GATv2Conv(in_channels, h, heads=heads, concat=True))
            for _ in range(num_layers - 2):
                self.convs.append(GATv2Conv(h * heads, h, heads=heads, concat=True))
            self.convs.append(GATv2Conv(h * heads, out_channels, heads=1, concat=False))
        self.activation = F.elu
        self.dropout = dropout

    def forward(self, inputs):
        x, edge_index = inputs
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != len(self.convs) - 1:
                x = self.activation(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x, x


# ----------------------
# Custom GAT
# ----------------------
class CustomGAT(BaseGNN):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        num_layers=3,
        heads=2,
        dropout=0.6,
        use_residual=True,
        use_layernorm=True,
    ):
        super().__init__()
        self.heads = heads
        head_hidden = max(1, hidden_channels // heads)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.use_residual = use_residual
        self.use_layernorm = use_layernorm
        self.dropout = dropout

        if num_layers == 1:
            self.convs.append(GATConv(in_channels, out_channels, heads=1, concat=False))
        else:
            self.convs.append(GATConv(in_channels, head_hidden, heads=heads, concat=True))
            self.norms.append(nn.LayerNorm(head_hidden * heads) if use_layernorm else nn.Identity())
            for _ in range(num_layers - 2):
                self.convs.append(GATConv(head_hidden * heads, head_hidden, heads=heads, concat=True))
                self.norms.append(nn.LayerNorm(head_hidden * heads) if use_layernorm else nn.Identity())
            self.convs.append(GATConv(head_hidden * heads, out_channels, heads=1, concat=False))

        self.mlp_head = nn.Sequential(
            nn.Linear(out_channels, out_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.activation = F.elu

    def forward(self, inputs):
        x, edge_index = inputs
        for i, conv in enumerate(self.convs):
            x_new = conv(x, edge_index)
            if i != len(self.convs) - 1:
                if i < len(self.norms):
                    x_new = self.norms[i](x_new)
                x_new = self.activation(x_new)
                x_new = F.dropout(x_new, p=self.dropout, training=self.training)
                if self.use_residual and x.shape == x_new.shape:
                    x = x + x_new
                else:
                    x = x_new
            else:
                x = x_new
        logits = self.mlp_head(x) if self.mlp_head is not None else x
        return logits, x


# ----------------------
# Graph Transformer wrapper using PyG TransformerConv (also support GraphTransformer from graph_transformer.py)
# ----------------------
class TransformerNet(BaseGNN):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, heads=4, dropout=0.6):
        super().__init__()
        self.convs = nn.ModuleList()
        self.heads = heads
        h = max(1, hidden_channels // heads)
        if num_layers == 1:
            self.convs.append(TransformerConv(in_channels, out_channels, heads=1, concat=False, dropout=dropout))
        else:
            # first
            self.convs.append(TransformerConv(in_channels, h, heads=heads, concat=True, dropout=dropout))
            for _ in range(num_layers - 2):
                self.convs.append(TransformerConv(h * heads, h, heads=heads, concat=True, dropout=dropout))
            self.convs.append(TransformerConv(h * heads, out_channels, heads=1, concat=False, dropout=dropout))
        self.activation = F.elu
        self.dropout = dropout

    def forward(self, inputs):
        x, edge_index = inputs
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != len(self.convs) - 1:
                x = self.activation(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x, x


# ----------------------
# Factory
# ----------------------
def get_model(
    name: str,
    in_channels: int,
    hidden_channels: int,
    out_channels: int,
    num_layers: int = 2,
    heads: int = 2,
    dropout: float = 0.6,
    cheb_K: int = 3,
    **kwargs,
):
    name = name.lower()
    if name in ("gcn",):
        return GCNNet(in_channels, hidden_channels, out_channels, num_layers=num_layers, dropout=dropout)
    if name in ("gat",):
        return GATNet(in_channels, hidden_channels, out_channels, num_layers=num_layers, heads=heads, dropout=dropout)
    if name in ("sage", "graphsage"):
        return SAGENet(in_channels, hidden_channels, out_channels, num_layers=num_layers, dropout=dropout)
    if name in ("cheb", "chebnet"):
        return ChebNet(in_channels, hidden_channels, out_channels, K=cheb_K, num_layers=num_layers, dropout=dropout)
    if name in ("gatv2",):
        return GATv2Net(in_channels, hidden_channels, out_channels, num_layers=num_layers, heads=heads, dropout=dropout)
    if name in ("custom_gat", "customgat"):
        return CustomGAT(in_channels, hidden_channels, out_channels, num_layers=num_layers, heads=heads, dropout=dropout, **kwargs)
    if name in ("transformer", "graph_transformer", "transformer_conv"):
        # prefer GraphTransformer from graph_transformer.py (more advanced) if present
        if GraphTransformer is not None:
            return GraphTransformer(in_channels, hidden_channels, out_channels, num_layers=num_layers, heads=heads, dropout=dropout)
        return TransformerNet(in_channels, hidden_channels, out_channels, num_layers=num_layers, heads=heads, dropout=dropout)
    elif name == "transformer":
        return GraphTransformer(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            heads=heads,
            dropout=dropout,
        )

    raise ValueError(f"Unknown model name: {name}")


__all__ = [
    "GCNNet",
    "GATNet",
    "SAGENet",
    "ChebNet",
    "GATv2Net",
    "CustomGAT",
    "TransformerNet",
    "get_model",
]
