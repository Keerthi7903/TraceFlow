# models/graph_transformer.py
"""
A lightweight Graph Transformer implementation based on PyG's TransformerConv.
Includes optional Laplacian positional encodings (LapPE) as node features.

This is intentionally simple and compatible with PyG's TransformerConv; it is
not a full Graphormer reimplementation (Graphormer uses structural encodings
including shortest-path distances and edge encodings). For many fraud patterns
TransformerConv with LapPE + edge attributes works well.

Usage:
    model = GraphTransformer(in_channels, hidden_channels, out_channels, num_layers=3, heads=4)
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv
from torch_geometric.utils import get_laplacian, to_scipy_sparse_matrix
import numpy as np

# optional: compute few Laplacian eigenvectors as positional encodings
def compute_lap_pe(edge_index, num_nodes, k=8):
    try:
        # get scipy matrix
        L_edge_index, L_edge_weight = get_laplacian(edge_index, normalization='sym')
        # Convert to sparse matrix: PyG returns coo tensors (edge_index, weights)
        # For small graphs only. If SciPy not available, fallback.
        import scipy.sparse as sp
        row = L_edge_index[0].cpu().numpy().astype(int)
        col = L_edge_index[1].cpu().numpy().astype(int)
        data = L_edge_weight.cpu().numpy()
        A = sp.coo_matrix((data, (row, col)), shape=(num_nodes, num_nodes))
        # Convert to dense laplacian-compatible matrix
        # Use scipy.sparse.linalg.eigsh for few eigenvectors
        from scipy.sparse.linalg import eigsh
        # compute k smallest eigenvectors of Laplacian
        vals, vecs = eigsh(A, k=k + 1, which='SM')  # include trivial eigenvector
        # drop the first trivial eigenvector if constant
        return torch.from_numpy(vecs[:, 1:k + 1]).float()
    except Exception:
        # fallback zero encodings
        return torch.zeros((num_nodes, k), dtype=torch.float)


class GraphTransformer(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=3, heads=4, dropout=0.6, lap_k=8):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = max(1, num_layers)
        self.heads = heads
        self.dropout = dropout
        self.lap_k = lap_k

        # project input features + LapPE to model dim
        self.input_proj = nn.Linear(in_channels + lap_k, hidden_channels)

        self.convs = nn.ModuleList()
        for i in range(self.num_layers - 1):
            self.convs.append(TransformerConv(hidden_channels, hidden_channels // heads, heads=heads, concat=True))
        # final layer to out_channels (no concat)
        self.convs.append(TransformerConv(hidden_channels, out_channels, heads=1, concat=False))

        self.activation = F.elu

    def forward(self, inputs):
        x, edge_index = inputs
        num_nodes = x.size(0)
        # compute LapPE on the fly (small graphs ok). For large graphs, precompute in loader/features.
        lap_pe = compute_lap_pe(edge_index, num_nodes, k=self.lap_k).to(x.device)
        x = torch.cat([x, lap_pe], dim=1) if lap_pe is not None else x
        x = self.input_proj(x)

        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != len(self.convs) - 1:
                x = self.activation(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        logits = x
        return logits, x
