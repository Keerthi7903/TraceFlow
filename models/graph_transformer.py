import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import TransformerConv


class GraphTransformer(nn.Module):
    """
    Minimal Graph Transformer for node classification.
    Uses PyG TransformerConv.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        heads: int = 2,
        dropout: float = 0.5,
    ):
        super().__init__()

        self.convs = nn.ModuleList()
        self.dropout = dropout

        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")

        # first layer
        self.convs.append(
            TransformerConv(
                in_channels,
                hidden_channels,
                heads=heads,
                dropout=dropout,
                concat=True,
            )
        )

        # hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(
                TransformerConv(
                    hidden_channels * heads,
                    hidden_channels,
                    heads=heads,
                    dropout=dropout,
                    concat=True,
                )
            )

        # final layer
        if num_layers > 1:
            self.convs.append(
                TransformerConv(
                    hidden_channels * heads,
                    out_channels,
                    heads=1,
                    concat=False,
                    dropout=dropout,
                )
            )

    def forward(self, inputs):
        x, edge_index = inputs

        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

        return x, x
