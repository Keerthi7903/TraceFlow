# src/train.py
"""
Training utilities.

Exposes:
 - train(args_dict, model, data) -> trained model
 - test(model, data) -> accuracy (float)

AML-safe:
 - Ignores y == -1 (unknown labels) in loss & metrics
 - Supports class-weighted CE and focal loss
"""

from typing import Dict
import os
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np

from src.utils import accuracy


# -------------------------------------------------
# Optional Focal Loss (for heavy class imbalance)
# -------------------------------------------------
class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits, target):
        ce = F.cross_entropy(
            logits, target, weight=self.weight, reduction="none"
        )
        pt = torch.exp(-ce)
        loss = ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()


# -------------------------------------------------
# Train
# -------------------------------------------------
def train(args: Dict, model: nn.Module, data) -> nn.Module:
    """
    args: {
        lr, weight_decay, epochs,
        use_focal (optional),
        focal_gamma (optional),
        early_stop_patience (optional),
        save_path (optional)
    }
    """

    device = data.x.device
    model.to(device)

    optimizer = Adam(
        model.parameters(),
        lr=float(args.get("lr", 0.005)),
        weight_decay=float(args.get("weight_decay", 5e-4)),
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=int(args.get("patience", 50)),
        factor=0.8,
        verbose=False,
    )

    epochs = int(args.get("epochs", 100))
    use_focal = bool(args.get("use_focal", False))

    # ---------------------------------------------
    # AML-safe label handling
    # ---------------------------------------------
    y = data.y
    valid_mask = y >= 0  # IMPORTANT: ignore unknown labels (-1)

    # ---------------------------------------------
    # Compute class weights (only on valid labels)
    # ---------------------------------------------
    weights = None
    vals, counts = np.unique(y[valid_mask].cpu().numpy(), return_counts=True)
    if len(vals) > 1:
        total = float(counts.sum())
        weights = torch.zeros(int(y.max().item()) + 1, dtype=torch.float)
        for v, c in zip(vals, counts):
            weights[int(v)] = total / (len(vals) * float(c))
        weights = weights.to(device)

    # ---------------------------------------------
    # Loss
    # ---------------------------------------------
    if use_focal:
        criterion = FocalLoss(
            gamma=float(args.get("focal_gamma", 2.0)),
            weight=weights,
        )
    else:
        criterion = nn.CrossEntropyLoss(weight=weights)

    best_val_loss = float("inf")
    best_state = None
    patience = int(args.get("early_stop_patience", 200))
    no_improve = 0

    model.train()

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()

        out, _ = model((data.x, data.edge_index))

        # -----------------------------
        # Training
        # -----------------------------
        train_mask = data.train_mask & valid_mask
        if train_mask.sum().item() == 0:
            raise RuntimeError("No valid training samples (y >= 0)")

        loss = criterion(out[train_mask], y[train_mask])
        acc = accuracy(
            out[train_mask].argmax(dim=1),
            y[train_mask],
        )

        loss.backward()
        optimizer.step()

        # -----------------------------
        # Validation
        # -----------------------------
        model.eval()
        with torch.no_grad():
            if hasattr(data, "val_mask") and data.val_mask.sum().item() > 0:
                val_mask = data.val_mask & valid_mask
                outv, _ = model((data.x, data.edge_index))
                # avoid empty mask
                if val_mask.sum().item() == 0:
                    val_loss = loss.item()
                    val_acc = acc
                else:
                    val_loss = criterion(outv[val_mask], y[val_mask]).item()
                    val_acc = accuracy(
                        outv[val_mask].argmax(dim=1),
                        y[val_mask],
                    )
            else:
                val_loss = loss.item()
                val_acc = acc
        model.train()

        scheduler.step(val_loss)

        # -----------------------------
        # Logging
        # -----------------------------
        if epoch <= 10 or epoch % max(1, epochs // 10) == 0:
            print(
                f"Epoch {epoch:4d} | "
                f"train_loss={loss.item():.6f} "
                f"train_acc={acc*100:.2f}% | "
                f"val_loss={val_loss:.6f} "
                f"val_acc={val_acc*100:.2f}%"
            )

        # -----------------------------
        # Early stopping
        # -----------------------------
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            print(
                f"Early stopping at epoch {epoch} "
                f"(no improvement for {patience} epochs)"
            )
            break

    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)

    # Optional save
    save_path = args.get("save_path")
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(model.state_dict(), save_path)
        print(f"Saved model checkpoint to {save_path}")

    return model


# -------------------------------------------------
# Test
# -------------------------------------------------
@torch.no_grad()
def test(model: nn.Module, data) -> float:
    model.eval()

    out, _ = model((data.x, data.edge_index))

    valid_mask = data.y >= 0
    test_mask = data.test_mask & valid_mask

    if test_mask.sum().item() == 0:
        raise RuntimeError("No valid test samples (y >= 0)")

    acc = accuracy(
        out[test_mask].argmax(dim=1),
        data.y[test_mask],
    )

    print(f"Test accuracy: {acc*100:.2f}%")

    # Optional: print illicit class report (requires scikit-learn)
    try:
        from sklearn.metrics import classification_report
        y_true = data.y[test_mask].cpu().numpy()
        y_pred = out[test_mask].argmax(dim=1).cpu().numpy()
        print("\nIllicit class report (sklearn):")
        print(classification_report(y_true, y_pred, labels=[1], target_names=["Illicit"], zero_division=0))
    except Exception:
        pass

    return float(acc)
