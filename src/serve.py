# src/serve.py
"""
FastAPI service to serve scoring and explanations.
Endpoints:
 - GET /status
 - POST /score  { "wallet_id": "seed_0", "k": 2 }
 - POST /topk   { "k": 50 }   -> returns top-k suspicious wallet ids and scores
 - POST /explain { "wallet_id": "seed_0", "method": "gnnexplainer" }
This is a lightweight dev server — for production, deploy behind authentication and HTTPS.
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import torch
import os
from pathlib import Path
from models.models import get_model
from models.explainers import explain_node_gnnexplainer, extract_attention_scores
from src.loader import load_data, data_to_pyg

app = FastAPI(title="TraceFlow-AML Serve", version="0.1")

# Global placeholders (load on startup)
MODEL = None
DATA = None
ID2IDX = None
MODEL_NAME = None

class ScoreRequest(BaseModel):
    wallet_id: str
    k: int = 2

class TopKRequest(BaseModel):
    k: int = 50

class ExplainRequest(BaseModel):
    wallet_id: str
    method: Optional[str] = "gnnexplainer"


@app.on_event("startup")
def load_default_model():
    global MODEL, DATA, ID2IDX, MODEL_NAME
    model_path = os.environ.get("TF_MODEL_PATH", "saved_models/latest_model.pt")
    data_dir = os.environ.get("TF_DATA_DIR", "data/test")
    MODEL_NAME = os.environ.get("TF_MODEL_NAME", "cheb")
    try:
        # load data
        df_nodes, df_edges, df_classes = load_data(data_dir)
        DATA = data_to_pyg(df_nodes, df_edges)
        ID2IDX = DATA._id2idx
        # instantiate model with shapes
        in_ch = DATA.num_node_features
        out_ch = int(DATA.y.max().item()) + 1 if DATA.y.numel() > 0 and DATA.y.max().item() >= 0 else 2
        MODEL = get_model(MODEL_NAME, in_ch, 64, out_ch, num_layers=3)
        if Path(model_path).exists():
            MODEL.load_state_dict(torch.load(model_path, map_location="cpu"))
            print(f"Loaded model from {model_path}")
        MODEL.eval()
    except Exception as e:
        print("Startup load error:", e)
        MODEL = None


@app.get("/status")
def status():
    return {"ready": MODEL is not None and DATA is not None, "model": MODEL_NAME}

@app.post("/score")
def score(req: ScoreRequest):
    global MODEL, DATA, ID2IDX
    if MODEL is None or DATA is None:
        raise HTTPException(status_code=500, detail="Model or data not loaded")
    wallet = req.wallet_id
    if wallet not in ID2IDX:
        raise HTTPException(status_code=404, detail=f"wallet_id {wallet} not in dataset")
    idx = ID2IDX[wallet]
    with torch.no_grad():
        logits, _ = MODEL((DATA.x, DATA.edge_index))
        probs = torch.softmax(logits, dim=1)[:, 1]  # prob illicit
        node_prob = float(probs[idx].item())
        # gather k-hop neighborhood nodes for evidence (simple BFS for small k)
        k = max(1, req.k)
        # simple k-hop: expand edges
        edge_index = DATA.edge_index.cpu().numpy()
        neighbors = set([idx])
        frontier = {idx}
        for _ in range(k):
            next_frontier = set()
            for u in frontier:
                # neighbors where edge_index[0] == u or edge_index[1] == u
                srcs = edge_index[0] == u
                dsts = edge_index[1] == u
                next_frontier.update(set(edge_index[1][srcs].tolist()))
                next_frontier.update(set(edge_index[0][dsts].tolist()))
            neighbors.update(next_frontier)
            frontier = next_frontier
        # map to wallet ids
        idx2id = DATA._idx2id
        neigh_ids = [idx2id[int(i)] for i in sorted(list(neighbors))]
    return {"wallet_id": wallet, "suspicion_score": node_prob, "prob_illicit": node_prob, "evidence_khop": neigh_ids}

@app.post("/topk")
def topk(req: TopKRequest):
    global MODEL, DATA
    if MODEL is None or DATA is None:
        raise HTTPException(status_code=500, detail="Model or data not loaded")
    k = req.k
    with torch.no_grad():
        logits, _ = MODEL((DATA.x, DATA.edge_index))
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
    idx_sorted = probs.argsort()[::-1][:k]
    results = [{"wallet_id": DATA._idx2id[int(i)], "score": float(probs[i])} for i in idx_sorted]
    return {"topk": results}

@app.post("/explain")
def explain(req: ExplainRequest):
    global MODEL, DATA, ID2IDX
    wallet = req.wallet_id
    method = req.method or "gnnexplainer"
    if wallet not in ID2IDX:
        raise HTTPException(status_code=404, detail=f"{wallet} not found")
    idx = ID2IDX[wallet]
    # choose explanation method
    if method == "gnnexplainer":
        try:
            expl = explain_node_gnnexplainer(MODEL, DATA, idx)
            return {"wallet_id": wallet, "explanation": expl}
        except Exception as e:
            return {"wallet_id": wallet, "error": str(e)}
    else:
        att = extract_attention_scores(MODEL, DATA)
        return {"wallet_id": wallet, "attention": att}
