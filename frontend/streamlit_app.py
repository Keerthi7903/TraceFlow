# frontend/streamlit_app.py
"""
Streamlit frontend for TraceFlow-AML.
Features:
- loads test dataset or real dataset via src.loader
- queries the FastAPI /topk, /score, /explain endpoints when TF_API_URL is set
- fallbacks to local loading if API not available
- interactive k-hop graph visualization using pyvis embedded in Streamlit


Run:
pip install streamlit pyvis pandas requests
streamlit run frontend/streamlit_app.py


"""
import os
import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import requests
import tempfile
from pyvis.network import Network


# try to import loader from src; if running from frontend/ ensure repo root is on path
try:
    from src.loader import load_data, data_to_pyg
except Exception:
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))
try:
    from src.loader import load_data, data_to_pyg
except Exception:
    load_data = None
    data_to_pyg = None


st.set_page_config(layout="wide", page_title="TraceFlow-AML Explorer")


API_URL = os.environ.get("TF_API_URL", None) # if set, we will call the FastAPI server


st.title("TraceFlow - Smurfing Hunter Explorer")


with st.sidebar:
    st.header("Data & Model")
    data_dir = st.text_input("Local data directory", value="data/test")
    model_name = st.text_input("Model name (for display)", value=os.environ.get("TF_MODEL_NAME", "cheb"))
    use_api = st.checkbox("Use FastAPI (TF_API_URL)", value=bool(API_URL))
    if use_api and API_URL is None:
        st.warning("TF_API_URL not set in environment. You can set it to http://localhost:8000 for local FastAPI.")


st.sidebar.markdown("---")
st.sidebar.markdown("**UI Controls**")
k = st.sidebar.slider("k-hop for evidence neighborhood", min_value=1, max_value=4, value=2)
show_topk = st.sidebar.number_input("Top-K suspicious nodes", min_value=5, max_value=200, value=50)


# Load data (prefer loader if available)
@st.cache_data
def _load_local_data(path):
    p = Path(path)
    if not p.exists():
        return None
    # try to load synthetic test CSVs
nodes_csv = p / "synthetic_small_nodes.csv"
st.markdown("**Tips**: Use the API mode to integrate with FastAPI (set TF_API_URL env var), otherwise the Streamlit app uses local synthetic test data.")