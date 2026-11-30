"""Helpers shared by all Streamlit pages (data loading and model loading are cached)."""
import json
import sys
from pathlib import Path

import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bank_ml import (DATA_PATH, MODELS_DIR, load_raw, make_splits,  # noqa: E402
                         prepare)

MODEL_NAMES = ["Logistic Regression", "KNN", "Decision Tree", "Random Forest"]
COLORS = {"no": "#4C72B0", "yes": "#DD8452"}


def model_file(name):
    return MODELS_DIR / f"{name.lower().replace(' ', '_')}.joblib"


@st.cache_data
def get_raw():
    return load_raw(DATA_PATH)


@st.cache_data
def get_prepared():
    return prepare(get_raw())


@st.cache_data
def get_splits():
    return make_splits(get_prepared())


@st.cache_resource
def get_model(name):
    return joblib.load(model_file(name))


@st.cache_data
def get_metrics():
    path = MODELS_DIR / "metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def models_ready():
    return all(model_file(n).exists() for n in MODEL_NAMES) and get_metrics() is not None


def need_models():
    if not models_ready():
        st.error("Trained models were not found. Please run `notebooks/bank_marketing.ipynb` first. "
                 "It saves the models to the `models/` folder.")
        st.stop()
