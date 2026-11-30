import time

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from common import get_metrics, get_splits
from src.bank_ml import RANDOM_STATE, build_preprocessor

st.set_page_config(page_title="Model Training", page_icon="⚙️", layout="wide")
st.title("⚙️ Train your own model")
st.markdown("Choose a model, its hyperparameters and preprocessing options. The model is trained on the "
            "**training set** and checked on the **validation set**. (The test set is kept for the "
            "Evaluation page.)")

X_train, X_val, X_test, y_train, y_val, y_test = get_splits()

with st.sidebar:
    st.header("Preprocessing")
    scale = st.checkbox("StandardScaler", value=True)
    cap = st.slider("Cap outliers at percentile", 0.90, 1.00, 0.99, 0.01)
    sample = st.slider("Share of training data to use", 0.1, 1.0, 1.0, 0.1,
                       help="Use less data to train faster.")

name = st.selectbox("Model", ["Logistic Regression", "KNN", "Decision Tree", "Random Forest"])
c1, c2, c3 = st.columns(3)
if name == "Logistic Regression":
    C = c1.select_slider("C (inverse of regularisation)", [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], 1.0)
    cw = c2.selectbox("class_weight", [None, "balanced"])
    model = LogisticRegression(C=C, class_weight=cw, max_iter=2000)
elif name == "KNN":
    k = c1.slider("n_neighbors", 1, 201, 51, 2)
    w = c2.selectbox("weights", ["uniform", "distance"])
    model = KNeighborsClassifier(n_neighbors=k, weights=w)
elif name == "Decision Tree":
    d = c1.slider("max_depth", 1, 20, 6)
    leaf = c2.slider("min_samples_leaf", 1, 200, 50)
    cw = c3.selectbox("class_weight", [None, "balanced"])
    model = DecisionTreeClassifier(max_depth=d, min_samples_leaf=leaf, class_weight=cw,
                                   random_state=RANDOM_STATE)
else:
    n = c1.slider("n_estimators", 50, 500, 200, 50)
    d = c2.slider("max_depth (0 = no limit)", 0, 30, 12)
    leaf = c3.slider("min_samples_leaf", 1, 50, 5)
    cw = c1.selectbox("class_weight", [None, "balanced_subsample"])
    mf = c2.selectbox("max_features", ["sqrt", 0.3, 0.5])
    model = RandomForestClassifier(n_estimators=n, max_depth=d or None, min_samples_leaf=leaf,
                                   class_weight=cw, max_features=mf, n_jobs=-1,
                                   random_state=RANDOM_STATE)

threshold = st.slider("Decision threshold (predict 'yes' if probability ≥ threshold)", 0.05, 0.95, 0.5, 0.01)

if st.button("Train model", type="primary"):
    Xs, ys = X_train, y_train
    if sample < 1:
        Xs = X_train.sample(frac=sample, random_state=RANDOM_STATE)
        ys = y_train.loc[Xs.index]
    pipe = Pipeline([("prep", build_preprocessor(scale=scale, cap_quantile=cap)), ("model", model)])
    with st.spinner("Training..."):
        start = time.time()
        pipe.fit(Xs, ys)
        proba = pipe.predict_proba(X_val)[:, 1]
        seconds = time.time() - start
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, pred).ravel()
    st.success(f"Trained on {len(Xs):,} rows in {seconds:.1f} seconds.")
    m = st.columns(6)
    m[0].metric("Recall (TPR)", f"{recall_score(y_val, pred):.3f}")
    m[1].metric("TNR", f"{tn / (tn + fp):.3f}")
    m[2].metric("Precision", f"{precision_score(y_val, pred, zero_division=0):.3f}")
    m[3].metric("F1", f"{f1_score(y_val, pred):.3f}")
    m[4].metric("ROC-AUC", f"{roc_auc_score(y_val, proba):.3f}")
    m[5].metric("PR-AUC", f"{average_precision_score(y_val, proba):.3f}")
    cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["real no", "real yes"],
                      columns=["predicted no", "predicted yes"])
    st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                              title="Confusion matrix (validation set)"), width="stretch")
    if not scale and name in ("KNN", "Logistic Regression"):
        st.warning("Without scaling, KNN and Logistic Regression usually work worse. Compare the results!")

metrics = get_metrics()
if metrics:
    st.subheader("For comparison: tuned models from the notebook (GridSearchCV, 5-fold CV)")
    cv = pd.DataFrame(metrics["cv_results"]).set_index("model")
    cv["best parameters"] = cv["best parameters"].astype(str)
    st.dataframe(cv, width="stretch")
