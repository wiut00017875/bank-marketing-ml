import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (confusion_matrix, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_curve)

from common import MODEL_NAMES, get_metrics, get_model, get_splits, need_models

st.set_page_config(page_title="Evaluation", page_icon="📊", layout="wide")
st.title("📊 Model Evaluation Dashboard")
need_models()

metrics = get_metrics()
X_train, X_val, X_test, y_train, y_val, y_test = get_splits()


@st.cache_data
def test_probabilities():
    return {n: get_model(n).predict_proba(X_test)[:, 1] for n in MODEL_NAMES}


probs = test_probabilities()

st.markdown(f"All numbers are on the **test set** ({len(X_test):,} clients, "
            f"{y_test.mean():.1%} 'yes'). Thresholds were chosen on the validation set. "
            f"Final model (chosen by 5-fold cross-validation on the training set, not by the test set): **{metrics['best_model']}**.")

res = pd.DataFrame(metrics["test_results"]).set_index("model")
st.dataframe(res.style.highlight_max(axis=0, subset=res.columns[1:], color="#c6e2c6").format(precision=3),
             width="stretch")

metric = st.selectbox("Compare models by", ["PR-AUC", "ROC-AUC", "F1", "TPR (Recall)", "Precision", "TNR",
                                            "Accuracy"])
st.plotly_chart(px.bar(res.reset_index(), x="model", y=metric, text_auto=".3f",
                       title=f"{metric} on the test set"), width="stretch")

c1, c2 = st.columns(2)
roc, pr = go.Figure(), go.Figure()
for n in MODEL_NAMES:
    fpr, tpr, _ = roc_curve(y_test, probs[n])
    roc.add_trace(go.Scatter(x=fpr, y=tpr, name=n, mode="lines"))
    p, r, _ = precision_recall_curve(y_test, probs[n])
    pr.add_trace(go.Scatter(x=r, y=p, name=n, mode="lines"))
roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="random", line=dict(dash="dash", color="grey")))
roc.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate")
pr.add_hline(y=y_test.mean(), line_dash="dash", line_color="grey", annotation_text="random")
pr.update_layout(title="Precision-Recall curve", xaxis_title="Recall", yaxis_title="Precision")
c1.plotly_chart(roc, width="stretch")
c2.plotly_chart(pr, width="stretch")

st.header("Try a different threshold")
name = st.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(metrics["best_model"]))
t = st.slider("Threshold", 0.01, 0.99, float(round(metrics["thresholds"][name], 2)), 0.01)
pred = (probs[name] >= t).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
k = st.columns(5)
k[0].metric("Clients to call", f"{tp + fp:,}")
k[1].metric("Subscribers found", f"{tp:,} of {tp + fn:,}")
k[2].metric("Recall", f"{recall_score(y_test, pred):.3f}")
k[3].metric("Precision", f"{precision_score(y_test, pred, zero_division=0):.3f}")
k[4].metric("F1", f"{f1_score(y_test, pred):.3f}")
cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["real no", "real yes"], columns=["predicted no", "predicted yes"])
st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues", title=f"Confusion matrix – {name}"),
                width="stretch")

st.header("Business view: cumulative gains")
gains = go.Figure()
for n in MODEL_NAMES:
    order = np.argsort(-probs[n])
    cum = np.cumsum(y_test.values[order]) / y_test.sum()
    share = np.arange(1, len(cum) + 1) / len(cum)
    gains.add_trace(go.Scatter(x=share[::20], y=cum[::20], name=n, mode="lines"))
gains.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="random calling", line=dict(dash="dash", color="grey")))
gains.update_layout(xaxis_title="Share of clients called (best scores first)",
                    yaxis_title="Share of all subscribers found", xaxis_tickformat=".0%", yaxis_tickformat=".0%")
st.plotly_chart(gains, width="stretch")
st.dataframe(pd.DataFrame(metrics["gains"]).T, width="stretch")

st.header(f"Most important features ({metrics['best_model']}, permutation importance on the validation set)")
imp = pd.Series(metrics["importance"]).sort_values().tail(12)
st.plotly_chart(px.bar(imp, orientation="h", labels={"value": "drop in PR-AUC", "index": "feature"}),
                width="stretch")
