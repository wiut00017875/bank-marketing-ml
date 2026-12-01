import streamlit as st

from common import get_metrics, get_raw

st.set_page_config(page_title="Bank Marketing ML", page_icon="🏦", layout="wide")

st.title("🏦 Who will open a term deposit?")
st.markdown(
    """
A Portuguese bank called its clients by phone to sell a **term deposit**.
Most calls were not successful. This app shows how machine learning can help the bank
**choose which clients to call first**, so it can save time and money.

The data comes from the UCI Machine Learning Repository:
[Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing)
(Moro, Cortez and Rita, 2014; licence CC BY 4.0).
"""
)

raw = get_raw()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Phone calls (rows)", f"{len(raw):,}")
c2.metric("Input columns", raw.shape[1] - 1)
c3.metric("Subscribed ('yes')", f"{(raw['y'] == 'yes').mean():.1%}")
metrics = get_metrics()
if metrics:
    best = metrics["best_model"]
    best_row = next(r for r in metrics["test_results"] if r["model"] == best)
    c4.metric(f"Final model test PR-AUC ({best})", f"{best_row['PR-AUC']:.3f}")

st.subheader("How to use this app")
st.markdown(
    """
| Page | What you can do |
|---|---|
| **1 Data Exploration** | look at the data, summary statistics, charts and correlations |
| **2 Preprocessing** | see every cleaning step and try different settings |
| **3 Model Training** | train a model with your own hyperparameters and see the result |
| **4 Evaluation** | compare the four tuned models on the test set (dashboard) |
| **5 Prediction** | enter a client's details and get the chance of a "yes" |

Use the menu on the left to move between pages.
"""
)

st.info("Note: the column `duration` (length of the call) is **not used** by the models. "
        "It is only known after the call ends, so using it would be cheating (data leakage).")
