import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from common import get_prepared, get_raw, get_splits
from src.bank_ml import (CATEGORICAL_FEATURES, CORRELATED_COLUMNS, LEAKY_COLUMNS,
                         NUMERIC_FEATURES, UNKNOWN_AS_MISSING, build_preprocessor, clean)

st.set_page_config(page_title="Preprocessing", page_icon="🧹", layout="wide")
st.title("🧹 Data Preprocessing")
st.markdown("Each step below is in `src/bank_ml.py`. The notebook and this app use the same code.")

raw = get_raw()
cleaned = clean(raw)
prepared = get_prepared()

st.header("Step 1 – Remove duplicates")
st.write(f"Rows before: **{len(raw):,}**, duplicated rows: **{raw.duplicated().sum()}**, "
         f"rows after: **{len(raw.drop_duplicates()):,}**.")

st.header("Step 2 – Drop columns")
st.markdown(f"""
- **Leakage:** `{', '.join(LEAKY_COLUMNS)}` – the call length is known only after the call.
- **Very high correlation:** `{', '.join(CORRELATED_COLUMNS)}` – both have correlation > 0.9 with `euribor3m`.
""")
st.dataframe(raw[["emp.var.rate", "euribor3m", "nr.employed"]].corr().round(3))

st.header("Step 3 – Missing values")
st.markdown(f"In `{', '.join(UNKNOWN_AS_MISSING)}` the value **'unknown'** is changed to a missing value. "
            "Later the pipeline fills it with the most frequent value of the training set. "
            "In `default`, 'unknown' is kept as its own category, because 21% of rows have it and "
            "it carries information.")
miss = pd.DataFrame({"unknown in raw data": (raw[UNKNOWN_AS_MISSING + ["default"]] == "unknown").sum(),
                     "missing after cleaning": cleaned[UNKNOWN_AS_MISSING + ["default"]].isna().sum()})
st.dataframe(miss)

st.header("Step 4 – Fix data errors (pdays = 999)")
st.markdown("`pdays = 999` should mean 'never contacted before'. But many of these clients have `previous > 0`:")
st.dataframe(pd.crosstab(raw.pdays == 999, raw.poutcome, rownames=["pdays == 999"]))
st.markdown("So we create `was_contacted_before` from `previous`, and `days_since_last` keeps only the real "
            "day counts (others are filled with -1).")

st.header("Step 5 – Feature engineering")
st.dataframe(prepared[["age", "age_group", "campaign", "previous", "total_contacts",
                       "was_contacted_before", "days_since_last"]].head(10), width="stretch")
rate = prepared.groupby("age_group")["y"].mean().reindex(["<=25", "26-35", "36-50", "51-65", "65+"])
st.plotly_chart(px.bar(rate, labels={"value": "share of 'yes'", "age_group": "age group"},
                       title="New feature: age_group vs subscription rate"), width="stretch")

st.header("Step 6 – Outliers: try the capping level")
q = st.slider("Cap values above this percentile", 0.90, 1.00, 0.99, 0.01,
              help="1.00 means no capping.")
col = st.selectbox("Column", ["campaign", "previous", "total_contacts"])
limit = prepared[col].quantile(q)
capped = np.minimum(prepared[col], limit)
c1, c2 = st.columns(2)
c1.plotly_chart(px.box(prepared, y=col, title=f"{col} – before"), width="stretch")
c2.plotly_chart(px.box(y=capped, title=f"{col} – after capping at {limit:.0f}"), width="stretch")
st.caption(f"{(prepared[col] > limit).sum()} values are changed. In the models the limit is learned "
           "on the training set only.")

st.header("Step 7 – Encoding, scaling and split")
X_train, X_val, X_test, y_train, y_val, y_test = get_splits()
st.dataframe(pd.DataFrame({"rows": [len(X_train), len(X_val), len(X_test)],
                           "share of 'yes'": [y_train.mean(), y_val.mean(), y_test.mean()]},
                          index=["train (70%)", "validation (15%)", "test (15%)"]).round(4))
scale = st.checkbox("Use StandardScaler", value=True)
pre = build_preprocessor(scale=scale, cap_quantile=q)
Xt = pre.fit_transform(X_train)
names = pre.get_feature_names_out()
st.write(f"Numeric features: {len(NUMERIC_FEATURES)}, categorical features: {len(CATEGORICAL_FEATURES)} "
         f"→ **{Xt.shape[1]} columns** after one-hot encoding.")
st.dataframe(pd.DataFrame(Xt[:, :len(NUMERIC_FEATURES)], columns=names[:len(NUMERIC_FEATURES)])
             .describe().loc[["mean", "std", "min", "max"]].round(2), width="stretch")
st.caption("With scaling, every numeric column has mean ≈ 0 and std ≈ 1. "
           "This is important for KNN and Logistic Regression.")
