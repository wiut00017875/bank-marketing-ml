import pandas as pd
import plotly.express as px
import streamlit as st

from common import COLORS, get_raw

st.set_page_config(page_title="Data Exploration", page_icon="🔎", layout="wide")
st.title("🔎 Data Exploration")

raw = get_raw()
numeric = raw.select_dtypes("number").columns.tolist()
categorical = [c for c in raw.select_dtypes(exclude="number").columns if c != "y"]

# ---- Filters -------------------------------------------------------------
with st.sidebar:
    st.header("Filters")
    age = st.slider("Age", int(raw.age.min()), int(raw.age.max()), (int(raw.age.min()), int(raw.age.max())))
    jobs = st.multiselect("Job", sorted(raw.job.unique()), default=[])
    contact = st.multiselect("Contact type", sorted(raw.contact.unique()), default=[])

data = raw[raw.age.between(*age)]
if jobs:
    data = data[data.job.isin(jobs)]
if contact:
    data = data[data.contact.isin(contact)]

c1, c2, c3 = st.columns(3)
c1.metric("Rows after filters", f"{len(data):,}")
c2.metric("Subscription rate", f"{(data.y == 'yes').mean():.1%}" if len(data) else "–")
c3.metric("Duplicated rows", int(data.duplicated().sum()))

if data.empty:
    st.warning("No rows match these filters.")
    st.stop()

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Data", "Summary statistics", "Distributions", "Correlation", "Target rate by category"])

with tab1:
    st.dataframe(data.head(200), width="stretch")
    st.caption("First 200 rows. Each row is one phone call.")

with tab2:
    s = data[numeric].describe().T
    s["variance"] = data[numeric].var()
    s["skew"] = data[numeric].skew()
    st.dataframe(s.round(2), width="stretch")
    unknown = (data == "unknown").sum()
    st.markdown("**'unknown' values (these are missing values):**")
    st.dataframe(unknown[unknown > 0].to_frame("count"))

with tab3:
    col = st.selectbox("Numeric column", numeric, index=numeric.index("age"))
    kind = st.radio("Chart type", ["Histogram", "Box plot"], horizontal=True)
    if kind == "Histogram":
        fig = px.histogram(data, x=col, color="y", barmode="overlay", nbins=40, color_discrete_map=COLORS)
    else:
        fig = px.box(data, x="y", y=col, color="y", color_discrete_map=COLORS)
    st.plotly_chart(fig, width="stretch")

with tab4:
    corr_df = data[numeric].copy()
    corr_df["y"] = (data.y == "yes").astype(int)
    corr = corr_df.corr().round(2)
    st.plotly_chart(px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                              aspect="auto"), width="stretch")
    st.caption("emp.var.rate, euribor3m and nr.employed are very strongly correlated (> 0.9).")

with tab5:
    col = st.selectbox("Categorical column", categorical, index=categorical.index("month"))
    rate = data.groupby(col).agg(rate=("y", lambda s: (s == "yes").mean()), calls=("y", "size")).reset_index()
    fig = px.bar(rate.sort_values("rate"), x=col, y="rate", hover_data=["calls"],
                 labels={"rate": "share of 'yes'"})
    fig.add_hline(y=(data.y == "yes").mean(), line_dash="dash", line_color="red",
                  annotation_text="average")
    st.plotly_chart(fig, width="stretch")
