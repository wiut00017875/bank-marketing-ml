import pandas as pd
import streamlit as st

from common import MODEL_NAMES, get_metrics, get_model, get_raw, need_models
from src.bank_ml import add_features, clean

st.set_page_config(page_title="Prediction", page_icon="🎯", layout="wide")
st.title("🎯 Predict for one client")
need_models()

raw = get_raw()
metrics = get_metrics()


def options(col):
    return sorted(raw[col].unique())


# Typical economic values (median of each month in the data) help the user fill the form
econ = raw.groupby("month")[["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m",
                              "nr.employed"]].median()

with st.form("client"):
    st.subheader("Client")
    c = st.columns(4)
    age = c[0].number_input("Age", 17, 100, 35)
    job = c[1].selectbox("Job", options("job"), index=options("job").index("admin."))
    marital = c[2].selectbox("Marital status", options("marital"), index=options("marital").index("married"))
    education = c[3].selectbox("Education", options("education"),
                               index=options("education").index("university.degree"))
    c = st.columns(3)
    default = c[0].selectbox("Credit in default?", options("default"))
    housing = c[1].selectbox("Housing loan?", options("housing"))
    loan = c[2].selectbox("Personal loan?", options("loan"))

    st.subheader("Campaign")
    c = st.columns(4)
    contact = c[0].selectbox("Contact type", options("contact"))
    month = c[1].selectbox("Month", ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], index=2)
    day = c[2].selectbox("Day of week", ["mon", "tue", "wed", "thu", "fri"])
    campaign = c[3].number_input("Calls in this campaign (incl. this one)", 1, 60, 1)
    c = st.columns(3)
    previous = c[0].number_input("Calls in earlier campaigns", 0, 10, 0)
    poutcome = c[1].selectbox("Result of earlier campaign", ["nonexistent", "failure", "success"])
    pdays = c[2].number_input("Days since last earlier call (999 = never)", 0, 999, 999)

    st.subheader("Economy (default = typical value for the chosen month)")
    use_month = st.checkbox("Use typical values for the chosen month", value=True)
    c = st.columns(3)
    cpi = c[0].number_input("Consumer price index", 92.0, 95.0, 93.9)
    cci = c[1].number_input("Consumer confidence index", -51.0, -26.0, -40.0)
    eur = c[2].number_input("Euribor 3-month rate", 0.5, 5.1, 4.0)

    model_name = st.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(metrics["best_model"]))
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    e = econ.loc[month] if use_month else None
    row = pd.DataFrame([{
        "age": age, "job": job, "marital": marital, "education": education, "default": default,
        "housing": housing, "loan": loan, "contact": contact, "month": month, "day_of_week": day,
        "duration": 0, "campaign": campaign, "pdays": pdays, "previous": previous, "poutcome": poutcome,
        "emp.var.rate": 0.0,
        "cons.price.idx": e["cons.price.idx"] if use_month else cpi,
        "cons.conf.idx": e["cons.conf.idx"] if use_month else cci,
        "euribor3m": e["euribor3m"] if use_month else eur,
        "nr.employed": 0.0,
    }])
    X = add_features(clean(row))
    proba = get_model(model_name).predict_proba(X)[0, 1]
    threshold = metrics["thresholds"][model_name]
    st.metric("Chance that the client says 'yes'", f"{proba:.1%}",
              delta=f"{proba - 0.113:+.1%} vs average client (11.3%)")
    if proba >= threshold:
        st.success(f"Recommendation: **CALL this client** (probability ≥ threshold {threshold:.2f}).")
    else:
        st.warning(f"Recommendation: **low priority** (probability < threshold {threshold:.2f}).")
    with st.expander("Data sent to the model"):
        st.dataframe(X)
