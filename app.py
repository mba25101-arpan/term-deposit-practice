from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.experimental import enable_iterative_imputer  # noqa: F401

st.set_page_config(page_title="Term deposit campaign", layout="wide")
st.title("Term deposit campaign")
st.write("Estimate subscription probability before placing a campaign call.")

@st.cache_resource
def load_bundle():
    return joblib.load(Path(__file__).with_name("deposit.joblib"))

bundle = load_bundle()
record = {}
with st.form("customer"):
    columns = st.columns(3)
    for i, (name, spec) in enumerate(bundle["inputs"].items()):
        with columns[i % 3]:
            if "options" in spec:
                choice = st.selectbox(spec["label"], spec["options"])
                record[name] = np.nan if choice == "(missing)" else choice
            else:
                record[name] = st.number_input(spec["label"], value=spec["default"],
                                               min_value=spec["min"], max_value=spec["max"], step=1)
    score = st.form_submit_button("Estimate subscription")
if score:
    if record["previous"] == 0 and record["pdays"] != -1:
        st.error("Set days since previous contact to -1 when previous contacts are zero.")
    elif record["previous"] == 0 and record["poutcome"] in ("success", "failure", "other"):
        st.error("Choose unknown or missing for the previous outcome when previous contacts are zero.")
    else:
        row = pd.DataFrame([record])
        model = bundle["model"]
        prob = model.predict_proba(row)[0, list(model.classes_).index(1)]
        st.metric("Estimated subscription probability", f"{prob:.1%}")
        st.write("Predicted subscription:", "Yes" if prob >= bundle["threshold"] else "No")
        st.caption(f"Campaign decision threshold: {bundle['threshold']:.3f}.")
