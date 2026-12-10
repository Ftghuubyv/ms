# Run:  streamlit run app.py
# Needs parking_artifacts.pkl (created by parking_project.py) in the same folder.
import datetime as dt

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Smart Parking Prediction", page_icon="🅿️", layout="centered")


# the saved model may contain KerasNet (when a deep model wins) -> must be importable
try:
    import keras_net  # noqa: F401
except Exception:
    pass


@st.cache_resource
def load_artifacts():
    return joblib.load("parking_artifacts.pkl")


art = load_artifacts()
pipe, le = art["pipeline"], art["label_encoder"]
lot_capacity = art["lot_capacity"]
low_t, med_t = art["thresholds"]


def build_rows(lot, capacity, day, times):
    rows = []
    for t in times:
        hf = t.hour + t.minute / 60
        dow = day.weekday()
        rows.append({
            "SystemCodeNumber": lot, "Capacity": capacity, "dow": dow,
            "hour_float": hf, "hour_sin": np.sin(2 * np.pi * hf / 24),
            "hour_cos": np.cos(2 * np.pi * hf / 24), "is_weekend": int(dow >= 5),
        })
    return pd.DataFrame(rows)


def predict_proba(rows):
    proba = pipe.predict_proba(rows)
    # columns follow le.classes_ order (High, Low, Medium) -> name them
    return pd.DataFrame(proba, columns=le.inverse_transform(pipe.classes_))


# ------------------------------------------------------------
st.title("🅿️ Smart Parking Availability Prediction")
st.caption("Predicts whether a car park will have Low / Medium / High free spaces "
           "using historical occupancy patterns.")

lot = st.selectbox("Car park", sorted(lot_capacity.keys()))
capacity = lot_capacity[lot]
st.write(f"Capacity: **{capacity}** spaces")

c1, c2 = st.columns(2)
day = c1.date_input("Date", dt.date.today())
time_sel = c2.time_input("Time", dt.time(12, 0))
st.info("Predictions are reliable between 07:00 and 16:30 only (the range covered by the data).")

if st.button("🔮 Predict availability", type="primary"):
    row = build_rows(lot, capacity, day, [time_sel])
    proba = predict_proba(row).iloc[0]
    label = proba.idxmax()
    colors = {"High": "🟢", "Medium": "🟠", "Low": "🔴"}
    meaning = {
        "High": f"more than {int(med_t * 100)}% of spaces free",
        "Medium": f"{int(low_t * 100)}-{int(med_t * 100)}% of spaces free",
        "Low": f"less than {int(low_t * 100)}% of spaces free",
    }
    st.subheader(f"{colors[label]} Predicted availability: {label}")
    st.write(f"({meaning[label]}, confidence {proba.max():.0%})")
    st.bar_chart(proba.reindex(["Low", "Medium", "High"]))

    # trend over the selected day
    times = [dt.time(h, m) for h in range(7, 17) for m in (0, 30)]
    trend = predict_proba(build_rows(lot, capacity, day, times))
    trend.index = [t.strftime("%H:%M") for t in times]
    st.markdown("**Availability trend during the day** (probability of each class)")
    st.line_chart(trend[["Low", "Medium", "High"]])

with st.expander("Model information"):
    st.write(f"Selected model: **{art['best_name']}**")
    st.dataframe(art["results"])
