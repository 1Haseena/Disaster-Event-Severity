from datetime import date, datetime, timezone
from pathlib import Path
import json
import sys
import streamlit as st

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.predict import load_model, predict_one
from src.preprocessing import ROOT

st.set_page_config(page_title="Disaster Event Severity",page_icon="🌐")
st.title("Disaster Event Severity Prediction")
st.caption("Innomatics ML project • Early impact assessment • Synthetic data")
st.warning("Educational prototype only. Not an emergency warning or resource-allocation system.")
st.write("Enter impact estimates available at the initial assessment. Aid, response time and the recorded severity level are deliberately not used.")
try:
    info=load_model()
except FileNotFoundError:
    st.error("Model not found. Run: python -m src.train")
    st.stop()

with st.form("event"):
    one,two=st.columns(2)
    with one:
        disaster=st.selectbox("Disaster type",[x.title() for x in info["types"]])
        loc=st.selectbox("Location",[x.title() for x in info["locations"]])
        event_date=st.date_input("Event date",value=date(2025,9,1))
        lat=st.number_input("Latitude",min_value=-90.0,max_value=90.0,value=22.13)
    with two:
        lon=st.number_input("Longitude",min_value=-180.0,max_value=180.0,value=78.02)
        population=st.number_input("Affected population",min_value=0,value=1500,step=1)
        loss=st.number_input("Estimated economic loss (USD)",min_value=0.0,value=200000.0,step=1000.0)
        damage=st.slider("Infrastructure damage index",0.0,1.0,0.25)
    submit=st.form_submit_button("Predict disaster class",type="primary")

if submit:
    try:
        result=predict_one({"disaster_type":disaster,"location":loc,"date":str(event_date),
          "latitude":lat,"longitude":lon,"affected_population":population,
          "estimated_economic_loss_usd":loss,"infrastructure_damage_index":damage})
        st.subheader(f'{result["class"]} · {result["label"]}')
        if "major_model_score" in result:
            st.write(f'Major-class model score: {result["major_model_score"]:.1%} (not a calibrated risk estimate)')
        st.caption(f'Model: {result["model"]} · Held-out average precision: {info["test_average_precision"]:.3f}')
        try:
            with (ROOT/"reports"/"prediction_log.jsonl").open("a",encoding="utf-8") as log:
                log.write(json.dumps({"time_utc":datetime.now(timezone.utc).isoformat(),**result})+"\n")
        except OSError:
            st.caption("Prediction logging is unavailable in this environment.")
    except (ValueError,KeyError) as err:
        st.error(f"Please check your inputs: {err}")

with st.expander("What does this model actually tell us?"):
    st.write("The CSV is synthetic. Its recorded severity is almost the same as the target; that relationship does not prove forecasting ability. The demo shows the model pipeline, not validated disaster risk.")
