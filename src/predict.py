"""Load the course model and predict from one early impact assessment."""
from functools import lru_cache
import argparse
import json
import math
import joblib
import pandas as pd
from src.preprocessing import ROOT, FORM_FIELDS, BOUNDS, features

MODEL = ROOT / "models" / "disaster.joblib"

@lru_cache(maxsize=1)
def load_model():
    # Never load an untrusted pickle/joblib artifact.
    return joblib.load(MODEL)

def predict_one(event):
    row = {key: event[key] for key in FORM_FIELDS}
    for name in ("latitude","longitude","affected_population","estimated_economic_loss_usd","infrastructure_damage_index"):
        val=float(row[name]);lo,hi=BOUNDS[name]
        if not math.isfinite(val) or not lo <= val <= hi:
            raise ValueError(f"Invalid value for {name}")
        row[name]=val
    if not float(row["affected_population"]).is_integer():
        raise ValueError("Affected population must be a whole number.")
    if pd.isna(pd.to_datetime(row["date"],errors="coerce")):
        raise ValueError("Enter a valid event date.")
    for key in ["disaster_type","location"]:
        if not str(row[key]).strip():
            raise ValueError(f"Enter a value for {key}.")
    info=load_model()
    pipe=info["pipeline"]
    x=features(pd.DataFrame([row]),engineered=info["engineered"])
    out=int(pipe.predict(x)[0])
    response={"class":out,"label":"Major Disaster" if out else "Non-Major Disaster",
              "model":info["model_name"]}
    if hasattr(pipe,"predict_proba"):
        response["major_model_score"]=round(float(pipe.predict_proba(x)[0,1]),4)
    return response

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_file")
    args=parser.parse_args()
    with open(args.json_file,encoding="utf-8") as f:
        print(json.dumps(predict_one(json.load(f)),indent=2))
