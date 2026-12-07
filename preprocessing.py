"""Feature definitions and leakage-safe split for the synthetic disaster CSV."""
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "synthetic_disaster_events_2025.csv"
TARGET = "is_major_disaster"
CAT = ["disaster_type", "location"]
GEO = ["latitude", "longitude"]
IMPACT = ["affected_population", "estimated_economic_loss_usd", "infrastructure_damage_index"]
FORM_FIELDS = CAT + GEO + ["date"] + IMPACT
REQUIRED = FORM_FIELDS + ["event_id", "severity_level", "response_time_hours", "aid_provided", TARGET]
BOUNDS = {"latitude": (-90, 90), "longitude": (-180, 180), "severity_level": (1, 10),
          "affected_population": (0, float("inf")), "estimated_economic_loss_usd": (0, float("inf")),
          "infrastructure_damage_index": (0, 1), "response_time_hours": (0, float("inf"))}

def clean(raw):
    df = raw.copy()
    df.columns = df.columns.str.strip().str.lower()
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df.drop_duplicates()
    if df.event_id.isna().any() or df.event_id.duplicated().any():
        raise ValueError("Event IDs must be present and unique after exact deduplication.")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    if df.date.isna().any() or not df[TARGET].isin([0, 1]).all():
        raise ValueError("Dates and binary labels must be valid.")
    for name, (lo, hi) in BOUNDS.items():
        s = pd.to_numeric(df[name], errors="coerce")
        df[name] = s.where(s.between(lo, hi) & ~s.isin([float("inf"), float("-inf")]))
    for name in CAT + ["aid_provided"]:
        s = df[name].astype("string").str.strip().str.lower()
        s = s.mask(s.eq(""))
        df[name] = s.astype(object).where(s.notna(), float("nan"))
    return df.sort_values(["date", "event_id"]).reset_index(drop=True)

def split_dates(df):
    cutoff = df.date.iloc[int(.8 * len(df))]
    train, test = df[df.date < cutoff].copy(), df[df.date >= cutoff].copy()
    assert train.date.max() < test.date.min()
    return train, test

def features(df, scenario="assessment", engineered=False):
    numeric = [] if scenario == "onset" else IMPACT
    if scenario == "recorded_severity":
        numeric = numeric + ["severity_level"]
    if scenario not in {"onset", "assessment", "recorded_severity"}:
        raise ValueError("Unrecognized scenario.")
    x = df[CAT + GEO + numeric].copy()
    for name in CAT:
        s = x[name].astype("string").str.strip().str.lower()
        x[name] = s.astype(object).where(s.notna(), float("nan"))
    dates = pd.to_datetime(df["date"])
    x["event_month"] = dates.dt.month
    if engineered and scenario != "onset":
        # Avoid division by zero; leave the undefined ratio for training-only imputation.
        x["loss_per_affected_person"] = x["estimated_economic_loss_usd"].div(
            x["affected_population"].where(x["affected_population"].gt(0)))
    return x

def preprocessor(x):
    numeric = [col for col in x.columns if col not in CAT]
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("category", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                               ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT)
    ], verbose_feature_names_out=False)
