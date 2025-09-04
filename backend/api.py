# backend/api.py
from fastapi import FastAPI, UploadFile, File, HTTPException
import joblib, json, os
import pandas as pd
from backend.scanner.scanner import scan_report_from_filelike
import shap
import numpy as np

app = FastAPI(title="SEPSIS GUARD API")

ARTIFACT_DIR = "backend/models/artifacts"
MODEL_PATH = os.path.join(ARTIFACT_DIR, "model.pkl")
FEATURES_PATH = os.path.join(ARTIFACT_DIR, "features.json")
MEDIANS_PATH = os.path.join(ARTIFACT_DIR, "medians.json")

# Load artifacts at startup
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Model artifact not found. Run training first.")

MODEL = joblib.load(MODEL_PATH)
with open(FEATURES_PATH,"r") as f:
    FEATURES = json.load(f)
with open(MEDIANS_PATH,"r") as f:
    MEDIANS = json.load(f)

# create shap explainer (fast for tree models)
EXPLAINER = shap.TreeExplainer(MODEL)

def featurize_input(raw_dict):
    # Build DataFrame with correct feature order, fill missing with medians
    row = {}
    for feat in FEATURES:
        if feat in raw_dict and raw_dict[feat] is not None:
            row[feat] = raw_dict[feat]
        else:
            # if medians don't have engineered features, fallback to 0
            row[feat] = MEDIANS.get(feat, 0.0)
    df = pd.DataFrame([row], columns=FEATURES)
    return df

@app.get("/health")
def health():
    return {"status":"ok"}

@app.post("/scan-report")
async def scan_report(file: UploadFile = File(...)):
    try:
        result = scan_report_from_filelike(file.file, file.filename)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict")
async def predict(payload: dict):
    try:
        df = featurize_input(payload)
        proba = float(MODEL.predict_proba(df)[0,1])
        tier = "High" if proba >= 0.7 else "Medium" if proba >= 0.4 else "Low"
        return {"risk_score": proba, "tier": tier}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/explain")
async def explain(payload: dict):
    try:
        df = featurize_input(payload)
        shap_values = EXPLAINER.shap_values(df)
        # shap_values could be list (for multiclass) or array
        if isinstance(shap_values, list):
            sv = shap_values[1]  # class 1 shap values
        else:
            sv = shap_values
        vec = sv[0]  # first sample
        feats = FEATURES
        pairs = list(zip(feats, vec))
        pairs_sorted = sorted(pairs, key=lambda x: abs(x[1]), reverse=True)[:5]
        out = [{"feature": f, "shap_value": float(v), "direction": "increase" if v>0 else "decrease"} for f,v in pairs_sorted]
        return {"top5": out}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
