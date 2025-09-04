# backend/models/train.py
import pandas as pd
import joblib
from lightgbm import LGBMClassifier
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score

os.makedirs("backend/models/artifacts", exist_ok=True)

df = pd.read_csv("data/processed_train.csv")
features = [c for c in df.columns if c != "label"]
X = df[features]
y = df["label"]

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = LGBMClassifier(n_estimators=200, learning_rate=0.1, random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "backend/models/artifacts/model.pkl")

# eval
y_proba = model.predict_proba(X_val)[:,1]
print("AUROC:", roc_auc_score(y_val, y_proba))
print("AUPRC:", average_precision_score(y_val, y_proba))

# store feature order explicitly
with open("backend/models/artifacts/features.json","w") as f:
    json.dump(features, f)

print("Saved model -> backend/models/artifacts/model.pkl")
