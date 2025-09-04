# backend/models/featurize.py
import pandas as pd
import json
import numpy as np

def featurize(in_csv="data/sepsis_raw.csv", out_csv="data/processed_train.csv"):
    df = pd.read_csv(in_csv)
    # Example engineered features (easy & explainable)
    df["map_low"] = (df["map"] < 65).astype(int)
    df["lactate_high"] = (df["lactate"] > 2.0).astype(int)
    df["sofa_proxy_count"] = ((df["map"]<65).astype(int) + (df["platelets"]<100).astype(int) + (df["creatinine"]>2.0).astype(int))
    # keep a set of features
    feature_cols = ["heart_rate","resp_rate","spo2","map","temp","wbc","platelets","lactate",
                    "creatinine","bilirubin","glucose","age","map_low","lactate_high","sofa_proxy_count"]
    df[feature_cols + ["label"]].to_csv(out_csv, index=False)
    # compute medians for imputing at serving time
    medians = df[feature_cols].median().to_dict()
    with open("backend/models/artifacts/medians.json","w") as f:
        json.dump(medians, f)
    # store feature list
    with open("backend/models/artifacts/features.json","w") as f:
        json.dump(feature_cols, f)
    print("Featurized ->", out_csv)

if __name__ == "__main__":
    featurize()
