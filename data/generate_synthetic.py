import pandas as pd
import numpy as np

np.random.seed(42)
n = 1000

def rand_range(a,b,size=n): 
    return np.random.uniform(a,b,size)

df = pd.DataFrame({
    "heart_rate": rand_range(50,140),
    "resp_rate": rand_range(10,36),
    "spo2": rand_range(85,100),
    "map": rand_range(50,110),
    "temp": rand_range(35.0,40.5),
    "wbc": rand_range(4.0,25.0),
    "platelets": rand_range(50,400),
    "lactate": rand_range(0.5,6.0),
    "creatinine": rand_range(0.5,4.0),
    "bilirubin": rand_range(0.1,5.0),
    "glucose": rand_range(60,350),
    "age": np.random.randint(18,90,size=n),
})

# simple label heuristic
df["label"] = ((df["lactate"]>3.0) | ((df["map"]<65) & (df["wbc"]>12))).astype(int)

df.to_csv("data/sepsis_raw.csv", index=False)
print("✅ Wrote data/sepsis_raw.csv")
