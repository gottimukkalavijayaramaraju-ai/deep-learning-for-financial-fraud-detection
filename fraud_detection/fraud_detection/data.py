"""Load the transaction data, or generate synthetic data if no CSV is present."""
import os
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

DATA_PATH = "creditcard.csv"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]


def make_synthetic(n=50000, fraud_rate=0.01, seed=42):
    X, y = make_classification(
        n_samples=n, n_features=28, n_informative=12, n_redundant=6,
        weights=[1 - fraud_rate], class_sep=1.2, flip_y=0.001, random_state=seed)
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(X, columns=FEATURES[:28])
    df["Time"] = np.sort(rng.uniform(0, 172800, n))
    df["Amount"] = rng.lognormal(3.0 + 0.6 * y, 1.2).round(2)
    df["Class"] = y
    return df


def load_data(path=DATA_PATH):
    if os.path.exists(path):
        print(f"Using real dataset: {path}")
        df = pd.read_csv(path)
    else:
        print("creditcard.csv not found, using SYNTHETIC demo data.")
        df = make_synthetic()
    missing = set(FEATURES + ["Class"]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return df
