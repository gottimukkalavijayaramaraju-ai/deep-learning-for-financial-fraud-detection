"""Score new transactions: python predict.py sample_transactions.csv"""
import sys
import joblib
import pandas as pd
import tensorflow as tf
from data import FEATURES


def main(path):
    model = tf.keras.models.load_model("outputs/model.keras")
    pre = joblib.load("outputs/preprocess.joblib")
    df = pd.read_csv(path)
    prob = model.predict(pre["scaler"].transform(df[FEATURES]), verbose=0).ravel()
    df["fraud_probability"] = prob.round(4)
    df["prediction"] = ["FRAUD" if p >= pre["threshold"] else "LEGIT" for p in prob]
    print(df[["Amount", "fraud_probability", "prediction"]].to_string(index=False))
    df.to_csv("outputs/predictions.csv", index=False)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python predict.py <transactions.csv>")
    main(sys.argv[1])
