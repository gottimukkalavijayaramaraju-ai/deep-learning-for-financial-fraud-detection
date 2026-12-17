"""Train a deep neural network to detect fraudulent transactions."""
import os
import joblib
import matplotlib
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             average_precision_score, classification_report,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from data import FEATURES, load_data

OUT = "outputs"


def build_model(n_features):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_features,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")])
    return model


def main():
    tf.keras.utils.set_random_seed(42)
    os.makedirs(OUT, exist_ok=True)
    df = load_data()
    X, y = df[FEATURES], df["Class"].values

    # 70% train, 15% validation, 15% test, keeping the fraud ratio
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=42)

    scaler = StandardScaler().fit(X_train)  # fit on training data only
    X_train, X_val, X_test = map(scaler.transform, (X_train, X_val, X_test))

    # Give the rare fraud class more weight
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)

    model = build_model(X_train.shape[1])
    stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_pr_auc", mode="max", patience=8, restore_best_weights=True)
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                        epochs=50, batch_size=256, callbacks=[stop],
                        class_weight=dict(enumerate(weights)), verbose=2)

    # Pick the decision threshold with the best F1 on validation data
    val_prob = model.predict(X_val, verbose=0).ravel()
    p, r, t = precision_recall_curve(y_val, val_prob)
    f1 = 2 * p * r / (p + r + 1e-9)
    threshold = float(t[f1[:-1].argmax()])

    prob = model.predict(X_test, verbose=0).ravel()
    pred = (prob >= threshold).astype(int)
    report = (f"Threshold: {threshold:.4f}\n"
              f"ROC-AUC: {roc_auc_score(y_test, prob):.4f}\n"
              f"PR-AUC: {average_precision_score(y_test, prob):.4f}\n\n"
              + classification_report(y_test, pred, target_names=["Legit", "Fraud"], digits=4))
    print(report)
    with open(f"{OUT}/report.txt", "w") as f:
        f.write(report)

    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["Legit", "Fraud"])
    plt.savefig(f"{OUT}/confusion_matrix.png"); plt.close()
    PrecisionRecallDisplay.from_predictions(y_test, prob)
    plt.savefig(f"{OUT}/pr_curve.png"); plt.close()
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="validation")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
    plt.savefig(f"{OUT}/loss_curve.png"); plt.close()

    model.save(f"{OUT}/model.keras")
    joblib.dump({"scaler": scaler, "threshold": threshold}, f"{OUT}/preprocess.joblib")

    sample = pd.concat([df[df.Class == 0].sample(15, random_state=1),
                        df[df.Class == 1].sample(5, random_state=1)])
    sample.to_csv("sample_transactions.csv", index=False)


if __name__ == "__main__":
    main()
