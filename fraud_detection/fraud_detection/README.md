# Deep Learning for Financial Fraud Detection

A basic neural network (TensorFlow/Keras) that classifies transactions as legitimate or fraudulent.

## Run
Use Python 3.10 to 3.13.

    pip install -r requirements.txt
    python train.py
    python predict.py sample_transactions.csv

## Dataset
Without a dataset, the code generates synthetic data (50,000 rows, about 1% fraud),
so it runs immediately. Synthetic results do NOT reflect real-world performance.

For real results, download the Kaggle "Credit Card Fraud Detection" dataset (ULB),
place `creditcard.csv` in this folder and run `python train.py` again.

## Method
1. Stratified 70/15/15 train/validation/test split
2. Feature scaling fitted on training data only
3. Dense network 64-32-16-1 with batch normalization and dropout
4. Class weights to handle imbalance, early stopping on validation PR-AUC
5. Decision threshold chosen on validation data
6. Evaluation with precision, recall, F1, ROC-AUC and PR-AUC (accuracy is misleading here)

`sample_transactions.csv` is 15 legitimate and 5 fraud rows from the full data (some seen in training), for demonstrating
`predict.py` only, not for evaluation.

## Files
- `data.py`: data loading and synthetic generator
- `train.py`: training and evaluation
- `predict.py`: scoring new transactions
- `outputs/`: model, report and plots (created by training)
