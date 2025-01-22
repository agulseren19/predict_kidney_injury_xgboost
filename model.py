#!/usr/bin/env python3

import argparse
import csv
import random
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import fbeta_score

def compute_f3(y_true, y_pred):
    """
    Compute F3=(1 + beta^2) * (precision * recall) / (beta^2 * precision + recall)
    Input:
        y_true (array): true labels
        y_pred (array): predicted labels
    Returns:
        float: F3 score
    """
    # y/n to 1/0
    y_true_num=np.array([1 if x == 'y' else 0 for x in y_true])
    y_pred_num=np.array([1 if x == 'y' else 0 for x in y_pred])
    return fbeta_score(y_true_num, y_pred_num, beta=3, average='binary')


def read_dataset(csv_path, is_train=True):
    """
    Reads CSV and creates features: numeric sex, age as numeric, advanced creatinine features
    Input:
        csv_path (str): Path to CSV file
        is_train (bool): Boolean which shows if dataset is for training
    Returns:
      X (DataFrame): DataFrame of features
      y : if is_train=False None, else an array of 'y'/'n'
    """
    df=pd.read_csv(csv_path)

    # Convert sex: m->1, f->0
    df["sex_num"]=df["sex"].map({"m": 1, "f": 0})
    # Convert age to numeric
    df["age"]=pd.to_numeric(df["age"], errors="coerce").fillna(0)

    # Extract advanced creatinine features
    process_creatinine_features(df)

    feature_cols=[
        "age",
        "sex_num",
        "mean_creatinine",
        "min_creatinine",
        "max_creatinine",
        "last_creatinine",
        "slope_creatinine",
    ]

    X=df[feature_cols].copy()
    if is_train:
        y=df["aki"].fillna("n").values
        return X, y
    else:
        return X

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="test.csv")
    parser.add_argument("--output", default="aki.csv")
    flags = parser.parse_args()
    # Load training data
    x_train, y_train_str=read_dataset(flags.train, is_train=True)
    w.writerow(("aki",))
    next(r) # skip headers
    for _ in r:
        # TODO: Implement a better model
        w.writerow((random.choice(["y", "n"]),))

if __name__ == "__main__":
    main()