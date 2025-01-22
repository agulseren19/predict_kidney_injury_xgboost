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

def process_creatinine_features(df):
    """
    Extract multiple statistical features: mean, min, max, last value, slope (linear regression slope over time)
    from columns named creatinine_result_0, creatinine_result_1, ...
    Input:
        df(DataFrame): DataFrame which contains creatinine columns
    Returns:
        None
    """
    # Find columns with creatinine_result_ and make them numeric
    creat_cols=[c for c in df.columns if c.startswith("creatinine_result_")]

    for c in creat_cols:
        df[c]=pd.to_numeric(df[c], errors="coerce")

    df["mean_creatinine"]=df[creat_cols].mean(axis=1)
    df["min_creatinine"]=df[creat_cols].min(axis=1)
    df["max_creatinine"]=df[creat_cols].max(axis=1)

    # Last creatinine (the last non-NaN in row order)
    # Reverse each row's creat_cols, drop NaNs, and take first
    def last(row):
        for val in reversed(row):
            if pd.notna(val):
                return val
        return np.nan

    df["last_creatinine"]=df[creat_cols].apply(last, axis=1)

    # Slope approximates the rate of change via linear regression
    # Each creatinine_result_i is treated as a point: (i, creat[i]) for i=0..N
    # Then a simple linear regression slope is done. If fewer than 2 valid points->slope=0
    slopes=[]
    for idx, row in df[creat_cols].iterrows():
        xvals=[]
        yvals=[]
        for i, val in enumerate(row):
            if pd.notna(val):
                xvals.append(i)
                yvals.append(val)
        if len(xvals) < 2:
            slopes.append(0.0)
            continue
        x=np.array(xvals, dtype=float)
        y=np.array(yvals, dtype=float)
        # Linear regression to find slope using np.polyfit
        slope, intercept=np.polyfit(x, y, 1)
        slopes.append(slope)
    df["slope_creatinine"]=slopes

    # Fill any leftover NaNs
    df.fillna(0, inplace=True)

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
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset not found at {csv_path}")
    except pd.errors.EmptyDataError:
        raise ValueError(f"Empty dataset at {csv_path}")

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
    parser=argparse.ArgumentParser()
    parser.add_argument("--train", default="/data/training.csv")
    parser.add_argument("--input", default="/data/test.csv")
    parser.add_argument("--output", default="/data/aki.csv")
    flags=parser.parse_args()

    # Load training data
    x_train, y_train_str=read_dataset(flags.train, is_train=True)

    # y/n->1/0
    y_train=np.where(y_train_str=='y', 1, 0)

    # Split train and validation
    X_t, X_v, y_t, y_v=train_test_split(
        x_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    # Train XGBoost
    model=XGBClassifier(
        random_state=42,
        scale_pos_weight=5, # Class imbalance
        n_estimators=200, # More trees for better convergence
        max_depth=4,
        learning_rate=0.05, # Low learning rate for stability
        eval_metric="logloss"
    )
    model.fit(X_t, y_t)

    # Threshold tuning on validation set
    y_v_proba=model.predict_proba(X_v)[:, 1]
    # Convert y_val back to y/n only for computing f3 but keep numeric for thresholding.
    # Do a direct threshold search.
    best_f3=0
    best_thresh=0.5
    for thresh in np.linspace(0, 1, 101):
        y_v_pred_num=(y_v_proba >= thresh).astype(int)
        y_v_pred_str=np.where(y_v_pred_num==1, 'y', 'n')
        y_v_str=np.where(y_v==1, 'y', 'n')
        score=compute_f3(y_v_str, y_v_pred_str)
        if score>best_f3:
            best_f3=score
            best_thresh=thresh

    print(f"Best threshold on validation set: {best_thresh:.2f}")
    print(f"Validation F3 score: {best_f3:.4f}")

    # Predict on test
    x_test=read_dataset(flags.input, is_train=False)
    y_test_proba=model.predict_proba(x_test)[:, 1]
    y_test_pred_num=(y_test_proba >= best_thresh).astype(int)

    # 1/0->'y'/'n'
    y_test_pred_str=np.where(y_test_pred_num==1, 'y', 'n')

    # Save predictions
    with open(flags.output, "w", newline="") as f_out:
        w=csv.writer(f_out)
        w.writerow(["aki"])
        for pred in y_test_pred_str:
            w.writerow([pred])
    print(f"Predictions saved to: {flags.output}")

if __name__ == "__main__":
    main()