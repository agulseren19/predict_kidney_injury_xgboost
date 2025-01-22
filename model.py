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
    y_true_01=np.array([1 if x == 'y' else 0 for x in y_true])
    y_pred_01=np.array([1 if x == 'y' else 0 for x in y_pred])
    return fbeta_score(y_true_01, y_pred_01, beta=3, average='binary')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="test.csv")
    parser.add_argument("--output", default="aki.csv")
    flags = parser.parse_args()
    r = csv.reader(open(flags.input))
    w = csv.writer(open(flags.output, "w"))
    w.writerow(("aki",))
    next(r) # skip headers
    for _ in r:
        # TODO: Implement a better model
        w.writerow((random.choice(["y", "n"]),))

if __name__ == "__main__":
    main()