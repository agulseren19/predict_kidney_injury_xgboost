# SWEMLS: Coursework 1 Training: Acute Kidney Injury (AKI) Prediction

## Overview
model.py uses patent data to predict Acute Kidney Injury (AKI). To determine if a patient is at risk of AKI, the script calculates creatinine-related features (mean, min, max, last value, and slope) and trains an XGBoost classifier.  For a test dataset, it outputs predictions (`y` or `n`).

---
## How To Run
docker build -t coursework1 .
docker run -v $(pwd)/data:/data coursework1

## How It Works

### Data Reading
- **Training Data**: Using the --train parameter, reads training.csv , which contains patient demographics, creatinine test results, and AKI labels.
- **Test Data**: Using the --input parameter, reads test.csv file

### Feature Engineering
- Uses each patient's past creatinine readings to compute several summary statistics, including mean, min, max, most recent, and slope over time. These show the trends in creatinine levels, which correlate with AKI risk.

### Model Training and Threshold Tuning
- Uses the training dataset to train an **XGBoost** model. Because of its high performance on tabular data , XGBoost is perfect for structured datasets like this one. Class imbalance, less AKI cases than non-AKI cases, are handled by the scale_pos_weight parameter without requiring oversampling or undersampling. Also, XGBoost helps understanding which features most affect the model's predictions and is used in production settings.

- Splits off 20% of the training data as a validation set to tune the decision threshold, aiming to maximize the F3 score

### Prediction
- Uses the optimal threshold determined from the validation set to predict AKI (y or n) on test data.
- Saves predictions in aki.csv.

### Testing
- F3 score is printed to automatically test that the implementation works



---

## Requirements & Third-Party Libraries

### Python 3.12+
### Dependencies
- **NumPy (numpy)**
    - Important for array manipulation, linear algebra, and data transformation.
- **Pandas (pandas)**
    - Simplifies data loading and cleaning, providing DataFrame operations for feature engineer and CSV I/O.
- **scikit-learn (scikit-learn)**
    - Used for model evaluation (`fbeta_score`), train-validation splitting, and utilities.
- **XGBoost (xgboost)**
    - A leading gradient boosting library known for efficiency, accuracy, and scalability. 


