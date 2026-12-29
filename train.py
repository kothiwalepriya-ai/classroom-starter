"""Train the classroom churn pipeline on the original IBM CSV."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Telco-Customer-Churn.csv"
MODEL_PATH = ROOT / "telco-churn.joblib"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = ["Contract"]
COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "Churn",
]


def load_data():
    df = pd.read_csv(DATA_PATH)
    if df.shape != (7043, 21) or df.columns.tolist() != COLUMNS:
        raise ValueError("Expected the original IBM CSV with 7,043 rows and 21 columns.")
    if df["customerID"].duplicated().any() or df["customerID"].isna().any():
        raise ValueError("Expected one row per customer.")
    if set(df["Churn"]) != {"No", "Yes"}:
        raise ValueError("Expected Churn labels No and Yes.")

    # Parse blanks as missing numbers without learning anything from the data.
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].str.strip().replace("", np.nan), errors="raise"
    )
    return df


def train():
    df = load_data()
    print("Shape:", df.shape)
    print("Data types:\n", df.dtypes)
    print("Missing after parsing:\n", df.isna().sum())
    print("Duplicate rows:", df.duplicated().sum())
    print("Churn counts:\n", df["Churn"].value_counts())

    # Select four fields available at prediction time. Omit customerID and Churn.
    X = df[NUMERIC + CATEGORICAL]
    y = df["Churn"].map({"No": 0, "Yes": 1})
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    model = Pipeline([
        ("preprocess", preprocess),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    print(f"Train/test rows: {len(X_train)}/{len(X_test)}")
    print(f"Majority baseline accuracy: {accuracy_score(y_test, np.zeros_like(y_test)):.4f}")
    print(f"Accuracy:  {accuracy_score(y_test, predicted):.4f}")
    print(f"Precision: {precision_score(y_test, predicted):.4f}")
    print(f"Recall:    {recall_score(y_test, predicted):.4f}")
    print(f"F1:        {f1_score(y_test, predicted):.4f}")
    print("Confusion matrix (actual rows, predicted columns; order No, Yes):")
    print(confusion_matrix(y_test, predicted, labels=[0, 1]))

    joblib.dump(model, MODEL_PATH)
    reloaded = joblib.load(MODEL_PATH)  # Only load the trusted local artifact.
    np.testing.assert_array_equal(reloaded.predict(X_test), predicted)
    np.testing.assert_allclose(reloaded.predict_proba(X_test), model.predict_proba(X_test))
    print("Verified saved labels and probabilities:", MODEL_PATH.name)


if __name__ == "__main__":
    train()
