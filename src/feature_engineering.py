import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from src.config.config import TARGET_COL, FEATURE_COLS, CATEGORICAL_COLS


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Step 2a: cyclical seasonality features and discount."""
    df = df.copy()
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["date"].dt.day_of_week >= 5).astype(int)
    # December and January are neighbours on the calendar, so encode the month on a circle
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    # salary is usually paid at month start, so shopping goes up in the first days
    df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
    return df


def prepare_features(df: pd.DataFrame, target=TARGET_COL, test_size=0.2, random_state=42):
    """Step 2b: encode category columns and split into train and test."""
    y = df[target]
    X = df[FEATURE_COLS].copy()

    os.makedirs("models", exist_ok=True)
    for col in CATEGORICAL_COLS:
        encoder = LabelEncoder()
        X[col] = encoder.fit_transform(X[col].astype(str))
        joblib.dump(encoder, f"models/{col}_le.pkl")      # the inference step loads these back

    return train_test_split(X, y, test_size=test_size, random_state=random_state)