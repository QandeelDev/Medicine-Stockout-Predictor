
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# File paths
DATA_PATH = Path("data/processed/demand_features.csv")
MODEL_DIR = Path("models")

TARGET = "quantity_sold"

CATEGORICAL_FEATURES = [
    "medicine_id",
    "category"
]

NUMERIC_FEATURES = [
    "unit_price",
    "day_of_week",
    "month",
    "day_of_month",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_30",
    "rolling_mean_7",
    "rolling_mean_30",
    "quantity_received",
    "lead_time_days",
    "days_since_last_delivery"
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Processed dataset not found. "
            "Run data_preprocessing.py first."
        )

    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])

    return df


def create_pipeline(model):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", model)
    ])


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    # Demand cannot be negative
    predictions = np.maximum(predictions, 0)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    return predictions, mae, rmse, r2


def main():
    print("Loading processed dataset...")

    df = load_dataset()

    # Chronological split: earliest 80% for training
    df = df.sort_values("date").reset_index(drop=True)

    split_date = df["date"].sort_values().iloc[
        int(len(df) * 0.80)
    ]

    train_df = df[df["date"] < split_date].copy()
    test_df = df[df["date"] >= split_date].copy()

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    print("\nDataset information")
    print("Total records:", len(df))
    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))
    print("Test period starts:", split_date.date())

    # Models to compare
    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            max_depth=15,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    }

    results = []
    trained_models = {}

    print("\nTraining and evaluating models...")

    for name, algorithm in models.items():
        print(f"\nTraining {name}...")

        pipeline = create_pipeline(algorithm)
        pipeline.fit(X_train, y_train)

        predictions, mae, rmse, r2 = evaluate_model(
            pipeline,
            X_test,
            y_test
        )

        trained_models[name] = pipeline

        results.append({
            "Model": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2 Score": r2
        })

        print("MAE:", round(mae, 3))
        print("RMSE:", round(rmse, 3))
        print("R2 Score:", round(r2, 3))

    # Compare models
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("MAE")

    print("\n" + "=" * 50)
    print("MODEL COMPARISON")
    print("=" * 50)

    print(results_df.to_string(index=False))

    # Select model with lowest MAE
    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        best_model,
        MODEL_DIR / "best_demand_model.joblib"
    )

    print("\nBest model:", best_model_name)
    print("Saved model:", MODEL_DIR / "best_demand_model.joblib")

    results_df.to_csv(
        "outputs/model_comparison.csv",
        index=False
    )

    print("Model comparison saved to outputs/model_comparison.csv")
    print("\nModel training completed!")


if __name__ == "__main__":
    main()
