
# ==========================================
# CUSTOMER CHURN PREDICTION
# ==========================================

import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score


DATA_FILES = [
    "customer_churn.csv",
    "customer_churn-task3.csv",
    "customer_churn-task-3.csv"
]
TARGET_COLUMN = "Churn"
MIN_ROWS = 10


def find_dataset_file():
    for file_name in DATA_FILES:
        if os.path.exists(file_name):
            return file_name
    raise FileNotFoundError(
        f"Dataset not found. Expected one of: {', '.join(DATA_FILES)}"
    )


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    df.drop(columns=[col for col in df.columns if col.startswith("Unnamed")], inplace=True, errors="ignore")
    df.dropna(axis=1, how="all", inplace=True)

    kept = []
    seen = set()
    for col in df.columns:
        base = col.split(".")[0]
        if base not in seen:
            seen.add(base)
            kept.append(col)
    df = df[kept]

    id_cols = [col for col in df.columns if col.lower().startswith("customerid")]
    if len(id_cols) > 1:
        df.drop(columns=id_cols[1:], inplace=True, errors="ignore")

    return df


def prepare_features(df: pd.DataFrame, target_column: str):
    X = df.drop(columns=[target_column], errors="ignore")
    X = X.loc[:, ~X.columns.str.lower().isin([target_column.lower()])]

    drop_ids = [col for col in X.columns if "id" in col.lower()]
    X = X.drop(columns=drop_ids, errors="ignore")

    numeric_features = [col for col in X.columns if pd.api.types.is_numeric_dtype(X[col])]
    categorical_features = [col for col in X.columns if not pd.api.types.is_numeric_dtype(X[col])]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    # sklearn 1.4+ renamed OneHotEncoder sparse to sparse_output
    encoder_kwargs = {
        "handle_unknown": "ignore"
    }
    try:
        OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoder_kwargs["sparse_output"] = False
    except TypeError:
        encoder_kwargs["sparse"] = False

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(**encoder_kwargs))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ],
        remainder="drop"
    )

    return X, numeric_features, categorical_features, preprocessor


def evaluate_model(name, pipeline, X_train, y_train, X_test, y_test):
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = None

    if y_test.nunique() > 1 and hasattr(pipeline, "predict_proba"):
        try:
            roc_auc = roc_auc_score(y_test, pipeline.predict_proba(X_test)[:, 1])
        except Exception:
            roc_auc = None
    elif y_test.nunique() < 2:
        print("\nWARNING: Test set contains only one class. ROC AUC is not defined for a single class.")

    print(f"\n================================")
    print(name)
    print("================================")
    print(f"Accuracy: {accuracy:.4f}")
    if roc_auc is not None:
        print(f"ROC AUC:  {roc_auc:.4f}")
    print(classification_report(y_test, y_pred, zero_division=0))
    return accuracy, roc_auc


if __name__ == "__main__":
    try:
        dataset_file = find_dataset_file()
    except FileNotFoundError as error:
        print(error)
        raise SystemExit(1)

    print(f"Loading dataset from: {dataset_file}")
    df = pd.read_csv(dataset_file)
    df = clean_dataset(df)

    print("\nDataset preview:")
    print(df.head(8).to_string(index=False))
    print(f"\nDataset shape: {df.shape}")

    if TARGET_COLUMN not in df.columns:
        print(f"\nERROR: '{TARGET_COLUMN}' column not found.")
        print("Available columns:", df.columns.tolist())
        raise SystemExit(1)

    if df.shape[0] < MIN_ROWS:
        print(f"\nWARNING: Dataset has only {df.shape[0]} rows. Model results may be unreliable.")

    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce").fillna(0).astype(int)

    X, numeric_features, categorical_features, preprocessor = prepare_features(df, TARGET_COLUMN)
    y = df[TARGET_COLUMN]

    print(f"\nNumeric features: {numeric_features}")
    print(f"Categorical features: {categorical_features}")

    if X.shape[1] == 0:
        print("\nERROR: No valid features available after preprocessing.")
        raise SystemExit(1)

    if y.nunique() < 2:
        print("\nERROR: Target column must contain at least two classes for churn prediction.")
        raise SystemExit(1)

    stratify_target = y
    class_counts = y.value_counts()
    low_count_classes = class_counts[class_counts < 2].index.tolist()
    if low_count_classes:
        print(
            f"\nWARNING: Cannot stratify train/test split because class(es) {low_count_classes} "
            "have fewer than 2 samples. Using a regular split instead."
        )
        stratify_target = None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify_target
    )

    models = [
        ("Logistic Regression", LogisticRegression(max_iter=2000, random_state=42)),
        ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("Gradient Boosting", GradientBoostingClassifier(n_estimators=100, random_state=42))
    ]

    results = []
    for name, classifier in models:
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", classifier)
            ]
        )
        accuracy, roc_auc = evaluate_model(name, pipeline, X_train, y_train, X_test, y_test)
        results.append((name, accuracy, roc_auc))

    print("\n================================")
    print("MODEL COMPARISON")
    print("================================")
    for name, accuracy, roc_auc in results:
        line = f"{name:20s} | Accuracy: {accuracy:.4f}"
        if roc_auc is not None:
            line += f" | ROC AUC: {roc_auc:.4f}"
        else:
            line += " | ROC AUC: n/a"
        print(line)

    best_name, best_accuracy, _ = max(results, key=lambda item: item[1])
    print(f"\nBest model: {best_name} with accuracy {best_accuracy:.4f}")
