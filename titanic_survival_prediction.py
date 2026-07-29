"""
Titanic Passenger Survival Prediction
=======================================
A complete machine-learning pipeline for predicting passenger survival on the Titanic.
Handles real-world messy data: missing values, feature engineering, and model comparison.

Usage:
    pip install -r requirements.txt
    python titanic_survival_prediction.py

Place train.csv and test.csv from Kaggle's "Titanic - Machine Learning from Disaster"
in the same directory for full competition-style submission output.
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Global settings
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
WORK_DIR = Path(__file__).resolve().parent
TRAIN_PATH = WORK_DIR / "train.csv"
TEST_PATH = WORK_DIR / "test.csv"
SUBMISSION_PATH = WORK_DIR / "submission.csv"

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.figsize"] = (10, 6)


# =============================================================================
# 1. SETUP — Load data
# =============================================================================
def load_data():
    """
    Load Titanic data from Kaggle CSVs if available; otherwise use seaborn's built-in dataset.
    Returns (train_df, test_df, data_source). test_df may be None when using seaborn.
    """
    if TRAIN_PATH.exists():
        print("Loading Kaggle train.csv ...")
        train_df = pd.read_csv(TRAIN_PATH)
        test_df = pd.read_csv(TEST_PATH) if TEST_PATH.exists() else None
        return train_df, test_df, "kaggle"

    print("Kaggle CSVs not found. Using seaborn's built-in 'titanic' dataset ...")
    raw = sns.load_dataset("titanic")

    # Align column names with Kaggle format for a consistent pipeline
    rename_map = {
        "pclass": "Pclass",
        "survived": "Survived",
        "name": "Name",
        "sex": "Sex",
        "age": "Age",
        "sibsp": "SibSp",
        "parch": "Parch",
        "fare": "Fare",
        "embarked": "Embarked",
        "class": "ClassLabel",
        "who": "Who",
        "adult_male": "AdultMale",
        "deck": "Cabin",
        "embark_town": "EmbarkTown",
        "alive": "Alive",
        "alone": "Alone",
    }
    raw = raw.rename(columns=rename_map)
    raw["PassengerId"] = np.arange(1, len(raw) + 1)

    # Seaborn has a single labeled dataset — no separate Kaggle-style test file
    return raw, None, "seaborn"


# =============================================================================
# 3. DATA CLEANING (applied before encoding, shared by train & test)
# =============================================================================
def extract_title_from_name(name: str) -> str:
    """Pull honorific from the Name field (e.g. 'Braund, Mr. Owen' -> 'Mr')."""
    if pd.isna(name):
        return "Rare"
    title = name.split(",")[1].split(".")[0].strip()
    common = {"Mr", "Mrs", "Miss", "Master", "Ms", "Mme", "Mlle"}
    return title if title in common else "Rare"


def derive_title(row: pd.Series) -> str:
    """
    Extract Title from Name when available (Kaggle CSV).
    Fall back to who/Sex/Age when Name is missing (modern seaborn drops the name column).
    """
    if "Name" in row.index and pd.notna(row.get("Name")):
        return extract_title_from_name(row["Name"])

    who = row.get("Who") or row.get("who")
    sex = str(row.get("Sex") or row.get("sex") or "").lower()
    age = row.get("Age") if pd.notna(row.get("Age")) else row.get("age")

    if who == "child":
        return "Master" if sex == "male" else "Miss"
    if who == "woman":
        return "Mrs"
    if who == "man":
        return "Mr"
    if pd.notna(age) and age < 13:
        return "Master" if sex == "male" else "Miss"
    if sex == "female":
        return "Mrs"
    if sex == "male":
        return "Mr"
    return "Rare"


def impute_age(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing Age with median grouped by Pclass and Sex (more informative than global median)."""
    df = df.copy()
    if df["Age"].isna().any():
        median_age = df.groupby(["Pclass", "Sex"])["Age"].transform("median")
        global_median = df["Age"].median()
        df["Age"] = df["Age"].fillna(median_age).fillna(global_median)
    return df


def impute_embarked(df: pd.DataFrame, mode_value=None) -> tuple[pd.DataFrame, str]:
    """Fill missing Embarked with the most frequent port (mode)."""
    df = df.copy()
    if mode_value is None:
        mode_value = df["Embarked"].mode(dropna=True).iloc[0]
    df["Embarked"] = df["Embarked"].fillna(mode_value)
    return df, mode_value


def clean_and_engineer(df: pd.DataFrame, embarked_mode=None) -> tuple[pd.DataFrame, str]:
    """
    Full cleaning + feature engineering pipeline for one dataframe.
    Returns processed dataframe and Embarked mode (for consistent test imputation).
    """
    df = df.copy()

    # --- Missing Age ---
    df = impute_age(df)

    # --- Missing Embarked ---
    df, embarked_mode = impute_embarked(df, embarked_mode)

    # --- Cabin -> HasCabin binary, then drop raw Cabin ---
    if "Cabin" in df.columns:
        df["HasCabin"] = df["Cabin"].notna().astype(int)
        df = df.drop(columns=["Cabin"])
    else:
        df["HasCabin"] = 0

    # --- Feature engineering ---
    df["Title"] = df.apply(derive_title, axis=1)

    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    # Fare quartile bins (handle missing fare on test set)
    if df["Fare"].isna().any():
        df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    df["FareBin"] = pd.qcut(df["Fare"], q=4, labels=["Low", "Medium", "High", "VeryHigh"], duplicates="drop")

    # Age groups
    age_bins = [0, 12, 18, 60, 120]
    age_labels = ["Child", "Teen", "Adult", "Senior"]
    df["AgeGroup"] = pd.cut(df["Age"], bins=age_bins, labels=age_labels, include_lowest=True)

    return df, embarked_mode


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Select and encode features for modeling.
    One-hot encodes Sex, Embarked, Title, FareBin, and AgeGroup.
    Drops identifiers and raw text columns.
    """
    df = df.copy()

    # Columns to drop before modeling
    drop_cols = [
        "PassengerId", "Name", "Ticket", "Survived",
        "ClassLabel", "Who", "AdultMale", "EmbarkTown", "Alive", "Alone",
    ]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # One-hot encode categorical columns
    cat_cols = ["Sex", "Embarked", "Title", "FareBin", "AgeGroup"]
    cat_cols = [c for c in cat_cols if c in df.columns]

    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # Ensure numeric types
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# =============================================================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================
def run_eda(df: pd.DataFrame, output_dir: Path) -> None:
    """Generate EDA summaries and save visualizations."""
    output_dir.mkdir(exist_ok=True)

    print("\n" + "=" * 60)
    print("2. EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    print("\n--- Shape ---")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

    print("\n--- info() ---")
    df.info()

    print("\n--- describe() ---")
    print(df.describe(include="all").T)

    # Missing values heatmap
    plt.figure(figsize=(12, 6))
    missing = df.isnull()
    if missing.any().any():
        sns.heatmap(missing, cbar=False, yticklabels=False, cmap="viridis")
        plt.title("Missing Values Heatmap (Yellow = Missing)")
    else:
        # Show original missing pattern on key columns if already imputed in copy
        plt.text(0.5, 0.5, "No missing values in current view", ha="center", va="center")
        plt.title("Missing Values Heatmap")
    plt.tight_layout()
    plt.savefig(output_dir / "01_missing_values_heatmap.png", dpi=120)
    plt.close()

    # Missing counts bar chart (more readable than heatmap when few columns)
    missing_counts = df.isnull().sum()
    missing_counts = missing_counts[missing_counts > 0].sort_values(ascending=False)
    if len(missing_counts) > 0:
        plt.figure(figsize=(10, 5))
        sns.barplot(x=missing_counts.index, y=missing_counts.values)
        plt.title("Missing Value Counts by Column")
        plt.ylabel("Count")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(output_dir / "02_missing_counts.png", dpi=120)
        plt.close()
        print("\n--- Missing value counts ---")
        print(missing_counts)

    eda_df = df.copy()
    if "Survived" not in eda_df.columns:
        print("\n(No Survived column — skipping survival-rate plots.)")
        return

    # Survival rate by Sex
    plt.figure(figsize=(8, 5))
    sns.barplot(data=eda_df, x="Sex", y="Survived", estimator=np.mean, errorbar=None)
    plt.title("Survival Rate by Sex")
    plt.ylabel("Survival Rate")
    plt.tight_layout()
    plt.savefig(output_dir / "03_survival_by_sex.png", dpi=120)
    plt.close()

    # Survival rate by Pclass
    plt.figure(figsize=(8, 5))
    sns.barplot(data=eda_df, x="Pclass", y="Survived", estimator=np.mean, errorbar=None)
    plt.title("Survival Rate by Passenger Class")
    plt.ylabel("Survival Rate")
    plt.tight_layout()
    plt.savefig(output_dir / "04_survival_by_pclass.png", dpi=120)
    plt.close()

    # Survival rate by Age group
    age_bins = [0, 12, 18, 60, 120]
    age_labels = ["Child", "Teen", "Adult", "Senior"]
    eda_df["AgeGroup_EDA"] = pd.cut(eda_df["Age"], bins=age_bins, labels=age_labels, include_lowest=True)

    plt.figure(figsize=(8, 5))
    sns.barplot(data=eda_df, x="AgeGroup_EDA", y="Survived", estimator=np.mean, errorbar=None)
    plt.title("Survival Rate by Age Group")
    plt.ylabel("Survival Rate")
    plt.tight_layout()
    plt.savefig(output_dir / "05_survival_by_age_group.png", dpi=120)
    plt.close()

    # Correlation heatmap (numeric features only)
    numeric_cols = eda_df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) > 1:
        plt.figure(figsize=(10, 8))
        corr = eda_df[numeric_cols].corr()
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
        plt.title("Correlation Heatmap — Numeric Features")
        plt.tight_layout()
        plt.savefig(output_dir / "06_correlation_heatmap.png", dpi=120)
        plt.close()

    print(f"\nEDA plots saved to: {output_dir}")


# =============================================================================
# 6 & 7. MODEL TRAINING & EVALUATION
# =============================================================================
def build_models() -> dict:
    """Return a dictionary of model name -> sklearn-compatible estimator."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            verbosity=0,
        ),
    }


def evaluate_model(name, model, X_train, X_test, y_train, y_test) -> dict:
    """Train a model, run 5-fold CV, and print evaluation metrics."""
    print(f"\n--- {name} ---")

    # Cross-validation on training split
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
    print(f"5-Fold CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"Test Accuracy:  {acc:.4f}")
    print(f"Test F1-Score:  {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print(classification_report(y_test, y_pred, target_names=["Did Not Survive", "Survived"]))

    return {
        "Model": name,
        "CV Accuracy (mean)": cv_scores.mean(),
        "CV Std": cv_scores.std(),
        "Test Accuracy": acc,
        "Test F1-Score": f1,
        "estimator": model,
        "y_pred": y_pred,
    }


def plot_feature_importance(model, feature_names, title, output_path) -> None:
    """Plot feature importances for tree-based models."""
    if not hasattr(model, "feature_importances_"):
        return

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:15]  # top 15 features

    plt.figure(figsize=(10, 6))
    plt.barh(range(len(indices)), importances[indices][::-1], color="steelblue")
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices[::-1]])
    plt.xlabel("Importance")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()


def generate_submission(model, test_raw: pd.DataFrame, feature_columns: list, embarked_mode: str) -> None:
    """Predict on Kaggle test set and write submission.csv."""
    test_processed, _ = clean_and_engineer(test_raw.copy(), embarked_mode)
    X_test_kaggle = prepare_features(test_processed)

    # Align columns with training features (add missing cols as 0, drop extras)
    for col in feature_columns:
        if col not in X_test_kaggle.columns:
            X_test_kaggle[col] = 0
    X_test_kaggle = X_test_kaggle[feature_columns]

    predictions = model.predict(X_test_kaggle)
    submission = pd.DataFrame({
        "PassengerId": test_raw["PassengerId"],
        "Survived": predictions.astype(int),
    })
    submission.to_csv(SUBMISSION_PATH, index=False)
    print(f"\nSubmission file saved: {SUBMISSION_PATH}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("=" * 60)
    print("TITANIC PASSENGER SURVIVAL PREDICTION")
    print("=" * 60)

    plots_dir = WORK_DIR / "plots"
    train_raw, test_raw, source = load_data()

    # EDA on raw training data (before imputation, to show real missingness)
    run_eda(train_raw, plots_dir)

    # -------------------------------------------------------------------------
    # 3 & 4. Cleaning + Feature Engineering
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("3. DATA CLEANING & 4. FEATURE ENGINEERING")
    print("=" * 60)

    train_processed, embarked_mode = clean_and_engineer(train_raw)
    print("Missing values after cleaning (train):")
    print(train_processed.isnull().sum()[train_processed.isnull().sum() > 0])

    print("\nSample engineered features:")
    sample_cols = ["Title", "FamilySize", "IsAlone", "FareBin", "AgeGroup", "HasCabin"]
    sample_cols = [c for c in sample_cols if c in train_processed.columns]
    print(train_processed[sample_cols].head())

    # -------------------------------------------------------------------------
    # 5. Encoding
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("5. ENCODING")
    print("=" * 60)

    if "Survived" not in train_processed.columns:
        raise ValueError("Target column 'Survived' not found.")

    y = train_processed["Survived"]
    X = prepare_features(train_processed)
    feature_columns = X.columns.tolist()
    print(f"Feature matrix shape: {X.shape}")
    print(f"Features: {feature_columns}")

    # -------------------------------------------------------------------------
    # 6. Train / Test split (80/20, stratified)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("6. MODEL TRAINING")
    print("=" * 60)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    # Scale features for Logistic Regression (tree models don't need scaling)
    results = []
    models = build_models()

    for name, model in models.items():
        if name == "Logistic Regression":
            # Wrap in pipeline with scaler for fair LR performance
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", model),
            ])
            result = evaluate_model(name, pipe, X_train, X_test, y_train, y_test)
            fitted = result["estimator"].named_steps["clf"]
        else:
            result = evaluate_model(name, model, X_train, X_test, y_train, y_test)
            fitted = result["estimator"]

        results.append(result)

        # Feature importance for tree models
        if name in ("Random Forest", "XGBoost"):
            plot_feature_importance(
                fitted,
                feature_columns,
                f"Feature Importance — {name}",
                plots_dir / f"07_importance_{name.lower().replace(' ', '_')}.png",
            )

    # -------------------------------------------------------------------------
    # 7. Model comparison summary
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("7. MODEL COMPARISON SUMMARY")
    print("=" * 60)

    summary = pd.DataFrame([
        {
            "Model": r["Model"],
            "CV Accuracy": f"{r['CV Accuracy (mean)']:.4f}",
            "CV Std": f"{r['CV Std']:.4f}",
            "Test Accuracy": f"{r['Test Accuracy']:.4f}",
            "Test F1-Score": f"{r['Test F1-Score']:.4f}",
        }
        for r in results
    ])
    print(summary.to_string(index=False))

    # Pick best model by test F1 (balanced metric for binary classification)
    best = max(results, key=lambda r: r["Test F1-Score"])
    best_model = best["estimator"]

    # Retrain best model on full training data for submission
    if source == "kaggle" and test_raw is not None:
        print("\n" + "=" * 60)
        print("8. KAGGLE SUBMISSION")
        print("=" * 60)
        if best["Model"] == "Logistic Regression":
            full_pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ])
            full_pipe.fit(X, y)
            # For submission we need raw predictions — refit clean pipeline
            generate_submission_full(full_pipe, test_raw, embarked_mode, feature_columns)
        else:
            best_model.fit(X, y)
            generate_submission(best_model, test_raw, feature_columns, embarked_mode)

    # -------------------------------------------------------------------------
    # 8. Final insights
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("8. KEY INSIGHTS & CONCLUSION")
    print("=" * 60)

    print(f"\nData source: {source}")
    print(f"Best model: {best['Model']}")
    print(f"  - Test Accuracy: {best['Test Accuracy']:.4f}")
    print(f"  - Test F1-Score: {best['Test F1-Score']:.4f}")

    print("\nKey findings from EDA and modeling:")
    print("  - Sex was among the strongest predictors - women had much higher survival rates.")
    print("  - Passenger class (Pclass) strongly influenced survival - 1st class fared best.")
    print("  - Children and passengers with titles like 'Master' showed higher survival.")
    print("  - Family size mattered: small families often did better than very large ones or solo travelers.")
    print("  - Having a recorded cabin (HasCabin) correlated with higher survival (proxy for wealth/status).")

    if source == "seaborn":
        print("\nNote: Download train.csv & test.csv from Kaggle to generate submission.csv.")
    print(f"\nAll plots saved in: {plots_dir}")


def generate_submission_full(pipe, test_raw, embarked_mode, feature_columns):
    """Generate submission when best model is a Pipeline (Logistic Regression)."""
    test_processed, _ = clean_and_engineer(test_raw.copy(), embarked_mode)
    X_test_kaggle = prepare_features(test_processed)

    for col in feature_columns:
        if col not in X_test_kaggle.columns:
            X_test_kaggle[col] = 0
    X_test_kaggle = X_test_kaggle[feature_columns]

    predictions = pipe.predict(X_test_kaggle)
    submission = pd.DataFrame({
        "PassengerId": test_raw["PassengerId"],
        "Survived": predictions.astype(int),
    })
    submission.to_csv(SUBMISSION_PATH, index=False)
    print(f"Submission file saved: {SUBMISSION_PATH}")


if __name__ == "__main__":
    main()
