# -*- coding: utf-8 -*-
"""
Cleaned Experiment Script for main.py
"""
from pathlib import Path

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted
from imblearn.over_sampling import RandomOverSampler

import shap
from lime.lime_tabular import LimeTabularExplainer

from fairlearn.metrics import (
    MetricFrame, selection_rate, demographic_parity_difference, equalized_odds_difference,
    true_positive_rate, false_positive_rate
)

warnings.filterwarnings("ignore")
plt.rcParams["figure.figsize"] = (8, 5)

SEED = 42
np.random.seed(SEED)


def load_data():
    CSV_PATHS = [
        "/content/Final_social_media_data.csv",
        "/mnt/data/Final_social_media_data.csv",
        "Final_social_media_data.csv"
    ]
    csv_path = next((p for p in CSV_PATHS if os.path.exists(p)), None)
    if not csv_path:
        print("Creating a dummy CSV for demonstration as the original was not found.")
        dummy_data = {
            'email': [f'user{i}@example.com' for i in range(2000)],
            'username_x': [f'user_{i}' for i in range(2000)],
            'age_x': np.random.randint(18, 65, 2000),
            'location_x': np.random.choice(['USA', 'Canada', 'UK', 'India', 'Australia'], 2000),
            'interest_x': np.random.choice(['sports', 'music', 'travel', 'food', 'gaming'], 2000, p=[0.1, 0.3, 0.2, 0.2, 0.2]),
            'date_of_login_x': pd.to_datetime('2025-01-01') + pd.to_timedelta(np.random.randint(0, 100, 2000), 'd'),
            'followers_x': np.random.randint(100, 5000, 2000),
            'following_x': np.random.randint(50, 1000, 2000),
            'username_y': [f'user_{i}_alt' for i in range(2000)],
            'age_y': np.random.randint(18, 65, 2000)
        }
        df = pd.DataFrame(dummy_data)
        df.to_csv("Final_social_media_data.csv", index=False)
        csv_path = "Final_social_media_data.csv"
    df = pd.read_csv(csv_path)
    print("Original Shape:", df.shape)
    print("Original Columns:", list(df.columns))
    return df


def preprocess_data(df):
    cols_to_drop = [
        'email', 'username_x', 'username_y', 'username_z',
        'date_of_login_x', 'date_of_logout_x', 'date_of_login_y', 'date_of_logout_y',
        'date_of_login_x.1', 'date_of_logout_z',
        'age_y', 'location_y', 'interest_y', 'followers_y', 'following_y',
        'age_z', 'location_z', 'interest_z', 'followers_z', 'following_z'
    ]
    existing_cols_to_drop = [col for col in cols_to_drop if col in df.columns]
    df.drop(columns=existing_cols_to_drop, inplace=True)
    print(f"\nDropped {len(existing_cols_to_drop)} unsuitable columns.")

    y_col = "interest_x"
    if y_col not in df.columns:
        raise ValueError(f"Target column '{y_col}' not found in the cleaned dataset.")

    df[y_col] = df[y_col].astype(str).str.lower().map({"sports": 1}).fillna(0).astype(int)

    y = df[y_col].values
    X = df.drop(columns=[y_col])
    print("\nShape after cleanup:", X.shape)
    print("Columns used for modeling:", list(X.columns))
    return X, y


def select_sensitive_attribute(X):
    candidate_sens = ["gender", "sex", "location_x"]
    sens_col = next((c for c in candidate_sens if c in X.columns), None)
    if sens_col is None:  # Fallback if no candidate columns are found
        X["sensitive_group"] = np.random.choice(["GroupA", "GroupB"], size=len(X))
        sens_col = "sensitive_group"
    print("Sensitive attribute for audit:", sens_col)
    return X, sens_col


def train_test_split_custom(X, y, sens_col):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )
    sensitive_train = X_train[sens_col].astype(str)
    sensitive_test = X_test[sens_col].astype(str)

    X_train = X_train.drop(columns=[sens_col])
    X_test = X_test.drop(columns=[sens_col])
    return X_train, X_test, y_train, y_test, sensitive_train, sensitive_test


def build_preprocessing_pipeline(X_train):
    num_cols = X_train.select_dtypes(include=np.number).columns.tolist()
    cat_cols = X_train.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    print("\nNumeric columns to be scaled:", num_cols)
    print("Categorical columns to be encoded:", cat_cols)

    preprocess = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
        ],
        remainder="drop"
    )
    return preprocess


def get_feature_names(ct: ColumnTransformer):
    names = []
    for name, pipeline, cols in ct.transformers_:
        if name == 'remainder' or not cols:
            continue
        if name == "num":
            names.extend(cols)
        elif name == "cat":
            oh_encoder = pipeline.named_steps.get("oh")
            try:
                check_is_fitted(oh_encoder)
                names.extend(oh_encoder.get_feature_names_out(cols))
            except Exception:
                print("Warning: Categorical pipeline was not fitted.")
    return names


def evaluate(model, Xtr, ytr, Xte, yte, name):
    pred_tr = model.predict(Xtr)
    pred_te = model.predict(Xte)
    try:
        proba_te = model.predict_proba(Xte)[:, 1]
        auc = roc_auc_score(yte, proba_te)
    except (AttributeError, ValueError):
        auc = "N/A"

    print(f"\n--- Evaluation Report for [{name}] ---")
    print(f"Train Accuracy: {accuracy_score(ytr, pred_tr):.4f}")
    print(f"Test  Accuracy: {accuracy_score(yte, pred_te):.4f}")
    print(f"Test  F1-Score: {f1_score(yte, pred_te, zero_division=0):.4f}")
    if isinstance(auc, float):
        print(f"Test  AUC-ROC:  {auc:.4f}")
    else:
        print(f"Test  AUC-ROC:  {auc}")

    print("\n[Test Set Classification Report]")
    print(classification_report(yte, pred_te, digits=4, zero_division=0))


def main():
    # Load and preprocess data
    df = load_data()
    X, y = preprocess_data(df)
    X, sens_col = select_sensitive_attribute(X)

    # Split data
    X_train, X_test, y_train, y_test, sensitive_train, sensitive_test = train_test_split_custom(X, y, sens_col)

    # Preprocessing pipeline
    preprocess = build_preprocessing_pipeline(X_train)
    X_train_enc = preprocess.fit_transform(X_train)
    X_test_enc = preprocess.transform(X_test)

    # Oversample minority class
    ros = RandomOverSampler(random_state=SEED)
    X_train_bal, y_train_bal = ros.fit_resample(X_train_enc, y_train)

    # Get feature names
    feature_names = get_feature_names(preprocess)
    print(f"\nEncoded train shape (before/after oversampling): {X_train_enc.shape} -> {X_train_bal.shape}")
    print(f"Number of Features: {len(feature_names)}")
    if feature_names:
        print(f"First 10 features: {feature_names[:10]}")

    # Train models
    print("\nTraining models...")
    lr = LogisticRegression(max_iter=2000, random_state=SEED)
    lr.fit(X_train_bal, y_train_bal)

    rf = RandomForestClassifier(n_estimators=100, random_state=SEED)
    rf.fit(X_train_bal, y_train_bal)
    print("Training complete.")

    # Evaluate models
    evaluate(lr, X_train_enc, y_train, X_test_enc, y_test, "Logistic Regression")
    evaluate(rf, X_train_enc, y_train, X_test_enc, y_test, "Random Forest")

    # SHAP Analysis
    Path("./shap_plots").mkdir(exist_ok=True)
    print("\n--- Starting SHAP Analysis ---")

    try:
        background_data = shap.sample(X_train_bal, 100, random_state=SEED)
        explainer_rf = shap.TreeExplainer(rf, background_data)
        shap_values_rf_obj = explainer_rf(X_test_enc)
        shap_values_rf = shap_values_rf_obj.values[:, :, 1]

        plt.figure()
        shap.summary_plot(shap_values_rf, X_test_enc, feature_names=feature_names, show=False)
        plt.title("SHAP Feature Importance (Random Forest)")
        plt.tight_layout()
        plt.savefig("./shap_plots/shap_summary_rf.png", dpi=150)
        plt.show()

        mean_abs_shap = np.abs(shap_values_rf).mean(axis=0)
        top_feature_index = np.argmax(mean_abs_shap)
        top_feature_name = feature_names[top_feature_index]

        plt.figure()
        shap.dependence_plot(top_feature_name, shap_values_rf, X_test_enc,
                             feature_names=feature_names, interaction_index="auto", show=False)
        plt.title(f"SHAP Dependence for '{top_feature_name}' (Random Forest)")
        plt.tight_layout()
        plt.savefig("./shap_plots/shap_dependence_rf.png", dpi=150)
        plt.show()

    except Exception as e:
        print(f"Could not generate SHAP plots for Random Forest. Error: {e}")

    print("\nExplaining Logistic Regression model...")
    try:
        explainer_lr = shap.LinearExplainer(lr, X_train_bal)
        shap_values_lr = explainer_lr(X_test_enc)

        plt.figure()
        shap.summary_plot(shap_values_lr.values, X_test_enc, feature_names=feature_names,
                         plot_type="bar", show=False)
        plt.title("SHAP Feature Importance (Logistic Regression)")
        plt.tight_layout()
        plt.savefig("./shap_plots/shap_summary_lr.png", dpi=150)
        plt.show()

    except Exception as e:
        print(f"Could not generate SHAP plots for Logistic Regression. Error: {e}")

    print("\nSHAP analysis complete. Plots are saved in the 'shap_plots' directory.")

    # LIME Analysis
    Path("./lime_plots").mkdir(exist_ok=True)
    print("\n--- Starting LIME Analysis ---")

    class_names = ["Not Sports (0)", "Sports (1)"]

    lime_explainer = LimeTabularExplainer(
        training_data=X_train_bal,
        feature_names=feature_names,
        class_names=class_names,
        discretize_continuous=True,
        random_state=SEED
    )

    indices_to_explain = [0, min(1, len(X_test_enc) - 1), min(2, len(X_test_enc) - 1)]

    lime_html_files = []
    print(f"Generating LIME explanations for test set indices: {indices_to_explain}...")

    for idx in indices_to_explain:
        print(f"  - Explaining instance {idx}...")
        explanation = lime_explainer.explain_instance(
            data_row=X_test_enc[idx],
            predict_fn=rf.predict_proba,
            num_features=10
        )
        html_path = f"./lime_plots/lime_rf_instance_{idx}.html"
        explanation.save_to_file(html_path)
        lime_html_files.append(html_path)

    print("\nLIME analysis complete.")
    print("Saved LIME explanations (HTML files) to the 'lime_plots' directory:")
    for file_path in lime_html_files:
        print(f"  - {file_path}")

    # Fairness Audit
    Path("./fairness_reports").mkdir(exist_ok=True)
    print("\n--- Starting Fairness Audit ---")

    y_pred_rf = rf.predict(X_test_enc)
    y_pred_lr = lr.predict(X_test_enc)

    metrics = {
        'accuracy': accuracy_score,
        'f1_score': f1_score,
        'selection_rate': selection_rate,
        'true_positive_rate': true_positive_rate,
        'false_positive_rate': false_positive_rate
    }

    mf_rf = MetricFrame(metrics=metrics,
                       y_true=y_test,
                       y_pred=y_pred_rf,
                       sensitive_features=sensitive_test)

    mf_lr = MetricFrame(metrics=metrics,
                       y_true=y_test,
                       y_pred=y_pred_lr,
                       sensitive_features=sensitive_test)

    print("\n=== Fairness Metrics by Group (Random Forest) ===")
    print(mf_rf.by_group)
    mf_rf.by_group.to_csv("./fairness_reports/fairness_by_group_rf.csv")

    print("\n=== Fairness Metrics by Group (Logistic Regression) ===")
    print(mf_lr.by_group)
    mf_lr.by_group.to_csv("./fairness_reports/fairness_by_group_lr.csv")

    try:
        mf_rf.by_group[['accuracy', 'selection_rate']].plot.bar(
            title="Accuracy & Selection Rate by Group (Random Forest)",
            ylabel="Rate",
            rot=45
        )
        plt.tight_layout()
        plt.savefig("./fairness_reports/fairness_group_comparison_rf.png", dpi=150)
        plt.show()
    except Exception as e:
        print(f"\nCould not generate fairness plot. This can happen if there is only one group. Error: {e}")

    dpd_rf = demographic_parity_difference(y_test, y_pred_rf, sensitive_features=sensitive_test)
    dpd_lr = demographic_parity_difference(y_test, y_pred_lr, sensitive_features=sensitive_test)
    eod_rf = equalized_odds_difference(y_test, y_pred_rf, sensitive_features=sensitive_test)
    eod_lr = equalized_odds_difference(y_test, y_pred_lr, sensitive_features=sensitive_test)

    fairness_summary = pd.DataFrame({
        "Model": ["Random Forest", "Logistic Regression"],
        "Demographic Parity Difference": [dpd_rf, dpd_lr],
        "Equalized Odds Difference": [eod_rf, eod_lr]
    })

    print("\n=== Overall Fairness Summary (Closer to 0 is Fairer) ===")
    print(fairness_summary)
    fairness_summary.to_csv("./fairness_reports/fairness_summary.csv", index=False)

    print("\nFairness audit complete. Reports are saved in the 'fairness_reports' directory.")


if __name__ == "__main__":
    main()
