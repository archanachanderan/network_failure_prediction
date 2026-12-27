"""Train and evaluate network-failure classifiers on the supplied dataset."""
from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "network_health.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
FEATURES = ["device_type", "cpu_utilization", "memory_utilization", "temperature", "packet_error_rate", "interface_status", "response_time_ms", "uptime_hours"]
NUMERIC = ["cpu_utilization", "memory_utilization", "temperature", "packet_error_rate", "response_time_ms", "uptime_hours"]
CATEGORICAL = ["device_type", "interface_status"]


def build_preprocessor():
    return ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), NUMERIC),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])


def build_candidates():
    models = {
        "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=8, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=400, max_depth=12, min_samples_leaf=3, class_weight="balanced_subsample", random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.04, max_depth=2, random_state=42),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.85, colsample_bytree=0.85, min_child_weight=3, reg_lambda=3, eval_metric="logloss", random_state=42, n_jobs=-1)
    except ImportError:
        print("WARNING: XGBoost unavailable; install requirements to evaluate all five models.")
    return models


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    missing = set(FEATURES + ["failure"]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    X, y = df[FEATURES].copy(), df["failure"].astype(int)
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Target 'failure' must contain only 0 and 1.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates, fitted, cv_rows, test_rows = build_candidates(), {}, [], []

    for name, estimator in candidates.items():
        pipe = Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])
        if name == "Logistic Regression":
            search = GridSearchCV(pipe, {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]}, scoring="f1", cv=cv, n_jobs=-1, refit=True)
            search.fit(X_train, y_train)
            fitted[name], cv_f1, params = search.best_estimator_, float(search.best_score_), search.best_params_
        else:
            scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
            fitted[name], cv_f1, params = pipe.fit(X_train, y_train), float(scores.mean()), {}
        cv_rows.append({"model": name, "cross_validation_f1": round(cv_f1, 4), "best_parameters": params})
        pred, prob = fitted[name].predict(X_test), fitted[name].predict_proba(X_test)[:, 1]
        test_rows.append({"model": name, "accuracy": round(float(accuracy_score(y_test, pred)), 4), "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4), "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4), "f1_score": round(float(f1_score(y_test, pred, zero_division=0)), 4), "roc_auc": round(float(roc_auc_score(y_test, prob)), 4)})
        print(f"{name}: CV F1={cv_f1:.4f}; test accuracy={test_rows[-1]['accuracy']:.4f}")

    best_name = max(cv_rows, key=lambda r: r["cross_validation_f1"])["model"]
    best_model = fitted[best_name]
    all_models_path = MODEL_DIR / "all_models.joblib"
    joblib.dump(fitted, all_models_path)
    joblib.dump(best_model, MODEL_DIR / "failure_model.joblib")
    best_pred = best_model.predict(X_test)
    metrics = {
        "best_model": best_name,
        "selection_method": "Highest mean 5-fold cross-validation F1-score on training data",
        "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
        "failure_rate": round(float(y.mean()), 4),
        "cross_validation": sorted(cv_rows, key=lambda r: r["cross_validation_f1"], reverse=True),
        "results": sorted(test_rows, key=lambda r: r["f1_score"], reverse=True),
        "confusion_matrix": confusion_matrix(y_test, best_pred).tolist(),
        "classification_report": classification_report(y_test, best_pred, output_dict=True, zero_division=0),
        "data_note": "The supplied dataset is synthetic. Test metrics measure performance on a held-out split of this synthetic dataset, not real network equipment."
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    info = {"features": FEATURES, "best_model": best_name, "threshold": 0.5, "selection_method": metrics["selection_method"], "dataset_type": "synthetic", "available_models": list(fitted)}
    (MODEL_DIR / "model_info.json").write_text(json.dumps(info, indent=2))
    print(f"\nSelected model: {best_name}\nSaved all {len(fitted)} fitted models and evaluation reports in {MODEL_DIR}")

if __name__ == "__main__":
    main()
