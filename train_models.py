import os
import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

# Classification models (5)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier

# Regression models (5)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

DATA_PATH = os.path.join("cleaned_data", "real_estate_clean.csv")
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
print("Loaded dataset:", df.shape)

clf_target = "Good_Investment"
reg_target = "Future_Price_5Y"

for col in [clf_target, reg_target]:
    if col not in df.columns:
        raise ValueError(f"Required target column '{col}' not found in {DATA_PATH}. Columns: {list(df.columns)}")

drop_cols = {clf_target, reg_target, "ID", "Amenities"}
feature_df = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()

encoders = {}
for col in feature_df.select_dtypes(include=["object", "category"]).columns:
    feature_df[col] = feature_df[col].fillna("Unknown").astype(str)
    le = LabelEncoder()
    feature_df[col] = le.fit_transform(feature_df[col])
    encoders[col] = le

for col in feature_df.select_dtypes(include=[np.number]).columns:
    feature_df[col] = feature_df[col].fillna(feature_df[col].median())

y_clf = df[clf_target].astype(int)
y_reg = df[reg_target].astype(float)

feature_cols = list(feature_df.columns)
joblib.dump(feature_cols, os.path.join(MODEL_DIR, "feature_columns.pkl"))
joblib.dump(encoders, os.path.join(MODEL_DIR, "label_encoders.pkl"))

X_train, X_test, y_clf_train, y_clf_test, y_reg_train, y_reg_test = train_test_split(
    feature_df, y_clf, y_reg, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

# ---------------- 1. CLASSIFICATION MODELS ----------------
mlflow.set_experiment("Real_Estate_Good_Investment_Classification")

clf_models = {
    "Logistic_Regression": LogisticRegression(max_iter=1000),
    "Decision_Tree_Classifier": DecisionTreeClassifier(max_depth=12, random_state=42),
    "Random_Forest_Classifier": RandomForestClassifier(n_estimators=60, max_depth=12, random_state=42, n_jobs=-1),
    "Gradient_Boosting_Classifier": GradientBoostingClassifier(n_estimators=60, max_depth=5, random_state=42),
    "XGBoost_Classifier": XGBClassifier(n_estimators=80, max_depth=6, eval_metric="logloss", random_state=42, n_jobs=-1),
}

best_clf_f1 = -1.0
best_clf_model = None
best_clf_name = None

print("\n--- Training Classification Models ---")
for name, model in clf_models.items():
    with mlflow.start_run(run_name=name):
        model.fit(X_train_scaled, y_clf_train)
        preds = model.predict(X_test_scaled)

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_test_scaled)[:, 1]
            auc = roc_auc_score(y_clf_test, probs)
        else:
            auc = 0.0

        acc = accuracy_score(y_clf_test, preds)
        prec = precision_score(y_clf_test, preds, zero_division=0)
        rec = recall_score(y_clf_test, preds, zero_division=0)
        f1 = f1_score(y_clf_test, preds, zero_division=0)

        mlflow.log_param("model_name", name)
        mlflow.log_metrics({
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "roc_auc": auc,
        })
        try:
            mlflow.sklearn.log_model(
                model,
                artifact_path="model",
                registered_model_name=f"Clf_{name}",
                serialization_format="cloudpickle",
            )
        except Exception as e:
            print(f"MLflow model log warning for {name}: {e}")

        print(f"{name} -> F1: {f1:.4f}, Accuracy: {acc:.4f}, ROC-AUC: {auc:.4f}")
        if f1 > best_clf_f1:
            best_clf_f1 = f1
            best_clf_model = model
            best_clf_name = name

joblib.dump(best_clf_model, os.path.join(MODEL_DIR, "best_classifier.pkl"), compress=3)
print(f"Best Classifier: {best_clf_name} (F1: {best_clf_f1:.4f})")

# ---------------- 2. REGRESSION MODELS ----------------
mlflow.set_experiment("Real_Estate_Future_Price_5Y_Regression")

reg_models = {
    "Linear_Regression": LinearRegression(),
    "Ridge_Regression": Ridge(alpha=1.0),
    "Decision_Tree_Regressor": DecisionTreeRegressor(max_depth=12, random_state=42),
    "Random_Forest_Regressor": RandomForestRegressor(n_estimators=60, max_depth=12, random_state=42, n_jobs=-1),
    "XGBoost_Regressor": XGBRegressor(n_estimators=80, max_depth=6, random_state=42, n_jobs=-1),
}

best_reg_r2 = -np.inf
best_reg_model = None
best_reg_name = None

print("\n--- Training Regression Models ---")
for name, model in reg_models.items():
    with mlflow.start_run(run_name=name):
        model.fit(X_train_scaled, y_reg_train)
        preds = model.predict(X_test_scaled)

        mse = mean_squared_error(y_reg_test, preds)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_reg_test, preds)
        r2 = r2_score(y_reg_test, preds)

        mlflow.log_param("model_name", name)
        mlflow.log_metrics({
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "r2_score": r2,
        })
        try:
            mlflow.sklearn.log_model(
                model,
                artifact_path="model",
                registered_model_name=f"Reg_{name}",
                serialization_format="cloudpickle",
            )
        except Exception as e:
            print(f"MLflow model log warning for {name}: {e}")

        print(f"{name} -> R2: {r2:.4f}, RMSE: {rmse:.2f}, MAE: {mae:.2f}")
        if r2 > best_reg_r2:
            best_reg_r2 = r2
            best_reg_model = model
            best_reg_name = name

joblib.dump(best_reg_model, os.path.join(MODEL_DIR, "best_regressor.pkl"), compress=3)
print(f"Best Regressor: {best_reg_name} (R2: {best_reg_r2:.4f})")
print("\nDone! All models trained, logged to MLflow, and saved in 'models/'.")