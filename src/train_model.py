import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

from .data_preprocessing import split_data, build_preprocessor


MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
MODEL_PATH = os.path.join(MODELS_DIR, "readmission_model.pkl")


def train_models():
    X_train_raw, X_test_raw, y_train, y_test = split_data()
    preprocessor, _, _ = build_preprocessor()

    # Fit preprocessor on training data
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    models = {}

    # 1. Logistic Regression
    logreg = LogisticRegression(max_iter=1000, n_jobs=-1)
    logreg.fit(X_train, y_train)
    y_pred_log = logreg.predict(X_test)
    acc_log = accuracy_score(y_test, y_pred_log)
    models["LogisticRegression"] = (logreg, acc_log)

    # 2. Random Forest
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    acc_rf = accuracy_score(y_test, y_pred_rf)
    models["RandomForest"] = (rf, acc_rf)

    # 3. XGBoost
    xgb = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train)
    y_pred_xgb = xgb.predict(X_test)
    acc_xgb = accuracy_score(y_test, y_pred_xgb)
    models["XGBoost"] = (xgb, acc_xgb)

    print("Model accuracies on test set:")
    for name, (_, acc) in models.items():
        print(f"  {name}: {acc:.4f}")

    # Select best model by accuracy
    best_name, (best_model, best_acc) = max(
        models.items(), key=lambda kv: kv[1][1]
    )
    print(f"\nBest model: {best_name} (accuracy = {best_acc:.4f})")

    # Save model + preprocessor together
    os.makedirs(MODELS_DIR, exist_ok=True)
    artifact = {
        "model_name": best_name,
        "model": best_model,
        "preprocessor": preprocessor,
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"Saved best model to {MODEL_PATH}")

    return best_name, best_acc


def main():
    train_models()


if __name__ == "__main__":
    main()

