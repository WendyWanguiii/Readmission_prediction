import os
import joblib
import pandas as pd


MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
MODEL_PATH = os.path.join(MODELS_DIR, "readmission_model.pkl")


def load_artifact():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Train the model first."
        )
    return joblib.load(MODEL_PATH)


def predict_from_dict(features: dict):
    """
    features example:
    {
      "age": 72,
      "gender": "Male",
      "length_of_stay": 6,
      "number_of_conditions": 3,
      "number_of_procedures": 1,
      "number_of_medications": 7,
      "previous_admissions": 1,
      "lab_test_abnormal": "Yes",
      "discharge_disposition": "Home",
    }
    """
    artifact = load_artifact()
    model = artifact["model"]
    preprocessor = artifact["preprocessor"]

    df = pd.DataFrame([features])
    X = preprocessor.transform(df)

    # Binary classification: assume positive class is "1"
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X)[0, 1]
    else:
        # fallback to decision_function
        decision = model.decision_function(X)
        import numpy as np

        prob = 1 / (1 + np.exp(-decision[0]))

    pred = int(prob >= 0.5)
    return pred, float(prob)


def cli_predict():
    print("Enter patient information for readmission risk prediction.")
    age = float(input("Age (years): "))
    gender = input("Gender (Male/Female): ").strip() or "Male"
    length_of_stay = float(input("Length of stay (days): "))
    number_of_conditions = int(input("Number of conditions: "))
    number_of_procedures = int(input("Number of procedures: "))
    number_of_medications = int(input("Number of medications: "))
    previous_admissions = int(input("Previous admissions (last year): "))
    lab_test_abnormal = (
        input("Any abnormal lab tests? (Yes/No): ").strip() or "No"
    )
    discharge_disposition = (
        input(
            "Discharge disposition (Home/Rehab/Nursing Facility/Against Medical Advice/Other): "
        ).strip()
        or "Home"
    )

    features = {
        "age": age,
        "gender": gender,
        "length_of_stay": length_of_stay,
        "number_of_conditions": number_of_conditions,
        "number_of_procedures": number_of_procedures,
        "number_of_medications": number_of_medications,
        "previous_admissions": previous_admissions,
        "lab_test_abnormal": lab_test_abnormal,
        "discharge_disposition": discharge_disposition,
    }

    pred, prob = predict_from_dict(features)
    label = "WILL be readmitted (high risk)" if pred == 1 else "NOT likely to be readmitted (low risk)"

    print("\nPrediction result:")
    print(f"  Risk label      : {label}")
    print(f"  Readmission prob: {prob:.3f}")


if __name__ == "__main__":
    cli_predict()

