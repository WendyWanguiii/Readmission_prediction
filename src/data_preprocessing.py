import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "sample_data.csv")


def generate_synthetic_data(
    path: str = DATA_PATH,
    n_samples: int = 1500,
    random_state: int = 42,
) -> None:
    """
    Generate a realistic synthetic healthcare dataset for readmission prediction
    and save it to CSV.
    """
    rng = np.random.default_rng(random_state)

    # Age: 18–90, skewed older (hospital population)
    age = rng.integers(18, 91, size=n_samples)

    # Gender: Male / Female
    genders = rng.choice(["Male", "Female"], size=n_samples, p=[0.48, 0.52])

    # Length of stay (days): typically short but with tail
    length_of_stay = np.clip(
        rng.normal(loc=5, scale=3, size=n_samples).round().astype(int),
        1,
        30,
    )

    # Number of chronic conditions: 0–8, more around 2–4
    number_of_conditions = np.clip(
        rng.poisson(lam=2.5, size=n_samples),
        0,
        10,
    )

    # Number of procedures: 0–6
    number_of_procedures = np.clip(
        rng.poisson(lam=1.5, size=n_samples),
        0,
        8,
    )

    # Number of medications: 1–20
    number_of_medications = np.clip(
        rng.poisson(lam=5, size=n_samples) + 1,
        1,
        25,
    )

    # Previous admissions in last year: 0–6
    previous_admissions = np.clip(
        rng.poisson(lam=0.7, size=n_samples),
        0,
        8,
    )

    # Lab test abnormal flag
    lab_test_abnormal = rng.choice(["Yes", "No"], size=n_samples, p=[0.35, 0.65])

    # Discharge disposition
    discharge_options = [
        "Home",
        "Rehab",
        "Nursing Facility",
        "Against Medical Advice",
        "Other",
    ]
    discharge_probs = [0.65, 0.1, 0.15, 0.02, 0.08]
    discharge_disposition = rng.choice(
        discharge_options, size=n_samples, p=discharge_probs
    )

    # Underlying risk score to generate realistic readmission targets
    risk = (
        0.015 * age
        + 0.6 * (length_of_stay > 7)
        + 0.5 * number_of_conditions
        + 0.3 * number_of_procedures
        + 0.04 * number_of_medications
        + 0.9 * previous_admissions
    )

    risk += np.where(lab_test_abnormal == "Yes", 2.0, 0.0)
    risk += np.where(discharge_disposition == "Nursing Facility", 1.8, 0.0)
    risk += np.where(discharge_disposition == "Rehab", 1.0, 0.0)
    risk += np.where(discharge_disposition == "Against Medical Advice", 2.5, 0.0)

    # Convert risk to a deterministic binary label using a percentile threshold
    # to guarantee both positive and negative classes.
    threshold = np.percentile(risk, 65)  # ~35% positives
    readmitted = (risk >= threshold).astype(int)

    df = pd.DataFrame(
        {
            "age": age,
            "gender": genders,
            "length_of_stay": length_of_stay,
            "number_of_conditions": number_of_conditions,
            "number_of_procedures": number_of_procedures,
            "number_of_medications": number_of_medications,
            "previous_admissions": previous_admissions,
            "lab_test_abnormal": lab_test_abnormal,
            "discharge_disposition": discharge_disposition,
            "readmitted": readmitted,
        }
    )

    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Synthetic dataset generated at: {path} (rows: {len(df)})")


def ensure_data(path: str = DATA_PATH) -> pd.DataFrame:
    """
    Ensure sample_data.csv exists, has at least 1000 rows,
    and both classes in the target have at least 2 samples.
    Otherwise, generate fresh synthetic data.
    """
    regenerate = True
    if os.path.exists(path):
        try:
            df = pd.read_csv(path)
            ok_rows = len(df) >= 1000
            ok_classes = False
            if "readmitted" in df.columns:
                vc = df["readmitted"].value_counts()
                ok_classes = len(vc) >= 2 and vc.min() >= 2
            if ok_rows and ok_classes:
                regenerate = False
                print(f"Loaded existing dataset from {path} (rows: {len(df)})")
                return df
        except Exception:
            regenerate = True

    if regenerate:
        generate_synthetic_data(path=path)
        df = pd.read_csv(path)
        return df


def load_raw_data() -> pd.DataFrame:
    """Load the raw dataset (generates if missing)."""
    return ensure_data(DATA_PATH)


def get_feature_target(df: pd.DataFrame):
    X = df.drop("readmitted", axis=1)
    y = df["readmitted"].astype(int)
    return X, y


def build_preprocessor():
    """Create a ColumnTransformer for numeric + categorical preprocessing."""
    numeric_features = [
        "age",
        "length_of_stay",
        "number_of_conditions",
        "number_of_procedures",
        "number_of_medications",
        "previous_admissions",
    ]

    categorical_features = [
        "gender",
        "lab_test_abnormal",
        "discharge_disposition",
    ]

    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    return preprocessor, numeric_features, categorical_features


def split_data(test_size: float = 0.2, random_state: int = 42):
    """
    Load raw data, split into train and test, and return:
    (X_train_raw, X_test_raw, y_train, y_test)
    """
    df = load_raw_data()
    X, y = get_feature_target(df)

    # Use stratified split only if both classes have at least 2 samples
    vc = y.value_counts()
    stratify = y if (len(vc) >= 2 and vc.min() >= 2) else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    return X_train, X_test, y_train, y_test

