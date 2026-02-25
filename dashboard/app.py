import os
import joblib
import pandas as pd
import streamlit as st


BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "readmission_model.pkl")


@st.cache_resource
def load_artifact():
    if not os.path.exists(MODEL_PATH):
        st.error("Model not found. Please train the model first (option 1 in main.py).")
        return None
    return joblib.load(MODEL_PATH)


def main():
    st.set_page_config(
        page_title="Patient Readmission Risk Prediction",
        page_icon="🏥",
        layout="centered",
    )

    st.title("🏥 Patient Readmission Risk Prediction System")
    st.markdown(
        "Use this tool to estimate **30‑day hospital readmission risk** for a patient."
    )

    artifact = load_artifact()
    if artifact is None:
        st.stop()

    model = artifact["model"]
    preprocessor = artifact["preprocessor"]

    st.sidebar.header("Patient Information")

    age = st.sidebar.slider("Age (years)", 18, 90, 65)
    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    length_of_stay = st.sidebar.slider("Length of stay (days)", 1, 30, 5)
    number_of_conditions = st.sidebar.slider("Number of conditions", 0, 10, 3)
    number_of_procedures = st.sidebar.slider("Number of procedures", 0, 8, 1)
    number_of_medications = st.sidebar.slider("Number of medications", 1, 25, 7)
    previous_admissions = st.sidebar.slider("Previous admissions (last year)", 0, 8, 1)
    lab_test_abnormal = st.sidebar.selectbox(
        "Any abnormal lab tests?", ["No", "Yes"]
    )
    discharge_disposition = st.sidebar.selectbox(
        "Discharge disposition",
        ["Home", "Rehab", "Nursing Facility", "Against Medical Advice", "Other"],
    )

    input_dict = {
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

    st.subheader("Patient Snapshot")
    st.write(pd.DataFrame([input_dict]))

    if st.button("Predict Readmission Risk", type="primary"):
        df = pd.DataFrame([input_dict])
        X = preprocessor.transform(df)
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(X)[0, 1]
        else:
            decision = model.decision_function(X)
            import numpy as np

            prob = 1 / (1 + np.exp(-decision[0]))

        pred = int(prob >= 0.5)

        col1, col2 = st.columns([2, 1])
        with col1:
            st.metric(
                label="Readmission Probability",
                value=f"{prob*100:.1f}%",
            )
        with col2:
            risk_label = "High Risk" if pred == 1 else "Low Risk"
            st.metric(label="Risk Category", value=risk_label)

        st.progress(min(max(prob, 0.0), 1.0))

        if pred == 1:
            st.warning(
                "This patient is at **high risk** of readmission. "
                "Consider enhanced discharge planning and early follow-up."
            )
        else:
            st.success(
                "This patient is at **low risk** of readmission based on current information."
            )

    st.markdown("---")
    st.caption(
        "This is a synthetic demo model using generated healthcare data for educational purposes only."
    )


if __name__ == "__main__":
    main()

