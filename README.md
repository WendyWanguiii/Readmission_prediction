# Patient Readmission Risk Prediction System

A complete, local, end-to-end machine learning project for predicting **hospital readmission risk** using synthetic healthcare data.

- **Tech stack**: Python, pandas, numpy, scikit-learn, XGBoost, matplotlib, seaborn, joblib, streamlit
- **Goal**: Predict whether a patient will be readmitted within 30 days based on clinical and administrative features.

> All data is synthetic and generated locally. This project is for learning and demonstration only.

## Project Structure

```text
readmission_prediction/
│
├── data/
│   └── sample_data.csv          # synthetic data (auto-generated if missing)
│
├── notebooks/
│   └── exploration.ipynb        # optional EDA notebook
│
├── src/
│   ├── data_preprocessing.py    # data loading, synthetic generator, preprocessing
│   ├── train_model.py           # trains Logistic Regression, Random Forest, XGBoost
│   ├── evaluate_model.py        # evaluates saved model
│   └── predict.py               # helper functions & CLI prediction
│
├── models/
│   └── readmission_model.pkl    # best model + preprocessor (created after training)
│
├── dashboard/
│   └── app.py                   # Streamlit dashboard
│
├── requirements.txt
├── README.md
└── main.py
```

## Installation

1. Create and activate a virtual environment (recommended):

   ```bash
   cd readmission_prediction
   python -m venv venv
   venv\Scripts\activate  # on Windows
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## How to Train the Model

From the project root:

```bash
python -m src.train_model
```

or use the menu:

```bash
python main.py
```

and choose option `1` (Train model).

This will:

- Generate a synthetic dataset (1500 rows) if it doesn't exist.
- Train Logistic Regression, Random Forest, and XGBoost.
- Compare accuracy and select the best model.
- Save the model + preprocessor to `models/readmission_model.pkl`.

## How to Evaluate the Model

```bash
python -m src.evaluate_model
```

or via the menu (option `2`).

You will see:

- Accuracy
- Precision
- Recall
- F1 score
- Confusion matrix (printed and plotted)

## How to Run a Prediction (CLI)

```bash
python -m src.predict
```

or via the menu (option `3`).

You will be prompted to enter patient features and the script prints:

- Risk label (High/Low)
- Readmission probability

## How to Run the Dashboard

From the project root:

```bash
streamlit run dashboard/app.py
```

or via the menu (option `4`).

The Streamlit app will open in your browser, where you can:

- Input patient information (age, length of stay, comorbidities, etc.).
- View readmission probability and risk category.
- See a clean UI suitable for demos and presentations.

