import os
import subprocess
import sys

from src import train_model, evaluate_model
from src.predict import cli_predict


def run_train():
    train_model.main()


def run_evaluate():
    evaluate_model.main()


def run_prediction():
    cli_predict()


def run_dashboard():
    dashboard_path = os.path.join("dashboard", "app.py")
    if not os.path.exists(dashboard_path):
        print("dashboard/app.py not found.")
        return

    cmd = [sys.executable, "-m", "streamlit", "run", dashboard_path]
    subprocess.run(cmd)


def print_menu():
    print("\n=== Patient Readmission Risk Prediction System ===")
    print("1. Train model")
    print("2. Evaluate model")
    print("3. Run single prediction (CLI)")
    print("4. Launch Streamlit dashboard")
    print("5. Exit")


def main():
    while True:
        print_menu()
        choice = input("Select an option (1-5): ").strip()

        if choice == "1":
            run_train()
        elif choice == "2":
            run_evaluate()
        elif choice == "3":
            run_prediction()
        elif choice == "4":
            run_dashboard()
        elif choice == "5":
            print("Goodbye.")
            break
        else:
            print("Invalid choice, please try again.")


if __name__ == "__main__":
    main()

