import os
import sys

print("\n========== CUSTOMER INTELLIGENCE PIPELINE STARTED ==========\n")

def run_script(script_path):
    print(f"\nRunning: {script_path}")
    exit_code = os.system(f'python "{script_path}"')

    if exit_code != 0:
        print(f"\nError while running {script_path}")
        sys.exit(1)
    else:
        print(f"Finished: {script_path}")
run_script("preprocessing.py")
run_script("models/Classification_model.py")
run_script("models/Regression_model.py")
run_script("models/Ensemble_model.py")
run_script("Evaluation.py")

print("\n========== PIPELINE COMPLETED SUCCESSFULLY ==========\n")
