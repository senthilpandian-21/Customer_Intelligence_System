# Customer Intelligence System using Supervised Machine Learning

## 🔍 Project Overview
This project implements an **end-to-end supervised machine learning pipeline** to analyze customer behavior and generate actionable business insights.

The system predicts:
- **Customer Churn Probability** (Classification)
- **Customer Lifetime Value (Total Charges)** (Regression)
- **Final Customer Risk Score** using **Ensemble Learning**

The project is implemented using **pure Python scripts (`.py`)**, following **industry-style ML workflows** without notebooks.

---

Problem Statement
Telecom companies lose revenue when customers churn.  
This project helps businesses to:
- Identify customers who are likely to churn
- Estimate customer lifetime value
- Prioritize high-risk and high-value customers using an ensemble score

---

Machine Learning Tasks Covered

Classification – Churn Prediction
- Target Variable: `Churn` (Yes / No)
- Models Used:
  - Logistic Regression
  - Random Forest Classifier
  - XGBoost Classifier
- Evaluation Metrics:
  - ROC-AUC
  - Precision, Recall, F1-Score

---

Regression – Customer Value Prediction
- Target Variable: `TotalCharges`
- Models Used:
  - Linear Regression
  - Random Forest Regressor
  - XGBoost Regressor
- Evaluation Metrics:
  - RMSE
  - R² Score

---

Ensemble Learning
- Combines:
  - Churn probability from the classification model
  - Normalized customer value from the regression model
- Produces a "final risk score"
- Customers are segmented into:
  - High Risk – High Priority
  - Medium Risk
  - Low Risk

---

Project Structure
    Customer_Intelligence_Project/
    │
    ├── data/
    │ └── Cleaned/
    │ └── customer_data_cleaned.csv
    │
    ├── models/
    │ ├── Classification_model.py
    │ ├── Regression_model.py
    │ ├── Ensemble_model.py
    │ ├── churn_model.pkl
    │ ├── value_model.pkl
    │ ├── churn_output.csv
    │ ├── value_output.csv
    │ ├── ensemble_output.csv
    │
    ├── preprocessing.py
    ├── evaluation.py
    ├── predict.py
    ├── main.py
    ├── evaluation_summary.csv
    └── README.md



---
 End-to-End Pipeline Flow
    Raw Data
    ↓
    Preprocessing
    ↓
    Classification (GridSearchCV)
    ↓
    Regression (GridSearchCV)
    ↓
    Model Saving (joblib)
    ↓
    Ensemble Scoring
    ↓
    Evaluation
    ↓
    Fast Prediction using Saved Models




---
 Technologies Used
- Python 3.x
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Joblib

---
 How to Run the Project

Step 1: Run Full Pipeline (ONE TIME – Heavy Computation)

  python main.py
   
 This step performs:

        Data preprocessing

        Model training and hyperparameter tuning

        Saving best models

        Ensemble score generation

        Final evaluation

Step 2: Predict Using Saved Models 
 python Final_Model_Saved.py
        Loads the saved models

        Generates predictions in seconds

        No retraining required


Author
    Senthil Pandian (AI/ML Enthusiast | Python Developer)