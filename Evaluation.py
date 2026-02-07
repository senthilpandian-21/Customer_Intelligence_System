import pandas as pd
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    mean_squared_error,
    r2_score
)

print("\n========== EVALUATION STARTED ==========\n")

df = pd.read_csv(
    r"E:\ML_PROJECTS\SUPERVISED_PROJECTS\Customer_Intelligence_Project\data\Cleaned\customer_data_cleaned.csv"
)
y_class = df['Churn'].map({'Yes': 1, 'No': 0})
y_reg = df['TotalCharges']


churn_df = pd.read_csv(
    r"E:\ML_PROJECTS\SUPERVISED_PROJECTS\Customer_Intelligence_Project\models\churn_output.csv"
)

y_prob = churn_df['churn_probability']
y_pred_class = (y_prob >= 0.5).astype(int)
print("----- CLASSIFICATION EVALUATION (CHURN) -----")
roc_auc = roc_auc_score(y_class[:len(y_prob)], y_prob)
cm = confusion_matrix(y_class[:len(y_prob)], y_pred_class)
print("ROC-AUC:", roc_auc)
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n")
print(classification_report(y_class[:len(y_prob)], y_pred_class))

value_df = pd.read_csv(
    r"E:\ML_PROJECTS\SUPERVISED_PROJECTS\Customer_Intelligence_Project\models\value_output.csv"
)
y_pred_reg = value_df['predicted_value']
print("\n----- REGRESSION EVALUATION (TOTAL CHARGES) -----")
mse = mean_squared_error(
    y_reg[:len(y_pred_reg)],
    y_pred_reg
)
rmse = mse ** 0.5

r2 = r2_score(
    y_reg[:len(y_pred_reg)],
    y_pred_reg
)
print("RMSE:", rmse)
print("R2 Score:", r2)

ensemble_df = pd.read_csv(
    r"E:\ML_PROJECTS\SUPERVISED_PROJECTS\Customer_Intelligence_Project\models\ensemble_output.csv"
)
print("\n----- ENSEMBLE EVALUATION -----")
print("\nEnsemble Statistics:\n")
print(ensemble_df.describe())
print("\nRisk Segment Distribution:\n")
print(ensemble_df['risk_segment'].value_counts())

summary_df = pd.DataFrame([{
    "Classification_ROC_AUC": roc_auc,
    "Regression_RMSE": rmse,
    "Regression_R2": r2,
    "High_Risk_Customers": (
        ensemble_df['risk_segment'] == "High Risk – High Priority"
    ).sum(),
    "Total_Customers_Evaluated": len(ensemble_df)
}])

summary_df.to_csv(
    r"E:\ML_PROJECTS\SUPERVISED_PROJECTS\Customer_Intelligence_Project\models\evaluation_summary.csv",
    index=False
)

print("\nEvaluation summary saved")
print("\n========== EVALUATION COMPLETED ==========\n")
