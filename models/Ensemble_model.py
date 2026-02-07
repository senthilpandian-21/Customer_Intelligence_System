import pandas as pd
import warnings
from sklearn.preprocessing import MinMaxScaler


warnings.filterwarnings("ignore")


churn_df = pd.read_csv(
    r"E:\\ML_PROJECTS\\SUPERVISED_PROJECTS\\Customer_Intelligence_Project\\models\\churn_output.csv"
)

value_df = pd.read_csv(
    r"E:\\ML_PROJECTS\\SUPERVISED_PROJECTS\\Customer_Intelligence_Project\\models\\value_output.csv"
)

assert len(churn_df) == len(value_df), "Mismatch in ensemble inputs!"

scaler = MinMaxScaler()
value_scaled = scaler.fit_transform(value_df[['predicted_value']])

CHURN_WEIGHT = 0.6
VALUE_WEIGHT = 0.4

final_score = (
    CHURN_WEIGHT * churn_df['churn_probability'] +
    VALUE_WEIGHT * value_scaled.flatten()
)

def risk_segment(score):
    if score >= 0.7:
        return "High Risk – High Priority"
    elif score >= 0.4:
        return "Medium Risk"
    else:
        return "Low Risk"

ensemble_df = pd.DataFrame({
    "churn_probability": churn_df['churn_probability'],
    "normalized_value": value_scaled.flatten(),
    "final_score": final_score
})

ensemble_df["risk_segment"] = ensemble_df["final_score"].apply(risk_segment)


ensemble_df.to_csv(
    r"E:\\ML_PROJECTS\\SUPERVISED_PROJECTS\\Customer_Intelligence_Project\\models\\ensemble_output.csv",
    index=False
)

print("Ensemble completed successfully")
print(ensemble_df.head())
