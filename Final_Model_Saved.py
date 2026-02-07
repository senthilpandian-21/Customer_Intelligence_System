import pandas as pd
import joblib

df = pd.read_csv(
    r"E:\\ML_PROJECTS\SUPERVISED_PROJECTS\\Customer_Intelligence_Project\\data\\Cleaned\\customer_data_cleaned.csv"
)
X = df.drop(columns=['Churn', 'TotalCharges'])





churn_model = joblib.load(
    r"E:\\ML_PROJECTS\SUPERVISED_PROJECTS\\Customer_Intelligence_Project\\models\\churn_model.pkl"
)

value_model = joblib.load(
    r"E:\\ML_PROJECTS\SUPERVISED_PROJECTS\\Customer_Intelligence_Project\\models\\value_model.pkl"
)
print("Models loaded successfully\n")


churn_probability = churn_model.predict_proba(X)[:, 1]

predicted_value = value_model.predict(X)

output_df = pd.DataFrame({
    "churn_probability": churn_probability,
    "predicted_total_charges": predicted_value
})

output_df.to_csv(
    r"E:\\ML_PROJECTS\\SUPERVISED_PROJECTS\\Customer_Intelligence_Project\\models\\final_predictions.csv",
    index=False
)

print("Predictions saved to final_predictions.csv")