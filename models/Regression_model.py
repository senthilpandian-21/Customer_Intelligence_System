import pandas as pd
import warnings
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score,mean_squared_error


warnings.filterwarnings("ignore")

df = pd.read_csv(r"E:\\ML_PROJECTS\\SUPERVISED_PROJECTS\\Customer_Intelligence_Project\\data\\Cleaned\\customer_data_cleaned.csv")


X = df.drop(columns=['Churn', 'TotalCharges'])
y = df['TotalCharges']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rr = RandomForestRegressor(random_state=42)
rr.fit(X_train,y_train)

lrr = LinearRegression()
lrr.fit(X_train,y_train)

xgr = XGBRegressor()
xgr.fit(X_train,y_train)

param_grid_regression = {

    "random_forest_regressor": {
        'model': RandomForestRegressor(random_state=42),
        'params': {
            'n_estimators': [100, 200],
            'max_depth': [None, 10],
            'min_samples_split': [2, 5]
        }
    },

    "linear_regression": {
        'model': LinearRegression(),
        'params': {
            'fit_intercept': [True, False]
        }
    },

    "xgboost_regressor": {
        'model': XGBRegressor(
            objective='reg:squarederror',
            random_state=42,
             n_jobs=1
        ),
        'params': {
            'n_estimators': [100, 200],
            'max_depth': [3, 5],
            'learning_rate': [0.05, 0.1]
        }
    }
}


best_models_reg = {}

for model_name, config in param_grid_regression.items():

    print(f"\n Running GridSearch for: {model_name}")

    grid = GridSearchCV(
        estimator=config['model'],
        param_grid=config['params'],
        scoring='neg_root_mean_squared_error', 
        cv=5,
        n_jobs=-1,
        verbose=1
    )

    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_

    y_pred = best_model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, y_pred)

    print("Best Parameters:", grid.best_params_)
    print("Test RMSE:", rmse)
    print("Test R2:", r2)

    best_models_reg[model_name] = {
        'model': best_model,
        'best_params': grid.best_params_,
        'rmse': rmse,
        'r2': r2
    }

final_reg_model_name = min(
    best_models_reg,
    key=lambda x: best_models_reg[x]['rmse']
)

final_reg_model = best_models_reg[final_reg_model_name]['model']


joblib.dump(
    final_reg_model,
    r"E:\\ML_PROJECTS\SUPERVISED_PROJECTS\\Customer_Intelligence_Project\\models\\value_model.pkl"
)

print("Regression model saved")

print("\n FINAL BEST REGRESSION MODEL:", final_reg_model_name)
print("RMSE:", best_models_reg[final_reg_model_name]['rmse'])
print("R2:", best_models_reg[final_reg_model_name]['r2'])

y_pred = final_reg_model.predict(X_test)

pd.DataFrame({"predicted_value": y_pred}).to_csv(r"E:\\ML_PROJECTS\\SUPERVISED_PROJECTS\\Customer_Intelligence_Project\\models\\value_output.csv",index=False)