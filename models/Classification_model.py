import pandas as pd
import warnings
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score


warnings.filterwarnings("ignore")


df = pd.read_csv(r"E:\\ML_PROJECTS\\SUPERVISED_PROJECTS\\Customer_Intelligence_Project\\data\\Cleaned\\customer_data_cleaned.csv")


X = df.drop(columns=['Churn','TotalCharges'])
y = df['Churn']

y = y.map({'Yes':1,"No":0})

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)

lr = LogisticRegression()
lr.fit(X_train,y_train)

xgb = XGBClassifier()
xgb.fit(X_train,y_train)


param_grid = {

    "random_forest": {
        'model': RandomForestClassifier(random_state=42),
        'params': {
            'n_estimators': [100, 200],
            'max_depth': [None, 10],
            'min_samples_split': [2, 5]
        }
    },

    "logistic_regression": {
        'model': LogisticRegression(max_iter=1000),
        'params': [
            {
                'penalty': ['l1'],
                'C': [0.1, 1, 10],
                'solver': ['saga']
            },
            {
                'penalty': ['l2'],
                'C': [0.1, 1, 10],
                'solver': ['lbfgs', 'saga']
            }
        ]
    },

    "xgboost_classifier": {
        'model': XGBClassifier(
            objective='binary:logistic',
            eval_metric='logloss',
            random_state=42
        ),
        'params': {
            'n_estimators': [100, 200],
            'max_depth': [3, 5],
            'learning_rate': [0.05, 0.1]
        }
    }
}

best_models = {}

for model_name, config in param_grid.items():

    print(f"\n Running GridSearch for: {model_name}")

    grid = GridSearchCV(
        estimator=config['model'],
        param_grid=config['params'],
        scoring='roc_auc',
        cv=5,
        n_jobs=-1,
        verbose=1
    )

    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_prob)

    print("Best Parameters:", grid.best_params_)
    print("Test ROC-AUC:", roc_auc)
    print(classification_report(y_test, y_pred))


    best_models[model_name] = {
        'model': best_model,
        'best_params': grid.best_params_,
        'roc_auc': roc_auc
    }

final_model_name = max(
    best_models,
    key=lambda x: best_models[x]['roc_auc']
)

final_model = best_models[final_model_name]['model']

print("\n FINAL BEST MODEL:", final_model_name)
print("ROC-AUC:", best_models[final_model_name]['roc_auc'])


final_model = best_models[final_model_name]['model']
joblib.dump(
    final_model,
    r"E:\\ML_PROJECTS\SUPERVISED_PROJECTS\\Customer_Intelligence_Project\\models\\churn_model.pkl"
)

print("Churn model saved")

y_prob = final_model.predict_proba(X_test)[:, 1]

pd.DataFrame({"churn_probability": y_prob}).to_csv(r"E:\\ML_PROJECTS\\SUPERVISED_PROJECTS\\Customer_Intelligence_Project\\models\\churn_output.csv",index=False)
