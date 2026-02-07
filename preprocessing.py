import pandas as pd 
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


df = pd.read_csv(r"E:\\ML_PROJECTS\\SUPERVISED_PROJECTS\\Customer_Intelligence_Project\\data\\Raw_Data\\Telco-Customer-Churn.csv")

df.head()

df.info()
df.describe()
df.isnull().sum()


df['Churn'].value_counts()

df.columns
df.drop(columns=['customerID']).head()

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df = df.dropna(subset=['TotalCharges'])

y_classification = df['Churn']

y_regression = df['TotalCharges']

x = df.drop(columns=['Churn','TotalCharges'])

cat_cols = x.select_dtypes(include=['object']).columns
num_cols = x.select_dtypes(include=['int64','float64']).columns


numeric_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])


preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_pipeline, num_cols),
    ('cat', categorical_pipeline, cat_cols)
])


X_processed = preprocessor.fit_transform(x)


feature_names = preprocessor.get_feature_names_out()
X_processed_df = pd.DataFrame(X_processed.toarray(), columns=feature_names)



X_processed_df['Churn'] = y_classification.values
X_processed_df['TotalCharges'] = y_regression.values



X_processed_df.to_csv("E:\\ML_PROJECTS\\SUPERVISED_PROJECTS\\Customer_Intelligence_Project\\data\\Cleaned\\customer_data_cleaned.csv",index=False)
