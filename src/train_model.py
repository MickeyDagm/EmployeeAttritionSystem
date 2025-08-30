import pandas as pd
from xgboost import XGBClassifier
import pickle
import time

# Loading preprocessed dataset
data = pd.read_csv('data/preprocessed_employee_attrition.csv')

# Spliting data into features and target
X = data.drop('Attrition', axis=1)
y = data['Attrition']

# Building and training XGBoost model
xgb_model = XGBClassifier(random_state=42, eval_metric='logloss')
start_time = time.time()
xgb_model.fit(X, y)
training_time = time.time() - start_time
print(f"Training Time: {training_time:.2f} seconds")

# Save trained model to models/xgb_model.pkl
with open('model/xgb_model.pkl', 'wb') as f:
    pickle.dump(xgb_model, f)