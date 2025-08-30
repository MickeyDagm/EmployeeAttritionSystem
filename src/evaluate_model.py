import pandas as pd
import pickle
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import time
import os

# Ensure results directory exists
os.makedirs('results', exist_ok=True)

# Loading preprocessed dataset
data = pd.read_csv('data/preprocessed_employee_attrition.csv')

# Split data into features and target
X = data.drop('Attrition', axis=1)
y = data['Attrition']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Loading trained model
with open('model/xgb_model.pkl', 'rb') as f:
    xgb_model = pickle.load(f)

# Results list
results = []

# Evaluating initial model
y_pred = xgb_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

results.extend([
    {'Metric': 'Initial Accuracy', 'Value': f'{accuracy:.4f}', 'Details': ''},
    {'Metric': 'Initial Precision', 'Value': f'{precision:.4f}', 'Details': ''},
    {'Metric': 'Initial Recall', 'Value': f'{recall:.4f}', 'Details': ''},
    {'Metric': 'Initial F1 Score', 'Value': f'{f1:.4f}', 'Details': ''}
])

print(f"Initial Model Performance Metrics:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")

# Cross-validation
cv_scores = cross_val_score(xgb_model, X, y, cv=5, scoring='f1')
results.extend([
    {'Metric': 'Cross-Validation F1 Scores', 'Value': str(cv_scores.tolist()), 'Details': 'Individual fold scores'},
    {'Metric': 'Average CV F1 Score', 'Value': f'{cv_scores.mean():.4f}', 'Details': ''}
])

print(f"Cross-Validation F1 Scores: {cv_scores}")
print(f"Average CV F1 Score: {cv_scores.mean():.4f}")

# Hyperparameter tuning
param_grid = {
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.3],
    'n_estimators': [100, 200]
}
grid_search = GridSearchCV(xgb_model, param_grid, cv=5, scoring='f1', n_jobs=4)
grid_search.fit(X_train, y_train)

# Evaluating tuned model
xgb_model_tuned = grid_search.best_estimator_
y_pred_tuned = xgb_model_tuned.predict(X_test)
accuracy_tuned = accuracy_score(y_test, y_pred_tuned)
precision_tuned = precision_score(y_test, y_pred_tuned)
recall_tuned = recall_score(y_test, y_pred_tuned)
f1_tuned = f1_score(y_test, y_pred_tuned)

results.extend([
    {'Metric': 'Tuned Accuracy', 'Value': f'{accuracy_tuned:.4f}', 'Details': ''},
    {'Metric': 'Tuned Precision', 'Value': f'{precision_tuned:.4f}', 'Details': ''},
    {'Metric': 'Tuned Recall', 'Value': f'{recall_tuned:.4f}', 'Details': ''},
    {'Metric': 'Tuned F1 Score', 'Value': f'{f1_tuned:.4f}', 'Details': ''},
    {'Metric': 'Best Parameters', 'Value': str(grid_search.best_params_), 'Details': ''}
])

print(f"Tuned Model Performance Metrics:")
print(f"Accuracy: {accuracy_tuned:.4f}")
print(f"Precision: {precision_tuned:.4f}")
print(f"Recall: {recall_tuned:.4f}")
print(f"F1 Score: {f1_tuned:.4f}")
print(f"Best Parameters: {grid_search.best_params_}")

# Verifying prediction time
start_time = time.time()
xgb_model_tuned.predict(X_test[:1])
prediction_time = time.time() - start_time
results.append({'Metric': 'Prediction Time (Single Sample)', 'Value': f'{prediction_time:.4f}', 'Details': 'Seconds'})

print(f"Prediction Time for Single Sample: {prediction_time:.4f} seconds")

# Save results to results/model_evaluation_results.csv
results_df = pd.DataFrame(results)
results_df.to_csv('results/model_evaluation_results.csv', index=False)