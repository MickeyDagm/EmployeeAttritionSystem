import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# Loading dataset
data = pd.read_csv('data/WA_Fn-UseC_-HR-Employee-Attrition.csv')

# Verifying dataset columns
expected_columns = ['Age', 'Attrition', 'BusinessTravel', 'DailyRate', 'Department', 'DistanceFromHome', 
                    'Education', 'EducationField', 'EmployeeCount', 'EmployeeNumber', 'EnvironmentSatisfaction', 
                    'Gender', 'HourlyRate', 'JobInvolvement', 'JobLevel', 'JobRole', 'JobSatisfaction', 
                    'MaritalStatus', 'MonthlyIncome', 'MonthlyRate', 'NumCompaniesWorked', 'Over18', 
                    'OverTime', 'PercentSalaryHike', 'PerformanceRating', 'RelationshipSatisfaction', 
                    'StandardHours', 'StockOptionLevel', 'TotalWorkingYears', 'TrainingTimesLastYear', 
                    'WorkLifeBalance', 'YearsAtCompany', 'YearsInCurrentRole', 'YearsSinceLastPromotion', 
                    'YearsWithCurrManager']
assert all(col in data.columns for col in expected_columns), "The columns in the dataset do not match expected attributes"

# Drop irrelevant columns
data = data.drop(['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours'], axis=1)

# Encoding categorical variables
le = LabelEncoder()
categorical_cols = ['Attrition', 'BusinessTravel', 'Department', 'EducationField', 'Gender', 
                    'JobRole', 'MaritalStatus', 'OverTime']
for col in categorical_cols:
    data[col] = le.fit_transform(data[col])

# Handle missing data
data = data.dropna()

# Scale numerical features
scaler = StandardScaler()
numerical_cols = ['Age', 'DailyRate', 'DistanceFromHome', 'Education', 'EnvironmentSatisfaction', 
                  'HourlyRate', 'JobInvolvement', 'JobLevel', 'JobSatisfaction', 'MonthlyIncome', 
                  'MonthlyRate', 'NumCompaniesWorked', 'PercentSalaryHike', 'PerformanceRating', 
                  'RelationshipSatisfaction', 'StockOptionLevel', 'TotalWorkingYears', 
                  'TrainingTimesLastYear', 'WorkLifeBalance', 'YearsAtCompany', 
                  'YearsInCurrentRole', 'YearsSinceLastPromotion', 'YearsWithCurrManager']
data[numerical_cols] = scaler.fit_transform(data[numerical_cols])

# Handling class imbalance with SMOTE
X = data.drop('Attrition', axis=1)
y = data['Attrition']
smote = SMOTE(random_state=42, n_jobs=1)  # avoid auto-detection by explicitly setting n_jobs to 1 
X_resampled, y_resampled = smote.fit_resample(X, y)

# Save preprocessed dataset to data/preprocessed_employee_attrition.csv
preprocessed_data = pd.concat([pd.DataFrame(X_resampled, columns=X.columns), 
                              pd.Series(y_resampled, name='Attrition')], axis=1)
preprocessed_data.to_csv('data/preprocessed_employee_attrition.csv', index=False)
