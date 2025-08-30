from flask import Flask, render_template, request, jsonify
import pandas as pd
import pickle
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from jinja2 import TemplateNotFound

# Initializing Flask app with template folder
app = Flask(__name__, template_folder='templates')

# Loading the trained model and preprocessing objects
try:
    with open('model/xgb_model.pkl', 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    raise FileNotFoundError("Model file 'model/xgb_model.pkl' not found")

# Defining categorical and numerical columns
categorical_cols = ['BusinessTravel', 'Department', 'EducationField', 'Gender', 'JobRole', 'MaritalStatus', 'OverTime']
numerical_cols = ['Age', 'DailyRate', 'DistanceFromHome', 'Education', 'EnvironmentSatisfaction', 
                  'HourlyRate', 'JobInvolvement', 'JobLevel', 'JobSatisfaction', 'MonthlyIncome', 
                  'MonthlyRate', 'NumCompaniesWorked', 'PercentSalaryHike', 'PerformanceRating', 
                  'RelationshipSatisfaction', 'StockOptionLevel', 'TotalWorkingYears', 
                  'TrainingTimesLastYear', 'WorkLifeBalance', 'YearsAtCompany', 
                  'YearsInCurrentRole', 'YearsSinceLastPromotion', 'YearsWithCurrManager']

# Loading preprocessed dataset to fit encoders and scaler
try:
    data = pd.read_csv('data/preprocessed_employee_attrition.csv')
    X = data.drop('Attrition', axis=1)
    print("Unique values in gender:", X['Gender'].unique())
except FileNotFoundError:
    raise FileNotFoundError("Preprocessed data 'data/preprocessed_employee_attrition.csv' not found")

# Initializing encoders and scaler
le_dict = {col: LabelEncoder().fit(X[col]) for col in categorical_cols}
scaler = StandardScaler().fit(X[numerical_cols])

@app.route('/')
def home():
    # Render home page
    try:
        return render_template('index.html')
    except TemplateNotFound:
        return jsonify({'error': 'Template index.html not found'}), 500

@app.route('/predict', methods=['POST'])
def predict():
    # Handle prediction request
    try:
        # Collecting Form Data
        input_data = {}
        for col in categorical_cols + numerical_cols:
            if col not in request.form:
                return render_template('result.html', error=f"Missing input for {col}")
            input_data[col] = request.form[col]

        # Preprocess categorical variables
        for col in categorical_cols:
            try:
                input_data[col] = le_dict[col].transform([input_data[col]])[0]
            except ValueError:
                return render_template('result.html', error=f"Invalid value for {col}")

        # Creating DataFrame of columns in the exact same order as training model
        # Get the correct features order from the model
        try:
            feature_order = model.get_booster().feature_names
        except AttributeError:
            feature_order = categorical_cols + numerical_cols
        
        input_df = pd.DataFrame([input_data], columns=feature_order)

        input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])

        # Make prediction
        prob = model.predict_proba(input_df)[0][1]  # Probability of attrition
        prediction = 'High Risk' if prob >= 0.5 else 'Low Risk'

        feature_importance = pd.DataFrame({
            'Feature': input_df.columns,
            'Importance': model.feature_importances_
        }).sort_values(by='Importance', ascending=False).head(5).to_dict('records')

        return render_template('result.html', prediction=prediction, probability=prob*100, 
                            feature_importance=feature_importance)
    except Exception as e:
        return render_template('result.html', error=f"Prediction error: {str(e)}")

if __name__ == '__main__':
    # Run Flask app
    app.run(debug=True)