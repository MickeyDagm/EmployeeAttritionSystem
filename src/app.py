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

# Friendly labels + HR-facing explanations for every model feature
FEATURE_META = {
    'Age': {'label': 'Age', 'description': 'Age band shapes expectations and tenure likelihood.'},
    'DailyRate': {'label': 'Daily rate', 'description': 'Pay level per working day.'},
    'HourlyRate': {'label': 'Hourly rate', 'description': 'Hourly compensation level.'},
    'MonthlyIncome': {'label': 'Monthly income', 'description': 'Pay competitiveness relative to role and market.'},
    'MonthlyRate': {'label': 'Monthly rate', 'description': 'Fixed monthly compensation level.'},
    'DistanceFromHome': {'label': 'Commute distance', 'description': 'Long commutes consistently correlate with higher turnover.'},
    'Education': {'label': 'Education level', 'description': 'Education level shapes the expected career trajectory.'},
    'NumCompaniesWorked': {'label': 'Companies worked', 'description': 'Frequent movers show a higher turnover likelihood.'},
    'TotalWorkingYears': {'label': 'Total experience', 'description': 'Overall experience influences expectations and outside opportunities.'},
    'TrainingTimesLastYear': {'label': 'Training last year', 'description': 'Development investment correlates with loyalty.'},
    'YearsAtCompany': {'label': 'Tenure at company', 'description': 'Both short tenures and very long tenures deserve attention.'},
    'YearsInCurrentRole': {'label': 'Time in current role', 'description': 'Stagnation in one role often precedes departure.'},
    'YearsSinceLastPromotion': {'label': 'Years since promotion', 'description': 'Long gaps in progression drive dissatisfaction.'},
    'YearsWithCurrManager': {'label': 'Years with manager', 'description': 'Manager tenure reflects relationship stability.'},
    'EnvironmentSatisfaction': {'label': 'Environment satisfaction', 'description': 'Low environment satisfaction is a leading indicator of churn.'},
    'JobInvolvement': {'label': 'Job involvement', 'description': 'Low involvement predicts detachment and departure.'},
    'JobLevel': {'label': 'Job level', 'description': 'Seniority band within the organisation.'},
    'JobSatisfaction': {'label': 'Job satisfaction', 'description': 'Self-reported satisfaction is a core predictor.'},
    'PercentSalaryHike': {'label': 'Recent salary hike', 'description': 'Small raises relative to tenure can signal dissatisfaction.'},
    'PerformanceRating': {'label': 'Performance rating', 'description': 'Rating trajectory can reveal flight risk.'},
    'RelationshipSatisfaction': {'label': 'Relationship satisfaction', 'description': 'Relationships at work anchor retention.'},
    'StockOptionLevel': {'label': 'Stock option level', 'description': 'Ownership stakes act as a retention anchor.'},
    'WorkLifeBalance': {'label': 'Work–life balance', 'description': 'Strain here is a fast path to burnout and exit.'},
    'OverTime': {'label': 'Overtime load', 'description': 'Overtime is one of the strongest churn signals in the model.'},
    'BusinessTravel': {'label': 'Business travel', 'description': 'Frequent travel correlates with higher risk.'},
    'Department': {'label': 'Department', 'description': 'Department-level patterns contribute to the score.'},
    'EducationField': {'label': 'Education field', 'description': 'Field of study shapes career-path expectations.'},
    'Gender': {'label': 'Gender', 'description': 'Contextual signal included in the trained model.'},
    'JobRole': {'label': 'Job role', 'description': 'Certain roles historically churn at higher rates.'},
    'MaritalStatus': {'label': 'Marital status', 'description': 'Contextual signal included in the trained model.'},
}
FEATURE_META_SET = set(FEATURE_META.keys())

DEPARTMENT_LABELS = {'0': 'Human Resources', '1': 'Research & Development', '2': 'Sales'}
JOB_ROLE_LABELS = {
    '0': 'Healthcare Representative', '1': 'Human Resources', '2': 'Laboratory Technician',
    '3': 'Manager', '4': 'Manufacturing Director', '5': 'Research Director',
    '6': 'Research Scientist', '7': 'Sales Executive', '8': 'Sales Representative',
}
GENDER_LABELS = {'0': 'Female', '1': 'Male'}
OVERTIME_LABELS = {'0': 'No', '1': 'Yes'}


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
        raw_data = {}
        for col in categorical_cols + numerical_cols:
            if col not in request.form:
                return render_template('result.html', error=f"Missing input for {col}")
            input_data[col] = request.form[col]
            raw_data[col] = request.form[col]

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
        high_risk = prob >= 0.5

        feature_importance = pd.DataFrame({
            'Feature': input_df.columns,
            'Importance': model.feature_importances_
        }).sort_values(by='Importance', ascending=False).head(5).to_dict('records')

        max_importance = max((item['Importance'] for item in feature_importance), default=1.0)

        if high_risk:
            actions = [
                'Open a retention conversation with the employee within two weeks.',
                'Benchmark pay against market for this role and level.',
                'Discuss flexibility — remote days, schedule, or workload.',
                'Map a clear growth path with near-term promotion milestones.',
                'Re-check the top driver, such as overtime load or travel expectations.',
            ]
        else:
            actions = [
                'Keep the current recognition and development cadence steady.',
                'Re-run this analysis quarterly to catch early drift.',
                'Watch the top contributing factors across the wider team.',
            ]

        profile_summary = [
            ('Age', raw_data['Age']),
            ('Gender', GENDER_LABELS.get(raw_data['Gender'], raw_data['Gender'])),
            ('Department', DEPARTMENT_LABELS.get(raw_data['Department'], raw_data['Department'])),
            ('Job role', JOB_ROLE_LABELS.get(raw_data['JobRole'], raw_data['JobRole'])),
            ('Monthly income', '$' + raw_data['MonthlyIncome']),
            ('Overtime', OVERTIME_LABELS.get(raw_data['OverTime'], raw_data['OverTime'])),
        ]

        return render_template('result.html', prediction=prediction, probability=prob*100,
                               high_risk=high_risk, feature_importance=feature_importance,
                               feature_meta=FEATURE_META, max_importance=max_importance,
                               actions=actions, profile_summary=profile_summary)
    except Exception as e:
        return render_template('result.html', error=f"Prediction error: {str(e)}")

if __name__ == '__main__':
    # Run Flask app
    app.run(debug=True)