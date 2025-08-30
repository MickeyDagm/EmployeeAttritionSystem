# Employee Attrition Prediction

This project builds a machine learning model to predict employee attrition using the [IBM HR Analytics Employee Attrition & Performance dataset](https://www.kaggle.com/pavansubhasht/ibm-hr-analytics-attrition-dataset). It leverages **XGBoost** (Gradient Boosting Classifier) and provides a Flask-based web application with a user-friendly UI to predict attrition risk and view key influencing factors.

## 📂 Project Structure

```text
employee_attrition_prediction/
├── data/
│   └── preprocessed_employee_attrition.csv
├── models/
│   └── xgb_model.pkl
├── src/
│   ├── preprocess_data.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── app.py
├── static/
│   └── css/
│       └── style.css
├── templates/
│   ├── index.html
│   └── result.html
├── README.md
└── requirements.txt
```

## 🛠️ Requirements
#### Software
Python: 3.10
| Libraries: pandas, numpy, scikit-learn, xgboost, imblearn, flask
| IDE: Visual Studio Code (recommended)
#### Hardware
Minimum: 16GB RAM, Intel i7 processor, 512GB SSD
#### Operating System
Developed on: Windows 11
Compatible with: Linux, macOS

## ⚡ Instructions to Run

Clone the Repository and navigate to folder (cd employee_attrition_prediction)


Install Dependencies: py -3.10 -m pip install -r requirements.txt


Process Dataset: py -3.10 src/preprocess_data.py


## Train the Model
py -3.10 src/train_model.py


Evaluate the Model: py -3.10 src/evaluate_model.py


Run the Flask Application: py -3.10 src/app.py


Open your browser and navigate to http://127.0.0.1:5000


## 🌐 Application Features
```text
✅ Enter employee details via a simple web UI
✅ Predict attrition risk with probability scores
✅ Display top 5 influencing features for each prediction
✅ Provide insights for HR interventions
✅ Model achieves ≥85% accuracy
✅ Predictions run in <3 seconds
```
## 📊 Feature Mapping for Model Training
| Column          | Mapping Example                              |
|-----------------|----------------------------------------------|
| Attrition       | No → 0, Yes → 1                             |
| BusinessTravel  | Non-Travel → 0, Travel_Rarely → 1, Travel_Frequently → 2 |
| Department      | Sales → 2, Research & Development → 1, Human Resources → 0 |
| EducationField  | Life Sciences → 3, Other → 4, ...           |
| Gender         | Male → 1, Female → 0                        |
| JobRole        | Sales Executive → 7, Research Scientist → 6, ... |
| MaritalStatus  | Single → 2, Married → 1, Divorced → 0       |
| OverTime       | Yes → 1, No → 0                             |

## 📌 Notes
```
Dataset: IBM HR Analytics Employee Attrition & Performance
Class Imbalance: Handled using SMOTE (imblearn)
Explainability: Feature importance from XGBoost drives insights
```

