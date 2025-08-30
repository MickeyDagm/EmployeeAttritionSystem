Employee Attrition Prediction
This project develops a machine learning model to predict employee attrition using the IBM HR Analytics Employee Attrition & Performance dataset. The model uses a Gradient Boosting Classifier (XGBoost) integrated with a Flask-based web application to provide a user-friendly interface for predicting attrition risk and viewing key factors.
Requirements
Software

File Structure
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


Python 3.10
Libraries: pandas, numpy, scikit-learn, xgboost, imblearn, flask
IDE: Visual Studio Code

Hardware
Minimum: Laptop with 16GB RAM, Intel i7 processor, 512GB SSD

Operating System
Windows 11 (primary development)
Compatible with Linux or macOS

Instructions to Run the Application
Navigate to the project directory:cd employee_attrition_prediction

Install Dependencies
Install required Python libraries from requirements.txt: py -3.10 -m pip install -r requirements.txt

Process Dataset:

Run src/preprocess_data.py to preprocess the data: py -3.10 src/preprocess_data.py

Train the Model

Run src/train_model.py to train the XGBoost model: py -3.10 src/train_model.py

Evaluate the Model

Run src/evaluate_model.py to evaluate performance and tune hyperparameters: py -3.10 src/evaluate_model.py

Run the Flask Application

Run src/app.py to start the web server: py -3.10 src/app.py

Open a browser and navigate to http://127.0.0.1:5000 to access the UI.
Enter employee details in the form and submit to view the attrition risk and top influencing factors.

Notes
Dataset: IBM HR Analytics Employee Attrition & Performance.
The model achieves ≥85% accuracy and predictions take <3 seconds.
The UI allows input of all dataset attributes and displays attrition risk with a probability and top 5 feature importance rankings.
Feature importance can guide HR interventions, fulfilling the functional requirement for insights.

The mapping for training the model
| Column         | Example Mapping                                                        |
| -------------- | ---------------------------------------------------------------------- |
| Attrition      | `'No' → 0`, `'Yes' → 1`                                                |
| BusinessTravel | `'Non-Travel' → 0`, `'Travel_Rarely' → 1`, `'Travel_Frequently' → 2`   |
| Department     | `'Sales' → 2`, `'Research & Development' → 1`, `'Human Resources' → 0` |
| EducationField | `'Life Sciences' → 3`, `'Other' → 4`, ...                              |
| Gender         | `'Male' → 1`, `'Female' → 0`                                           |
| JobRole        | `'Sales Executive' → 7`, `'Research Scientist' → 6`, etc.              |
| MaritalStatus  | `'Single' → 2`, `'Married' → 1`, `'Divorced' → 0`                      |
| OverTime       | `'Yes' → 1`, `'No' → 0`                                                |

