Heart Disease Prediction Model
Overview
This project implements a Random Forest Classifier to predict heart disease using the UCI Heart Disease dataset. Deployed as a Streamlit web app, it allows users to input patient data and receive predictions on heart disease likelihood, with visualizations like feature importance and confusion matrix. Test accuracy is approximately 85–90%.
Dataset

Source: UCI Heart Disease dataset (heart_disease_data.csv, 303 records, 14 features)
Features:
age: 29–77 years
sex: 0 (female), 1 (male)
cp: Chest pain type (0–3)
trestbps: Resting blood pressure (94–200 mm Hg)
chol: Cholesterol (126–564 mg/dl)
fbs: Fasting blood sugar > 120 mg/dl (0/1)
restecg: Resting ECG (0–2)
thalach: Max heart rate (71–202)
exang: Exercise-induced angina (0/1)
oldpeak: ST depression (0–6.2)
slope: ST segment slope (0–2)
ca: Major vessels (0–3)
thal: Thalassemia (0–3)


Target: Heart disease (0 = no, 1 = yes)
Notes: No missing values, ~54% positive cases.

Model

Algorithm: Random Forest Classifier (n_estimators=100, random_state=2)
Preprocessing: Features scaled with StandardScaler
Performance:
Training Accuracy: ~95–100%
Test Accuracy: ~85–90%
Metrics: Precision, recall, F1-score (via app)


Key Features: cp, ca, thalach (visualized in app)

Installation

Clone the repository:git clone <repository-url>
cd Heart-Disease-Prediction-Model-main


Set up a virtual environment (recommended):conda create -n tfenv python=3.9
conda activate tfenv


Install dependencies:pip install streamlit pandas numpy scikit-learn pillow seaborn matplotlib


Ensure heart_disease_data.csv and heart_img.jpg are in the project directory.

Usage

Run the Streamlit app:streamlit run app.py


Open the URL (e.g., http://localhost:8501) in a browser.
Enter patient data in the sidebar (e.g., age, sex, cholesterol).
Click "Predict" to view results, metrics, and visualizations (feature importance, confusion matrix).

Example Input:

Age: 43, Sex: Male (1), Chest Pain: 0, Resting BP: 120, Cholesterol: 177, FBS: 0, Resting ECG: 0, Max Heart Rate: 120, Exercise Angina: 1, ST Depression: 2.5, Slope: 1, Major Vessels: 0, Thalassemia: 3
Output: "This person does not have heart disease."

Project Structure

app.py: Streamlit app for prediction
heart_disease_data.csv: UCI dataset
heart_img.jpg: App display image
Heart Disease Prediction Projects.ipynb: Model development notebook

Troubleshooting

Low Accuracy: Check data for outliers (e.g., chol) or tune hyperparameters (see notebook).
Image Not Found: Ensure heart_img.jpg is present.
Warnings: Verify input data is a DataFrame with correct column names.
Streamlit Errors: Use streamlit run app.py, not python app.py.

Future Improvements

Add model selection (e.g., Logistic Regression vs. Random Forest).
Implement GridSearchCV for hyperparameter tuning.
Deploy to Streamlit Cloud or Heroku.
Add ROC curve and feature distribution plots.

License
MIT License
