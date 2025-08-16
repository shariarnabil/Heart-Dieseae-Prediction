Heart Disease Prediction Model
Overview
This project implements a machine learning model to predict heart disease using the UCI Heart Disease dataset. The model is deployed as an interactive web application using Streamlit, allowing users to input patient data and receive predictions on the likelihood of heart disease. The application uses a Random Forest classifier, achieving approximately 85–90% test accuracy, and provides visualizations such as feature importance and a confusion matrix.
Dataset
The dataset (heart_disease_data.csv) contains 303 records with 14 features, including:

Features:
age: Age of the patient (29–77 years)
sex: Gender (0 = female, 1 = male)
cp: Chest pain type (0 = typical angina, 1 = atypical angina, 2 = non-anginal pain, 3 = asymptomatic)
trestbps: Resting blood pressure (mm Hg, 94–200)
chol: Serum cholesterol (mg/dl, 126–564)
fbs: Fasting blood sugar > 120 mg/dl (0 = false, 1 = true)
restecg: Resting ECG results (0 = normal, 1 = ST-T wave abnormality, 2 = left ventricular hypertrophy)
thalach: Maximum heart rate achieved (71–202)
exang: Exercise-induced angina (0 = no, 1 = yes)
oldpeak: ST depression induced by exercise (0–6.2)
slope: Slope of the peak exercise ST segment (0 = downsloping, 1 = flat, 2 = upsloping)
ca: Number of major vessels colored by fluoroscopy (0–3)
thal: Thalassemia (0 = normal, 1 = fixed defect, 2 = reversible defect, 3 = unknown)


Target: Presence of heart disease (0 = no, 1 = yes)

The dataset has no missing values and is slightly imbalanced (~54% positive cases).
Model

Algorithm: Random Forest Classifier (n_estimators=100, random_state=2)
Preprocessing: Features are scaled using StandardScaler to standardize to mean 0 and variance 1.
Performance:
Training Accuracy: ~95–100% (expected due to Random Forest’s tendency to fit training data closely)
Test Accuracy: ~85–90% (based on 20% test split)
Key Metrics: Precision, recall, and F1-score are displayed in the app’s classification report.


Feature Importance: Visualized in the app, typically highlighting cp (chest pain type), ca (number of vessels), and thalach (max heart rate) as top predictors.

Installation

Clone the Repository:
git clone <repository-url>
cd Heart-Disease-Prodiction-Model-main


Set Up a Virtual Environment (recommended):
conda create -n tfenv python=3.9
conda activate tfenv


Install Dependencies:
pip install streamlit pandas numpy scikit-learn pillow seaborn matplotlib


Ensure Required Files:

Place heart_disease_data.csv and heart_img.jpg in the project directory.



Usage

Run the Streamlit App:
streamlit run app.py


Open the provided URL (e.g., http://localhost:8501) in a browser.


Interact with the App:

In the sidebar, enter patient data for the 13 features (e.g., age, sex, cholesterol).
Click the "Predict" button to see if the patient has heart disease.
View model performance (training/test accuracy, classification report).
Explore visualizations (feature importance, confusion matrix) and dataset details.


Example Input:

Age: 43, Sex: Male (1), Chest Pain Type: Typical Angina (0), Resting BP: 120, Cholesterol: 177, FBS: False (0), Resting ECG: Normal (0), Max Heart Rate: 120, Exercise Angina: Yes (1), ST Depression: 2.5, Slope: Flat (1), Major Vessels: 0, Thalassemia: Reversible Defect (3)
Expected Output: "This person does not have heart disease."



Project Structure

app.py: Streamlit application for heart disease prediction.
heart_disease_data.csv: UCI Heart Disease dataset.
heart_img.jpg: Image displayed in the app.
Heart Disease Prediction Projects.ipynb: Jupyter notebook with initial model development.

Troubleshooting

Low Accuracy: If test accuracy is below 80%, check for data issues (e.g., outliers in chol) or rerun with hyperparameter tuning (see notebook).
Image Not Found: Ensure heart_img.jpg is in the project directory.
Warnings: If scikit-learn warnings appear, verify that input data is a DataFrame with correct column names.
Streamlit Errors: Run with streamlit run app.py, not python app.py.

Future Improvements

Add model selection (e.g., Logistic Regression vs. Random Forest) via a dropdown.
Implement hyperparameter tuning with GridSearchCV for better accuracy.
Deploy the app to Streamlit Cloud or Heroku for public access.
Add more visualizations (e.g., ROC curve, feature distribution plots).

License
This project is open-source and available under the MIT License.