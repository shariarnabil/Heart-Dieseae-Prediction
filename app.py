
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from PIL import Image
import seaborn as sns
import matplotlib.pyplot as plt

# Load and preprocess data
heart_data = pd.read_csv('heart_disease_data.csv')
X = heart_data.drop(columns='target', axis=1)
Y = heart_data['target']

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, stratify=Y, random_state=2)

# Scale the data
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)

# Train Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=2)
model.fit(X_train_scaled, Y_train)

# Model performance
train_pred = model.predict(X_train_scaled)  # Fixed typo
train_acc = accuracy_score(Y_train, train_pred)
test_pred = model.predict(X_test_scaled)
test_acc = accuracy_score(Y_test, test_pred)

# Streamlit app
st.title('Heart Disease Prediction Model')

# Sidebar for input
st.sidebar.header('Enter Patient Data')
def get_user_input():
    age = st.sidebar.number_input('Age', min_value=0, max_value=120, value=43)
    sex = st.sidebar.selectbox('Sex', options=[0, 1], format_func=lambda x: 'Female' if x == 0 else 'Male')
    cp = st.sidebar.selectbox('Chest Pain Type', options=[0, 1, 2, 3], format_func=lambda x: ['Typical Angina', 'Atypical Angina', 'Non-Anginal Pain', 'Asymptomatic'][x])
    trestbps = st.sidebar.number_input('Resting Blood Pressure (mm Hg)', min_value=0, max_value=300, value=120)
    chol = st.sidebar.number_input('Cholesterol (mg/dl)', min_value=0, max_value=600, value=177)
    fbs = st.sidebar.selectbox('Fasting Blood Sugar > 120 mg/dl', options=[0, 1], format_func=lambda x: 'False' if x == 0 else 'True')
    restecg = st.sidebar.selectbox('Resting ECG', options=[0, 1, 2], format_func=lambda x: ['Normal', 'ST-T Wave Abnormality', 'Left Ventricular Hypertrophy'][x])
    thalach = st.sidebar.number_input('Max Heart Rate', min_value=0, max_value=250, value=120)
    exang = st.sidebar.selectbox('Exercise-Induced Angina', options=[0, 1], format_func=lambda x: 'No' if x == 0 else 'Yes')
    oldpeak = st.sidebar.number_input('ST Depression', min_value=0.0, max_value=10.0, value=2.5, step=0.1)
    slope = st.sidebar.selectbox('Slope of Peak Exercise ST Segment', options=[0, 1, 2], format_func=lambda x: ['Downsloping', 'Flat', 'Upsloping'][x])
    ca = st.sidebar.number_input('Number of Major Vessels (0-3)', min_value=0, max_value=3, value=0)
    thal = st.sidebar.selectbox('Thalassemia', options=[0, 1, 2, 3], format_func=lambda x: ['Normal', 'Fixed Defect', 'Reversible Defect', 'Unknown'][x])
    
    # Create DataFrame
    data = {
        'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps, 'chol': chol,
        'fbs': fbs, 'restecg': restecg, 'thalach': thalach, 'exang': exang,
        'oldpeak': oldpeak, 'slope': slope, 'ca': ca, 'thal': thal
    }
    return pd.DataFrame([data])

# Get input
input_df = get_user_input()

# Predict
if st.sidebar.button('Predict'):
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)
    st.subheader('Prediction Result')
    if prediction[0] == 0:
        st.success("This person does not have heart disease.")
    else:
        st.error("This person has heart disease.")

# Display image
try:
    img = Image.open('heart_img.jpg')
    st.image(img, width=150, caption='Heart Disease Prediction')
except FileNotFoundError:
    st.warning("Image 'heart_img.jpg' not found. Please ensure it is in the same directory as app.py.")

# Model performance
st.subheader("Model Performance")
st.write(f"**Training Accuracy**: {train_acc:.2%}")
st.write(f"**Test Accuracy**: {test_acc:.2%}")
st.write("**Classification Report**:\n")
st.text(classification_report(Y_test, test_pred))

# Feature importance
st.subheader("Feature Importance")
importances = pd.DataFrame({'Feature': X.columns, 'Importance': model.feature_importances_})
st.bar_chart(importances.set_index('Feature'))

# Confusion matrix visualization
st.subheader("Confusion Matrix")
cm = confusion_matrix(Y_test, test_pred)
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')
ax.set_title('Confusion Matrix')
st.pyplot(fig)

# Dataset overview
st.subheader("About the Data")
st.write("Dataset Preview:")
st.dataframe(heart_data.head())
st.write("Dataset Description:")
st.dataframe(heart_data.describe())
