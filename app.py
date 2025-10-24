import streamlit as st
import pandas as pd
import joblib
import numpy as np  
from sklearn.base import BaseEstimator, TransformerMixin  

#  DEFINE THE CUSTOM TRANSFORMER CLASS
class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom transformer to create new features for the churn model.
    """
    def fit(self, X, y=None):
        # This transformer doesn't need to learn anything
        return self
    
    def transform(self, X, y=None):
        # Make a copy to avoid changing the original data
        X_transformed = X.copy()
        
        # --- Create the 5 engineered features ---
        
        # 1. IsSingleProduct
        X_transformed['IsSingleProduct'] = (X_transformed['NumOfProducts'] == 1).astype(int)
        
        # 2. HasZeroBalance
        X_transformed['HasZeroBalance'] = (X_transformed['Balance'] == 0).astype(int)
        
        # 3. CreditScoreToAge (Handle division by zero if Age is 0)
        X_transformed['CreditScoreToAge'] = X_transformed['CreditScore'] / (X_transformed['Age'].replace(0, 1))
        
        # 4. BalanceToSalaryRatio (Handle division by zero if Salary is 0)
        X_transformed['BalanceToSalaryRatio'] = X_transformed['Balance'] / (X_transformed['EstimatedSalary'].replace(0, 1))
        
        # 5. ProductsPerTenure (Handle division by zero if Tenure is 0)
        X_transformed['ProductsPerTenure'] = X_transformed['NumOfProducts'] / (X_transformed['Tenure'].replace(0, 1))

        # Handle any potential infinite values that might result
        X_transformed.replace([np.inf, -np.inf], 0, inplace=True)
        
        return X_transformed
# ==============================================================================

# Set Streamlit page configuration
st.set_page_config(
    page_title="Bank Churn Predictor",
    page_icon="🏦",
    layout="centered"
)

# --- LOAD THE NEW PIPELINE ---
# Update this filename to the new one you will create
PIPELINE_NAME = 'churn_model_pipeline_v2.pkl'

try:
    model = joblib.load(PIPELINE_NAME)
except FileNotFoundError:
    st.error(f"Model file '{PIPELINE_NAME}' not found. Please train and save the new pipeline from your notebook.")
    st.stop()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# --- App Title ---
st.title('🏦 Bank Customer Churn Prediction')
st.write("Enter the customer's details below to predict the likelihood of churn.")

# --- Create Columns for Layout ---
col1, col2 = st.columns(2)

# --- Column 1: Customer & Account Details ---
with col1:
    st.header("Customer Details")
    geography = st.selectbox('Geography', ['France', 'Spain', 'Germany'])
    gender = st.selectbox('Gender', ['Male', 'Female'])
    age = st.slider('Age', 18, 100, 35)
    
    st.divider()

    st.header("Account Details")
    credit_score = st.slider('Credit Score', 300, 850, 650)
    tenure = st.slider('Tenure (Years)', 0, 10, 5)
    balance = st.number_input('Balance ($)', 0.0, 250000.0, 50000.0)
    num_of_products = st.slider('Number of Products', 1, 4, 1)

# --- Column 2: Membership & Additional Features ---
with col2:
    st.header("Membership Details")
    has_cr_card = st.selectbox('Has Credit Card?', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
    is_active_member = st.selectbox('Is Active Member?', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
    estimated_salary = st.number_input('Estimated Salary ($)', 0.0, 200000.0, 75000.0)
    
    st.divider()

    st.header("Additional Features")
    satisfaction_score = st.slider('Satisfaction Score', 1, 5, 3)
    card_type = st.selectbox('Card Type', ['DIAMOND', 'GOLD', 'SILVER', 'PLATINUM'])
    point_earned = st.number_input('Point Earned', 0, 2000, 500)


# --- Prediction Button ---
if st.button('Predict Churn', use_container_width=True):
    
    # Create a dictionary from all the inputs
    # This dictionary contains the RAW features, which is what our new pipeline wants
    data = {
        'CreditScore': credit_score,
        'Geography': geography,
        'Gender': gender,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_of_products,
        'HasCrCard': has_cr_card,
        'IsActiveMember': is_active_member,
        'EstimatedSalary': estimated_salary,
        'Satisfaction Score': satisfaction_score,
        'Card Type': card_type,
        'Point Earned': point_earned
    }
    
    # Convert dictionary to DataFrame
    features = pd.DataFrame(data, index=[0])
    
    st.write("### Prediction Input:")
    st.dataframe(features)
    
    engineer = ChurnFeatureEngineer()

    features_engineered = engineer.transform(features)
    # --- Make Prediction ---
    try:
        # The new pipeline will now work
        prediction = model.predict(features_engineered)[0]
        probability = model.predict_proba(features_engineered)[0][1] # Probability of class 1 (Churn)
        
        if prediction == 1:
            st.error(f'**Prediction: Customer Will Churn** (Probability: {probability:.2%})', icon="🚨")
        else:
            st.success(f'**Prediction: Customer Will Not Churn** (Probability: {probability:.2%})', icon="✅")
            
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")