# 🏦 End-to-End Bank Customer Churn Prediction

This project is a complete, end-to-end data science workflow that predicts bank customer churn. It analyzes customer data, benchmarks multiple machine learning models, and deploys the best-performing model as an interactive Streamlit web application.

---

## 🎯 Project Goal

The primary objective is to build a high-performance machine learning model that accurately identifies customers at high risk of churning (closing their accounts). By identifying these customers, the bank can take proactive retention measures, such as offering targeted promotions or personalized support.

---

## ✨ Key Features

This project demonstrates a full-cycle, professional data science process:

* **Model Benchmarking:** Systematically compared four different models (Logistic Regression, Random Forest, **XGBoost**, and **LightGBM**) to scientifically select the best-performing algorithm.
* **Advanced Hyperparameter Tuning:** Used `RandomizedSearchCV` to fine-tune the winning model, optimizing for the **F1-Score** to ensure high performance on the imbalanced dataset.
* **Sophisticated Imbalance Handling:** Implemented a `imblearn` pipeline combining `SMOTE` (to synthetically create new "churn" examples) and `scale_pos_weight` (to heavily penalize the model for missing a churner).
* **Model Interpretability:** Used **SHAP (SHapley Additive exPlanations)** to understand the "black box" model, identifying the key factors that drive a customer to churn.
* **Interactive Deployment:** The final, tuned pipeline is saved and deployed as a user-friendly Streamlit web application for real-time, on-demand predictions.

---

## 🛠️ Tech Stack

| Category | Technology |
| :--- | :--- |
| **Data Manipulation** | Pandas, NumPy |
| **Data Visualization** | Matplotlib, Seaborn |
| **ML Pipeline** | Scikit-learn (`Pipeline`, `ColumnTransformer`, `StandardScaler`) |
| **Imbalance Handling** | Imbalanced-learn (`SMOTE`, `ImbPipeline`) |
| **Model Training** | XGBoost, LightGBM, Scikit-learn |
| **Model Tuning** | `RandomizedSearchCV` |
| **Interpretability** | SHAP |
| **Web Application** | Streamlit |
| **Model Serialization** | Joblib |

---

## 📈 Project Workflow

1.  **Data Loading & EDA:** Analyzed the dataset to understand feature distributions and correlations with the target variable (`Churn`).
2.  **Feature Engineering:** Created new, high-impact features (e.g., `BalanceToSalaryRatio`, `ProductsPerTenure`, `IsSingleProduct`) to provide deeper business context.
3.  **Preprocessing:** Built a `ColumnTransformer` pipeline to scale numerical features and one-hot encode categorical features.
4.  **Model Benchmarking:** Evaluated four models on their default F1-Score. XGBoost was selected as the winner.
5.  **Hyperparameter Tuning:** Conducted a `RandomizedSearchCV` on the XGBoost pipeline to find the optimal set of parameters.
6.  **Model Interpretation:** Analyzed the final model with SHAP to confirm key churn drivers (e.g., `Age`, `NumOfProducts`, `IsActiveMember`).
7.  **Final Training & Serialization:** Trained the best pipeline on the full dataset and saved the final object as `churn_model_pipeline.pkl`.
8.  **Application Development:** Built `app.py`, a Streamlit app that loads the `.pkl` file and serves an interactive UI for predictions.

---

## 🚀 How to Run This Project

You can run this project on your local machine in two main steps.

### Prerequisites

* Python 3.7+
* Git

### 1. Clone & Install Dependencies

First, clone this repository to your local machine and install the required libraries from the `requirements.txt` file.

```bash
# 1. Clone the repository
git clone [https://github.com/trio-krittapas/Bank-Customer-Churn.git](https://github.com/trio-krittapas/Bank-Customer-Churn.git)
cd Bank-Customer-Churn

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\Activate.ps1

# 3. Install all required libraries
pip install -r requirements.txt