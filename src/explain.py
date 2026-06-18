import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from data_cleaning import load_and_clean_data, split_dataset

def generate_explanations():
    # 1. Load Data and Artifacts
    print("Loading test dataset and production artifacts...")
    df = load_and_clean_data("data/customer_churn.csv")
    X_train, X_test, y_train, y_test = split_dataset(df)
    
    preprocessor = joblib.load('models/preprocessor.pkl')
    model = joblib.load('models/best_model.pkl')
    
    # 2. Transform the data to get column names
    X_test_transformed = preprocessor.transform(X_test)
    
    # Extract feature names dynamically from OneHotEncoder inside the preprocessor
    # to make sure the SHAP output labels match the business values (e.g. 'Contract_One year')
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']
    cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
    cat_cols = list(cat_encoder.get_feature_names_out())
    all_features = num_cols + cat_cols
    
    # Convert transformed matrix to DataFrame for labeling
    X_test_df = pd.DataFrame(X_test_transformed, columns=all_features)
    
    # 3. Initialize SHAP Explainer
    print("Calculating SHAP values...")
    # TreeExplainer is used for XGBoost/RandomForest; KernelExplainer is used for Logistic Regression
    if "XGB" in type(model).__name__ or "RandomForest" in type(model).__name__:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test_df)
    else:
        # Fallback to linear or sample explainer
        explainer = shap.LinearExplainer(model, X_test_df)
        shap_values = explainer.shap_values(X_test_df)
        
    # 4. Generate and Save Summary Plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test_df, show=False)
    plt.title("Global Feature Importance Drivers of Churn", fontsize=14, pad=20)
    plt.tight_layout()
    
    # Save the plot image so it can be viewed or placed in reports
    plot_path = 'models/shap_summary_plot.png'
    plt.savefig(plot_path, bbox_inches='tight', dpi=150)
    print(f"Global SHAP summary chart generated and saved to '{plot_path}'.")
    
    return explainer, shap_values, X_test_df

if __name__ == "__main__":
    generate_explanations()