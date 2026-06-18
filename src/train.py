import os
import joblib
import pandas as pd
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.pipeline import Pipeline

# Import from your existing project scripts
from data_cleaning import load_and_clean_data, split_dataset
from preprocessing import build_preprocessing_pipeline

def train_and_evaluate():
    """
    Executes the end-to-end model training workflow:
    1. Loads and cleans raw data.
    2. Splits data using stratified sampling to handle imbalance.
    3. Builds the preprocessing transformations.
    4. Evaluates a model arena (Logistic Regression, Random Forest, XGBoost).
    5. Bundles the preprocessor and winning model into a single pipeline artifact.
    """
    # 1. Load and Split Data
    print("🚀 Step 1: Loading and splitting dataset...")
    data_path = "data/customer_churn.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Missing base data file: {data_path}. Ensure it is in the root directory.")
        
    df = load_and_clean_data(data_path)
    X_train, X_test, y_train, y_test = split_dataset(df)
    
    # 2. Build Preprocessing Architecture
    print("⚙️ Step 2: Extracting feature configurations and preprocessing schema...")
    preprocessor = build_preprocessing_pipeline(X_train)
    
    # Transform data locally just for the evaluation arena phase
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)
    
    # 3. Define Candidate Models 
    # Class weights and scale_pos_weight handle the ~73/26 target label imbalance
    models = {
        "Logistic Regression": LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(class_weight='balanced', n_estimators=150, random_state=42),
        "XGBoost": XGBClassifier(scale_pos_weight=2.7, eval_metric='logloss', random_state=42)
    }
    
    best_roc_auc = 0
    best_model = None
    best_model_name = ""
    
    print("\n--- ⚔️ Starting Model Training Arena ⚔️ ---")
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_transformed, y_train)
        
        # Calculate evaluation predictions and probabilities
        preds = model.predict(X_test_transformed)
        probs = model.predict_proba(X_test_transformed)[:, 1]
        
        # Calculate key metrics
        roc_auc = roc_auc_score(y_test, probs)
        print(f"Results for {name}:")
        print(f"  ROC-AUC Score: {roc_auc:.4f}")
        print(classification_report(y_test, preds, target_names=["Retained (0)", "Churned (1)"]))
        
        # Dynamically track the highest performing model architecture
        if roc_auc > best_roc_auc:
            best_roc_auc = roc_auc
            best_model = model
            best_model_name = name

    print("\n" + "="*50)
    print(f"🏆 WINNING MODEL: {best_model_name}")
    print(f"🥇 BEST ROC-AUC:  {best_roc_auc:.4f}")
    print("="*50 + "\n")
    
    # 4. Package Preprocessor & Model Into One Single Pipeline Object
    print("📦 Step 4: Packaging preprocessor and model into a unified production pipeline...")
    production_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', best_model)
    ])
    
    # Create models export folder directory if missing
    os.makedirs('models', exist_ok=True)
    
    # 5. Export Compiled Pipeline File
    output_artifact_path = 'models/production_pipeline.pkl'
    joblib.dump(production_pipeline, output_artifact_path)
    print(f"✅ Success! Unified production pipeline exported to: '{output_artifact_path}'")

if __name__ == "__main__":
    train_and_evaluate()