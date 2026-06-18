import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

def build_preprocessing_pipeline(X_train: pd.DataFrame) -> ColumnTransformer:
    """
    Creates and configures a ColumnTransformer pipeline separating
    numerical scaling and categorical encoding strategies.
    """
    # 1. Classify features by data types
    # SeniorCitizen is already 0/1, so we treat it as numeric or pass-through
    numerical_features = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']
    
    # Extract all remaining string/object columns dynamically
    categorical_features = [col for col in X_train.columns if col not in numerical_features]
    
    # 2. Define sub-pipelines
    num_pipeline = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])
    
    cat_pipeline = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first'))
    ])
    
    # 3. Combine pipelines into a unified preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, numerical_features),
            ('cat', cat_pipeline, categorical_features)
        ],
        remainder='drop'  # Safeguard to drop unmapped columns like IDs if missed
    )
    
    return preprocessor

if __name__ == "__main__":
    from data_cleaning import load_and_clean_data, split_dataset
    
    # Pipeline Verification Run
    df = load_and_clean_data("data/customer_churn.csv")
    X_train, X_test, y_train, y_test = split_dataset(df)
    
    preprocessor = build_preprocessing_pipeline(X_train)
    
    # Fit on training data and transform
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    print("--- Preprocessing Transformation Complete ---")
    print(f"Original Training Shape:   {X_train.shape}")
    print(f"Transformed Vector Shape:  {X_train_processed.shape}")
    print(f"Note: Category count increased due to One-Hot Encoding.")
