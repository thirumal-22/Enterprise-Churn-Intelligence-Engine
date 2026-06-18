import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def load_and_clean_data(filepath: str = "/Users/kummarithirumalaraju/Desktop/PROJECTS/Customer_churn/data/customer_churn.csv") -> pd.DataFrame:
    """
    Loads the customer churn dataset, cleans data types, 
    and handles missing structural anomalies.
    """
    # Load dataset
    df = pd.read_csv(filepath)
    
    # 1. Clean TotalCharges: convert empty strings/spaces to NaN, then fill with 0.0
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0.0)
    
    # 2. Drop unique identifier that won't help machine learning models
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
        
    return df

def split_dataset(df: pd.DataFrame, target_column: str = 'Churn', test_size: float = 0.2, random_state: int = 42):
    """
    Splits the dataframe into training and testing sets, isolating the target.
    """
    X = df.drop(columns=[target_column])
    y = df[target_column].apply(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Test path execution
    data_path = "/Users/kummarithirumalaraju/Desktop/PROJECTS/Customer_churn/data/customer_churn.csv" 
    
    cleaned_df = load_and_clean_data(data_path)
    
    X_train, X_test, y_train, y_test = split_dataset(cleaned_df)
    print("--- Data Split Metrics ---")
    print(f"Training Features Shape: {X_train.shape}")
    print(f"Testing Features Shape:  {X_test.shape}")
    print(f"Baseline Churn Rate in Train Set: {y_train.mean():.2%}")