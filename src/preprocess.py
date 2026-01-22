"""
Data preprocessing module for house price prediction.
Handles data loading, cleaning, feature engineering, and transformation.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


def load_data(filepath='data/home_prices.csv'):
    """
    Load the dataset from CSV file.
    
    Parameters:
    -----------
    filepath : str
        Path to the CSV file
        
    Returns:
    --------
    pd.DataFrame : Loaded dataset
    """
    df = pd.read_csv(filepath)
    print(f"Dataset loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def handle_missing_values(df):
    """
    Handle missing values in the dataset.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
        
    Returns:
    --------
    pd.DataFrame : Dataframe with handled missing values
    """
    print("\n--- Missing Values Analysis ---")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({'Missing_Count': missing, 'Percentage': missing_pct})
    print(missing_df[missing_df['Missing_Count'] > 0])
    
    # Fill numeric columns with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
            print(f"Filled {col} with median")
    
    # Fill categorical columns with mode
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0], inplace=True)
            print(f"Filled {col} with mode")
    
    return df


def feature_engineering(df):
    """
    Create new features from existing ones.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
        
    Returns:
    --------
    pd.DataFrame : Dataframe with engineered features
    """
    print("\n--- Feature Engineering ---")
    
    # Create age of house if year built is available
    if 'yr_built' in df.columns:
        current_year = pd.Timestamp.now().year
        df['house_age'] = current_year - df['yr_built']
        print("Created 'house_age' feature")
    
    # Create renovation flag
    if 'yr_renovated' in df.columns:
        df['is_renovated'] = (df['yr_renovated'] > 0).astype(int)
        df['years_since_renovation'] = df.apply(
            lambda x: pd.Timestamp.now().year - x['yr_renovated'] if x['yr_renovated'] > 0 else x.get('house_age', 0),
            axis=1
        )
        print("Created 'is_renovated' and 'years_since_renovation' features")
    
    # Create total sqft if living and lot available
    if 'sqft_living' in df.columns and 'sqft_lot' in df.columns:
        df['total_sqft'] = df['sqft_living'] + df['sqft_lot']
        df['living_lot_ratio'] = df['sqft_living'] / (df['sqft_lot'] + 1)  # Avoid division by zero
        print("Created 'total_sqft' and 'living_lot_ratio' features")
    
    # Create bedrooms per sqft
    if 'bedrooms' in df.columns and 'sqft_living' in df.columns:
        df['bedrooms_per_sqft'] = df['bedrooms'] / (df['sqft_living'] + 1)
        print("Created 'bedrooms_per_sqft' feature")
    
    # Create bathrooms to bedrooms ratio
    if 'bathrooms' in df.columns and 'bedrooms' in df.columns:
        df['bath_bed_ratio'] = df['bathrooms'] / (df['bedrooms'] + 1)
        print("Created 'bath_bed_ratio' feature")
    
    return df


def encode_categorical(df):
    """
    Encode categorical variables.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
        
    Returns:
    --------
    pd.DataFrame : Dataframe with encoded categorical variables
    """
    print("\n--- Encoding Categorical Variables ---")
    
    categorical_cols = df.select_dtypes(include=['object']).columns
    
    if len(categorical_cols) > 0:
        print(f"Found categorical columns: {list(categorical_cols)}")
        df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
        print(f"Applied one-hot encoding")
    else:
        print("No categorical columns found")
    
    return df


def remove_outliers(df, target='price', threshold=3):
    """
    Remove outliers using Z-score method.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    target : str
        Target variable column name
    threshold : float
        Z-score threshold for outlier detection
        
    Returns:
    --------
    pd.DataFrame : Dataframe with outliers removed
    """
    print(f"\n--- Removing Outliers (Z-score threshold: {threshold}) ---")
    
    if target in df.columns:
        z_scores = np.abs((df[target] - df[target].mean()) / df[target].std())
        df_clean = df[z_scores < threshold]
        removed = len(df) - len(df_clean)
        print(f"Removed {removed} outliers ({removed/len(df)*100:.2f}%)")
        return df_clean
    else:
        print(f"Target column '{target}' not found")
        return df


def prepare_features(df, target='price', drop_cols=None):
    """
    Prepare feature matrix X and target vector y.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    target : str
        Target variable column name
    drop_cols : list
        Additional columns to drop
        
    Returns:
    --------
    tuple : (X, y) feature matrix and target vector
    """
    print("\n--- Preparing Features ---")
    
    if drop_cols is None:
        drop_cols = []
    
    # Columns to drop (non-predictive)
    cols_to_drop = ['id', 'date'] + drop_cols
    cols_to_drop = [col for col in cols_to_drop if col in df.columns]
    
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in dataframe")
    
    # Separate features and target
    X = df.drop([target] + cols_to_drop, axis=1)
    y = df[target]
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Feature columns: {list(X.columns)}")
    
    return X, y


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split data into training and testing sets.
    
    Parameters:
    -----------
    X : pd.DataFrame or np.ndarray
        Feature matrix
    y : pd.Series or np.ndarray
        Target vector
    test_size : float
        Proportion of dataset for testing
    random_state : int
        Random seed for reproducibility
        
    Returns:
    --------
    tuple : (X_train, X_test, y_train, y_test)
    """
    print(f"\n--- Splitting Data (test_size={test_size}) ---")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Testing set: {X_test.shape[0]} samples")
    
    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    """
    Scale features using StandardScaler.
    
    Parameters:
    -----------
    X_train : pd.DataFrame or np.ndarray
        Training feature matrix
    X_test : pd.DataFrame or np.ndarray
        Testing feature matrix
        
    Returns:
    --------
    tuple : (X_train_scaled, X_test_scaled, scaler)
    """
    print("\n--- Scaling Features ---")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Features scaled using StandardScaler")
    
    return X_train_scaled, X_test_scaled, scaler


def preprocess_pipeline(filepath='data/home_prices.csv', target='price', 
                        remove_outlier=True, scale=False, test_size=0.2):
    """
    Complete preprocessing pipeline.
    
    Parameters:
    -----------
    filepath : str
        Path to the CSV file
    target : str
        Target variable column name
    remove_outlier : bool
        Whether to remove outliers
    scale : bool
        Whether to scale features
    test_size : float
        Proportion of dataset for testing
        
    Returns:
    --------
    dict : Dictionary containing processed data and objects
    """
    print("=" * 60)
    print("STARTING PREPROCESSING PIPELINE")
    print("=" * 60)
    
    # Load data
    df = load_data(filepath)
    
    # Handle missing values
    df = handle_missing_values(df)
    
    # Feature engineering
    df = feature_engineering(df)
    
    # Encode categorical variables
    df = encode_categorical(df)
    
    # Remove outliers
    if remove_outlier:
        df = remove_outliers(df, target=target)
    
    # Prepare features
    X, y = prepare_features(df, target=target)
    
    # Split data
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=test_size)
    
    # Scale features
    scaler = None
    if scale:
        X_train, X_test, scaler = scale_features(X_train, X_test)
    
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 60)
    
    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'feature_names': list(X.columns) if hasattr(X, 'columns') else None,
        'scaler': scaler,
        'original_df': df
    }


if __name__ == "__main__":
    # Example usage
    result = preprocess_pipeline(
        filepath='data/home_prices.csv',
        target='price',
        remove_outlier=True,
        scale=False,
        test_size=0.2
    )
    
    print("\nPreprocessing completed!")
    print(f"Training samples: {result['X_train'].shape[0]}")
    print(f"Testing samples: {result['X_test'].shape[0]}")
    print(f"Number of features: {result['X_train'].shape[1]}")
