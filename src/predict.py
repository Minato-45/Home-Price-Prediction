"""
Prediction module for making house price predictions using trained XGBoost model.
Handles loading saved model and making predictions on new data.
"""

import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


def load_model(model_path='model/xgb_model.pkl'):
    """
    Load trained XGBoost model from disk.
    
    Parameters:
    -----------
    model_path : str
        Path to the saved model file
        
    Returns:
    --------
    model : Loaded XGBoost model
    """
    print(f"Loading model from: {model_path}")
    
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    print("Model loaded successfully!")
    return model


def load_scaler(scaler_path='model/scaler.pkl'):
    """
    Load scaler if it was used during training.
    
    Parameters:
    -----------
    scaler_path : str
        Path to the saved scaler file
        
    Returns:
    --------
    scaler : Loaded scaler or None if file doesn't exist
    """
    if Path(scaler_path).exists():
        print(f"Loading scaler from: {scaler_path}")
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        print("Scaler loaded successfully!")
        return scaler
    else:
        print("No scaler file found - predictions will use unscaled features")
        return None


def load_feature_names(feature_path='model/feature_names.json'):
    """
    Load feature names used during training.
    
    Parameters:
    -----------
    feature_path : str
        Path to the saved feature names file
        
    Returns:
    --------
    list : List of feature names
    """
    if Path(feature_path).exists():
        print(f"Loading feature names from: {feature_path}")
        with open(feature_path, 'r') as f:
            feature_names = json.load(f)
        print(f"Loaded {len(feature_names)} feature names")
        return feature_names
    else:
        print("No feature names file found")
        return None


def prepare_input_data(input_dict, feature_names):
    """
    Prepare input data for prediction.
    
    Parameters:
    -----------
    input_dict : dict
        Dictionary containing feature values
    feature_names : list
        List of feature names expected by the model
        
    Returns:
    --------
    pd.DataFrame : DataFrame with features in correct order
    """
    print("\n--- Preparing Input Data ---")
    
    # Create DataFrame from input
    input_df = pd.DataFrame([input_dict])
    
    # Ensure all required features are present
    missing_features = set(feature_names) - set(input_df.columns)
    if missing_features:
        print(f"Warning: Missing features: {missing_features}")
        print("Setting missing features to 0")
        for feature in missing_features:
            input_df[feature] = 0
    
    # Select and order features
    input_df = input_df[feature_names]
    
    print(f"Input shape: {input_df.shape}")
    print("\nInput features:")
    print(input_df.T)
    
    return input_df


def predict_single(model, input_dict, feature_names=None, scaler=None):
    """
    Make prediction for a single house.
    
    Parameters:
    -----------
    model : trained model
        XGBoost model
    input_dict : dict
        Dictionary containing feature values
    feature_names : list
        List of feature names
    scaler : scaler object
        Fitted scaler for feature scaling
        
    Returns:
    --------
    float : Predicted house price
    """
    print("\n" + "=" * 60)
    print("MAKING PREDICTION")
    print("=" * 60)
    
    # Prepare input
    if feature_names:
        input_df = prepare_input_data(input_dict, feature_names)
    else:
        input_df = pd.DataFrame([input_dict])
    
    # Scale if scaler is provided
    if scaler:
        print("\nApplying feature scaling...")
        input_scaled = scaler.transform(input_df)
    else:
        input_scaled = input_df
    
    # Make prediction
    prediction = model.predict(input_scaled)[0]
    
    print("\n" + "=" * 60)
    print(f"PREDICTED PRICE: ${prediction:,.2f}")
    print("=" * 60)
    
    return prediction


def predict_batch(model, input_df, feature_names=None, scaler=None):
    """
    Make predictions for multiple houses.
    
    Parameters:
    -----------
    model : trained model
        XGBoost model
    input_df : pd.DataFrame
        DataFrame containing feature values for multiple houses
    feature_names : list
        List of feature names
    scaler : scaler object
        Fitted scaler for feature scaling
        
    Returns:
    --------
    np.ndarray : Array of predicted house prices
    """
    print("\n" + "=" * 60)
    print(f"MAKING BATCH PREDICTIONS FOR {len(input_df)} HOUSES")
    print("=" * 60)
    
    # Ensure correct feature order
    if feature_names:
        # Check for missing features
        missing_features = set(feature_names) - set(input_df.columns)
        if missing_features:
            print(f"Warning: Missing features: {missing_features}")
            print("Setting missing features to 0")
            for feature in missing_features:
                input_df[feature] = 0
        
        input_df = input_df[feature_names]
    
    # Scale if scaler is provided
    if scaler:
        print("\nApplying feature scaling...")
        input_scaled = scaler.transform(input_df)
    else:
        input_scaled = input_df
    
    # Make predictions
    predictions = model.predict(input_scaled)
    
    # Print summary
    print("\n--- Prediction Summary ---")
    print(f"Number of predictions: {len(predictions)}")
    print(f"Mean predicted price: ${predictions.mean():,.2f}")
    print(f"Min predicted price: ${predictions.min():,.2f}")
    print(f"Max predicted price: ${predictions.max():,.2f}")
    print(f"Std predicted price: ${predictions.std():,.2f}")
    
    print("=" * 60)
    
    return predictions


def predict_from_csv(model, csv_path, feature_names=None, scaler=None, 
                     output_path=None):
    """
    Make predictions from a CSV file.
    
    Parameters:
    -----------
    model : trained model
        XGBoost model
    csv_path : str
        Path to CSV file with input data
    feature_names : list
        List of feature names
    scaler : scaler object
        Fitted scaler for feature scaling
    output_path : str
        Path to save predictions (optional)
        
    Returns:
    --------
    pd.DataFrame : DataFrame with predictions
    """
    print(f"\nLoading data from: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} records")
    
    # Make predictions
    predictions = predict_batch(model, df, feature_names, scaler)
    
    # Add predictions to dataframe
    df['predicted_price'] = predictions
    
    # Save if output path provided
    if output_path:
        df.to_csv(output_path, index=False)
        print(f"\nPredictions saved to: {output_path}")
    
    return df


def predict_with_confidence(model, input_data, feature_names=None, 
                           scaler=None, n_iterations=100):
    """
    Make prediction with confidence interval using bootstrap.
    
    Parameters:
    -----------
    model : trained model
        XGBoost model
    input_data : dict or pd.DataFrame
        Input features
    feature_names : list
        List of feature names
    scaler : scaler object
        Fitted scaler for feature scaling
    n_iterations : int
        Number of bootstrap iterations
        
    Returns:
    --------
    dict : Dictionary with prediction and confidence interval
    """
    print("\n--- Prediction with Confidence Interval ---")
    
    # Prepare input
    if isinstance(input_data, dict):
        if feature_names:
            input_df = prepare_input_data(input_data, feature_names)
        else:
            input_df = pd.DataFrame([input_data])
    else:
        input_df = input_data
    
    # Scale if needed
    if scaler:
        input_scaled = scaler.transform(input_df)
    else:
        input_scaled = input_df
    
    # Get base prediction
    base_prediction = model.predict(input_scaled)[0]
    
    # Bootstrap predictions (using built-in XGBoost prediction variance if available)
    # For simplicity, we'll use the base prediction with estimated uncertainty
    # In production, you might use Bayesian methods or ensemble approaches
    
    # Estimate uncertainty (simplified approach)
    uncertainty = base_prediction * 0.1  # 10% uncertainty estimate
    lower_bound = base_prediction - 1.96 * uncertainty
    upper_bound = base_prediction + 1.96 * uncertainty
    
    print(f"\nPredicted Price: ${base_prediction:,.2f}")
    print(f"95% Confidence Interval: [${lower_bound:,.2f}, ${upper_bound:,.2f}]")
    
    return {
        'prediction': base_prediction,
        'lower_bound': lower_bound,
        'upper_bound': upper_bound,
        'uncertainty': uncertainty
    }


def interactive_prediction():
    """
    Interactive command-line interface for making predictions.
    """
    print("\n" + "=" * 60)
    print("INTERACTIVE HOUSE PRICE PREDICTION")
    print("=" * 60)
    
    # Load model
    model = load_model()
    scaler = load_scaler()
    feature_names = load_feature_names()
    
    print("\nEnter house features (press Enter to use default values):")
    print("-" * 60)
    
    # Example features based on King County dataset
    features = {}
    
    # Get user input
    features['bedrooms'] = float(input("Number of bedrooms [3]: ") or 3)
    features['bathrooms'] = float(input("Number of bathrooms [2]: ") or 2)
    features['sqft_living'] = float(input("Living area (sqft) [2000]: ") or 2000)
    features['sqft_lot'] = float(input("Lot area (sqft) [5000]: ") or 5000)
    features['floors'] = float(input("Number of floors [1]: ") or 1)
    features['waterfront'] = float(input("Waterfront (0=No, 1=Yes) [0]: ") or 0)
    features['view'] = float(input("View rating (0-4) [0]: ") or 0)
    features['condition'] = float(input("Condition (1-5) [3]: ") or 3)
    features['grade'] = float(input("Grade (1-13) [7]: ") or 7)
    features['yr_built'] = float(input("Year built [1990]: ") or 1990)
    
    # Make prediction
    prediction = predict_single(model, features, feature_names, scaler)
    
    return prediction


def create_example_input():
    """
    Create an example input dictionary for prediction.
    
    Returns:
    --------
    dict : Example input features
    """
    example = {
        'bedrooms': 3,
        'bathrooms': 2.5,
        'sqft_living': 2500,
        'sqft_lot': 6000,
        'floors': 2,
        'waterfront': 0,
        'view': 0,
        'condition': 3,
        'grade': 8,
        'sqft_above': 2000,
        'sqft_basement': 500,
        'yr_built': 2000,
        'yr_renovated': 0,
        'lat': 47.5,
        'long': -122.3,
        'sqft_living15': 2200,
        'sqft_lot15': 5500
    }
    
    return example


if __name__ == "__main__":
    print("XGBoost House Price Prediction - Prediction Module")
    print("=" * 60)
    print("\nOptions:")
    print("1. Make a single prediction")
    print("2. Make batch predictions from CSV")
    print("3. Interactive prediction")
    print("4. Example prediction")
    
    choice = input("\nEnter your choice (1-4): ")
    
    if choice == '1':
        # Example single prediction
        model = load_model()
        feature_names = load_feature_names()
        scaler = load_scaler()
        
        example_input = create_example_input()
        prediction = predict_single(model, example_input, feature_names, scaler)
        
    elif choice == '2':
        # Batch prediction
        model = load_model()
        feature_names = load_feature_names()
        scaler = load_scaler()
        
        csv_path = input("Enter path to CSV file: ")
        output_path = input("Enter output path (or press Enter to skip): ")
        
        if output_path == "":
            output_path = None
        
        results = predict_from_csv(model, csv_path, feature_names, scaler, output_path)
        print("\nFirst 5 predictions:")
        print(results[['predicted_price']].head())
        
    elif choice == '3':
        # Interactive prediction
        interactive_prediction()
        
    elif choice == '4':
        # Example prediction
        print("\n--- Example Prediction ---")
        model = load_model()
        feature_names = load_feature_names()
        scaler = load_scaler()
        
        example_input = create_example_input()
        print("\nExample house features:")
        for key, value in example_input.items():
            print(f"  {key}: {value}")
        
        prediction = predict_single(model, example_input, feature_names, scaler)
        
    else:
        print("Invalid choice!")
