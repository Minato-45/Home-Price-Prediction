"""
Example Script: Train and Evaluate XGBoost House Price Model

This script demonstrates the complete workflow:
1. Load and preprocess data
2. Train XGBoost model
3. Evaluate performance
4. Make sample predictions
"""

import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from preprocess import preprocess_pipeline
from train import complete_training_pipeline
from predict import load_model, predict_single, create_example_input


def main():
    print("=" * 70)
    print("XGBOOST HOUSE PRICE PREDICTION - EXAMPLE WORKFLOW")
    print("=" * 70)
    
    # Step 1: Preprocess data
    print("\n[1/4] Preprocessing data...")
    data = preprocess_pipeline(
        filepath='data/home_prices.csv',
        target='price',
        remove_outlier=True,
        scale=False,
        test_size=0.2
    )
    
    # Step 2: Train model
    print("\n[2/4] Training XGBoost model...")
    results = complete_training_pipeline(
        data['X_train'], data['y_train'],
        data['X_test'], data['y_test'],
        feature_names=data['feature_names'],
        tune_hyperparams=False,  # Set to True for hyperparameter tuning
        save_outputs=True
    )
    
    # Step 3: Display results
    print("\n[3/4] Model Performance Summary:")
    print("-" * 70)
    metrics = results['metrics']
    print(f"Test RMSE: ${metrics['test_rmse']:,.2f}")
    print(f"Test MAE:  ${metrics['test_mae']:,.2f}")
    print(f"Test R²:   {metrics['test_r2']:.4f}")
    print(f"Train R²:  {metrics['train_r2']:.4f}")
    
    # Check for overfitting
    if metrics['train_r2'] - metrics['test_r2'] > 0.1:
        print("\n⚠️  Warning: Model may be overfitting")
    else:
        print("\n✓ Model generalizes well!")
    
    # Step 4: Make example predictions
    print("\n[4/4] Making sample predictions...")
    print("-" * 70)
    
    model = results['model']
    feature_names = data['feature_names']
    
    # Example 1: Small house
    small_house = {
        'bedrooms': 2,
        'bathrooms': 1,
        'sqft_living': 1200,
        'sqft_lot': 4000,
        'floors': 1,
        'waterfront': 0,
        'view': 0,
        'condition': 3,
        'grade': 6,
        'sqft_above': 1200,
        'sqft_basement': 0,
        'yr_built': 1960,
        'yr_renovated': 0,
        'lat': 47.5,
        'long': -122.3,
        'sqft_living15': 1400,
        'sqft_lot15': 4500
    }
    
    # Example 2: Large luxury house
    luxury_house = {
        'bedrooms': 5,
        'bathrooms': 4,
        'sqft_living': 4500,
        'sqft_lot': 10000,
        'floors': 2,
        'waterfront': 1,
        'view': 4,
        'condition': 5,
        'grade': 11,
        'sqft_above': 3500,
        'sqft_basement': 1000,
        'yr_built': 2010,
        'yr_renovated': 0,
        'lat': 47.6,
        'long': -122.2,
        'sqft_living15': 4000,
        'sqft_lot15': 9500
    }
    
    print("\nExample 1: Small House")
    print("  Features: 2 bed, 1 bath, 1200 sqft, built 1960")
    small_pred = predict_single(model, small_house, feature_names)
    
    print("\nExample 2: Luxury House")
    print("  Features: 5 bed, 4 bath, 4500 sqft, waterfront, grade 11")
    luxury_pred = predict_single(model, luxury_house, feature_names)
    
    print("\n" + "=" * 70)
    print("WORKFLOW COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print("\nGenerated Files:")
    print("  ✓ model/xgb_model.pkl - Trained model")
    print("  ✓ model/metrics.json - Performance metrics")
    print("  ✓ model/feature_importance.png - Feature importance plot")
    print("  ✓ model/predictions.png - Actual vs predicted plot")
    print("  ✓ model/residuals.png - Residual analysis")
    
    print("\nNext Steps:")
    print("  1. Check model/ directory for visualizations")
    print("  2. Use src/predict.py for interactive predictions")
    print("  3. Open main_workflow.ipynb for detailed analysis")
    print("  4. Try tune_hyperparams=True for better performance")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure you're in the project root directory and data/home_prices.csv exists")
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()
