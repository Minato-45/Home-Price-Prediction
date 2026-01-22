"""
Batch Prediction Script

This script performs batch predictions on a CSV file containing house data.

Usage:
    python batch_predict.py input.csv output.csv
    
Or run interactively:
    python batch_predict.py
"""

import sys
import os
import pandas as pd
import argparse

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.predict import load_model, predict_batch, load_feature_names


def main():
    parser = argparse.ArgumentParser(description='Batch House Price Predictions')
    parser.add_argument('input_file', nargs='?', help='Input CSV file with house data')
    parser.add_argument('output_file', nargs='?', help='Output CSV file for predictions')
    parser.add_argument('--model', default='model/xgb_model.pkl', help='Path to trained model')
    
    args = parser.parse_args()
    
    # Interactive mode if no arguments
    if not args.input_file:
        print("=" * 70)
        print("BATCH HOUSE PRICE PREDICTION")
        print("=" * 70)
        print()
        args.input_file = input("Enter input CSV file path: ")
        args.output_file = input("Enter output CSV file path (press Enter for default): ")
        if not args.output_file:
            args.output_file = args.input_file.replace('.csv', '_predictions.csv')
    
    try:
        # Load model and feature names
        print(f"\nLoading model from: {args.model}")
        model = load_model(args.model)
        feature_names = load_feature_names('model/feature_names.json')
        
        # Load input data
        print(f"Loading data from: {args.input_file}")
        df = pd.read_csv(args.input_file)
        print(f"Loaded {len(df)} records")
        
        # Make predictions
        print("\nMaking predictions...")
        predictions = predict_batch(model, df, feature_names)
        
        # Add predictions to dataframe
        df['predicted_price'] = predictions
        
        # Save results
        df.to_csv(args.output_file, index=False)
        print(f"\n✓ Predictions saved to: {args.output_file}")
        
        # Display summary
        print("\n" + "=" * 70)
        print("PREDICTION SUMMARY")
        print("=" * 70)
        print(f"Total predictions: {len(predictions)}")
        print(f"Mean price: ${predictions.mean():,.2f}")
        print(f"Min price: ${predictions.min():,.2f}")
        print(f"Max price: ${predictions.max():,.2f}")
        print(f"Std dev: ${predictions.std():,.2f}")
        
        # Show first few predictions
        print("\nFirst 5 predictions:")
        print(df[['predicted_price']].head().to_string())
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: File not found - {e}")
        print("\nMake sure:")
        print("  1. The input file exists")
        print("  2. The model has been trained (run: python run_example.py)")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
