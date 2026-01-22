"""
Training module for XGBoost house price prediction model.
Handles model training, hyperparameter tuning, evaluation, and saving.
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import GridSearchCV, cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


def train_xgboost_model(X_train, y_train, params=None):
    """
    Train an XGBoost regression model.
    
    Parameters:
    -----------
    X_train : array-like
        Training features
    y_train : array-like
        Training target
    params : dict
        XGBoost parameters
        
    Returns:
    --------
    xgb.XGBRegressor : Trained model
    """
    print("\n--- Training XGBoost Model ---")
    
    if params is None:
        params = {
            'objective': 'reg:squarederror',
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42
        }
    
    print(f"Model parameters: {params}")
    
    model = xgb.XGBRegressor(**params)
    model.fit(X_train, y_train)
    
    print("Model training completed!")
    
    return model


def hyperparameter_tuning(X_train, y_train, cv=5):
    """
    Perform hyperparameter tuning using GridSearchCV.
    
    Parameters:
    -----------
    X_train : array-like
        Training features
    y_train : array-like
        Training target
    cv : int
        Number of cross-validation folds
        
    Returns:
    --------
    xgb.XGBRegressor : Best model from grid search
    """
    print("\n--- Hyperparameter Tuning with GridSearchCV ---")
    print(f"Cross-validation folds: {cv}")
    
    param_grid = {
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2],
        'n_estimators': [100, 200, 300],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0]
    }
    
    xgb_model = xgb.XGBRegressor(
        objective='reg:squarederror',
        random_state=42
    )
    
    grid_search = GridSearchCV(
        estimator=xgb_model,
        param_grid=param_grid,
        cv=cv,
        scoring='neg_mean_squared_error',
        verbose=1,
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"\nBest parameters: {grid_search.best_params_}")
    print(f"Best cross-validation score (neg MSE): {grid_search.best_score_:.2f}")
    
    return grid_search.best_estimator_


def evaluate_model(model, X_train, y_train, X_test, y_test):
    """
    Evaluate model performance on training and testing sets.
    
    Parameters:
    -----------
    model : trained model
        XGBoost model
    X_train : array-like
        Training features
    y_train : array-like
        Training target
    X_test : array-like
        Testing features
    y_test : array-like
        Testing target
        
    Returns:
    --------
    dict : Dictionary containing evaluation metrics
    """
    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    
    # Training predictions
    y_train_pred = model.predict(X_train)
    
    # Testing predictions
    y_test_pred = model.predict(X_test)
    
    # Calculate metrics for training set
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    train_mae = mean_absolute_error(y_train, y_train_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    
    # Calculate metrics for testing set
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    # Print results
    print("\nTraining Set Performance:")
    print(f"  RMSE: ${train_rmse:,.2f}")
    print(f"  MAE:  ${train_mae:,.2f}")
    print(f"  R² Score: {train_r2:.4f}")
    
    print("\nTesting Set Performance:")
    print(f"  RMSE: ${test_rmse:,.2f}")
    print(f"  MAE:  ${test_mae:,.2f}")
    print(f"  R² Score: {test_r2:.4f}")
    
    # Check for overfitting
    print("\nOverfitting Analysis:")
    rmse_diff = train_rmse - test_rmse
    r2_diff = train_r2 - test_r2
    print(f"  RMSE difference (train - test): ${rmse_diff:,.2f}")
    print(f"  R² difference (train - test): {r2_diff:.4f}")
    
    if r2_diff > 0.1:
        print("  ⚠️  Warning: Model may be overfitting (R² difference > 0.1)")
    else:
        print("  ✓ Model generalization looks good")
    
    print("=" * 60)
    
    return {
        'train_rmse': train_rmse,
        'train_mae': train_mae,
        'train_r2': train_r2,
        'test_rmse': test_rmse,
        'test_mae': test_mae,
        'test_r2': test_r2,
        'y_test_pred': y_test_pred,
        'y_train_pred': y_train_pred
    }


def plot_feature_importance(model, feature_names, top_n=15, save_path=None):
    """
    Plot feature importance from XGBoost model.
    
    Parameters:
    -----------
    model : trained XGBoost model
        XGBoost model
    feature_names : list
        List of feature names
    top_n : int
        Number of top features to display
    save_path : str
        Path to save the plot
    """
    print("\n--- Feature Importance Analysis ---")
    
    # Get feature importance
    importance = model.feature_importances_
    
    # Create dataframe
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    }).sort_values(by='Importance', ascending=False)
    
    # Display top features
    print(f"\nTop {top_n} Most Important Features:")
    print(feature_importance_df.head(top_n).to_string(index=False))
    
    # Plot
    plt.figure(figsize=(10, 8))
    sns.barplot(
        data=feature_importance_df.head(top_n),
        x='Importance',
        y='Feature',
        palette='viridis'
    )
    plt.title(f'Top {top_n} Feature Importance - XGBoost Model', fontsize=14, fontweight='bold')
    plt.xlabel('Importance Score', fontsize=12)
    plt.ylabel('Features', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    plt.show()
    
    return feature_importance_df


def plot_predictions(y_test, y_pred, save_path=None):
    """
    Plot actual vs predicted values.
    
    Parameters:
    -----------
    y_test : array-like
        Actual target values
    y_pred : array-like
        Predicted target values
    save_path : str
        Path to save the plot
    """
    plt.figure(figsize=(10, 6))
    
    plt.scatter(y_test, y_pred, alpha=0.5, edgecolors='k', linewidth=0.5)
    
    # Perfect prediction line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    plt.xlabel('Actual Price ($)', fontsize=12)
    plt.ylabel('Predicted Price ($)', fontsize=12)
    plt.title('Actual vs Predicted House Prices', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    plt.show()


def plot_residuals(y_test, y_pred, save_path=None):
    """
    Plot residuals distribution.
    
    Parameters:
    -----------
    y_test : array-like
        Actual target values
    y_pred : array-like
        Predicted target values
    save_path : str
        Path to save the plot
    """
    residuals = y_test - y_pred
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Residual plot
    axes[0].scatter(y_pred, residuals, alpha=0.5, edgecolors='k', linewidth=0.5)
    axes[0].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[0].set_xlabel('Predicted Price ($)', fontsize=12)
    axes[0].set_ylabel('Residuals ($)', fontsize=12)
    axes[0].set_title('Residual Plot', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # Residual distribution
    axes[1].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Residuals ($)', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Residuals Distribution', fontsize=14, fontweight='bold')
    axes[1].axvline(x=0, color='r', linestyle='--', lw=2)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    plt.show()


def save_model(model, filepath='model/xgb_model.pkl'):
    """
    Save trained model to disk.
    
    Parameters:
    -----------
    model : trained model
        XGBoost model
    filepath : str
        Path to save the model
    """
    print(f"\n--- Saving Model ---")
    
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"Model saved successfully to: {filepath}")


def save_metrics(metrics, filepath='model/metrics.json'):
    """
    Save evaluation metrics to JSON file.
    
    Parameters:
    -----------
    metrics : dict
        Dictionary containing metrics
    filepath : str
        Path to save the metrics
    """
    print(f"\n--- Saving Metrics ---")
    
    # Remove non-serializable items
    metrics_to_save = {
        k: v for k, v in metrics.items() 
        if not isinstance(v, (np.ndarray, pd.Series))
    }
    
    # Add timestamp
    metrics_to_save['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    with open(filepath, 'w') as f:
        json.dump(metrics_to_save, f, indent=4)
    
    print(f"Metrics saved successfully to: {filepath}")


def cross_validate_model(model, X, y, cv=5):
    """
    Perform cross-validation on the model.
    
    Parameters:
    -----------
    model : XGBoost model
        Model to evaluate
    X : array-like
        Feature matrix
    y : array-like
        Target vector
    cv : int
        Number of cross-validation folds
        
    Returns:
    --------
    dict : Cross-validation results
    """
    print(f"\n--- Cross-Validation ({cv} folds) ---")
    
    # Negative MSE scores
    cv_scores = cross_val_score(
        model, X, y, 
        cv=cv, 
        scoring='neg_mean_squared_error',
        n_jobs=-1
    )
    
    # Convert to RMSE
    cv_rmse_scores = np.sqrt(-cv_scores)
    
    print(f"Cross-validation RMSE scores: {cv_rmse_scores}")
    print(f"Mean RMSE: ${cv_rmse_scores.mean():,.2f}")
    print(f"Std RMSE: ${cv_rmse_scores.std():,.2f}")
    
    return {
        'cv_rmse_scores': cv_rmse_scores,
        'mean_cv_rmse': cv_rmse_scores.mean(),
        'std_cv_rmse': cv_rmse_scores.std()
    }


def complete_training_pipeline(X_train, y_train, X_test, y_test, 
                               feature_names=None, tune_hyperparams=False,
                               save_outputs=True):
    """
    Complete training pipeline including training, evaluation, and visualization.
    
    Parameters:
    -----------
    X_train, y_train : array-like
        Training data
    X_test, y_test : array-like
        Testing data
    feature_names : list
        List of feature names
    tune_hyperparams : bool
        Whether to perform hyperparameter tuning
    save_outputs : bool
        Whether to save model and metrics
        
    Returns:
    --------
    dict : Dictionary containing model and results
    """
    print("=" * 60)
    print("STARTING TRAINING PIPELINE")
    print("=" * 60)
    
    # Train model
    if tune_hyperparams:
        model = hyperparameter_tuning(X_train, y_train)
    else:
        model = train_xgboost_model(X_train, y_train)
    
    # Evaluate model
    metrics = evaluate_model(model, X_train, y_train, X_test, y_test)
    
    # Cross-validation
    X_full = np.vstack([X_train, X_test])
    y_full = np.concatenate([y_train, y_test])
    cv_results = cross_validate_model(model, X_full, y_full)
    
    # Visualizations
    if feature_names:
        feature_importance_df = plot_feature_importance(
            model, feature_names, 
            save_path='model/feature_importance.png' if save_outputs else None
        )
    
    plot_predictions(
        y_test, metrics['y_test_pred'],
        save_path='model/predictions.png' if save_outputs else None
    )
    
    plot_residuals(
        y_test, metrics['y_test_pred'],
        save_path='model/residuals.png' if save_outputs else None
    )
    
    # Save outputs
    if save_outputs:
        save_model(model)
        metrics_combined = {**metrics, **cv_results}
        save_metrics(metrics_combined)
    
    print("\n" + "=" * 60)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)
    
    return {
        'model': model,
        'metrics': metrics,
        'cv_results': cv_results,
        'feature_importance': feature_importance_df if feature_names else None
    }


if __name__ == "__main__":
    # Example usage with dummy data
    print("This module should be imported and used with preprocessed data")
    print("Example:")
    print("  from preprocess import preprocess_pipeline")
    print("  from train import complete_training_pipeline")
    print("")
    print("  data = preprocess_pipeline('data/home_prices.csv')")
    print("  results = complete_training_pipeline(")
    print("      data['X_train'], data['y_train'],")
    print("      data['X_test'], data['y_test'],")
    print("      feature_names=data['feature_names']")
    print("  )")
