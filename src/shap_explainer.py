"""
SHAP (SHapley Additive exPlanations) Integration for Model Explainability

This module adds advanced explainability to the XGBoost model using SHAP values.
Install SHAP: pip install shap

Usage:
    from shap_explainer import explain_prediction, plot_shap_summary
    
    explain_prediction(model, X_test, feature_names, sample_idx=0)
    plot_shap_summary(model, X_test, feature_names)
"""

try:
    import shap  # type: ignore
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("SHAP not installed. Install with: pip install shap")


def check_shap_available():
    """Check if SHAP is available"""
    if not SHAP_AVAILABLE:
        raise ImportError("SHAP is not installed. Please install it with: pip install shap")
    return True


def create_explainer(model, X_train):
    """
    Create a SHAP explainer for the model.
    
    Parameters:
    -----------
    model : XGBoost model
        Trained model
    X_train : array-like
        Training data to use as background
        
    Returns:
    --------
    explainer : SHAP explainer object
    """
    check_shap_available()
    
    print("Creating SHAP explainer...")
    # Use TreeExplainer for tree-based models (faster)
    explainer = shap.TreeExplainer(model)
    return explainer


def calculate_shap_values(explainer, X):
    """
    Calculate SHAP values for given data.
    
    Parameters:
    -----------
    explainer : SHAP explainer
        Fitted explainer
    X : array-like
        Data to explain
        
    Returns:
    --------
    shap_values : array
        SHAP values for each feature
    """
    print("Calculating SHAP values...")
    shap_values = explainer.shap_values(X)
    return shap_values


def explain_prediction(model, X, feature_names, sample_idx=0, show_plot=True):
    """
    Explain a single prediction using SHAP.
    
    Parameters:
    -----------
    model : XGBoost model
        Trained model
    X : array-like
        Data to explain
    feature_names : list
        Feature names
    sample_idx : int
        Index of sample to explain
    show_plot : bool
        Whether to show waterfall plot
        
    Returns:
    --------
    shap_values : array
        SHAP values for the sample
    """
    check_shap_available()
    
    print(f"\n--- Explaining Prediction for Sample {sample_idx} ---")
    
    # Create explainer
    explainer = create_explainer(model, X[:100])  # Use first 100 samples as background
    
    # Calculate SHAP values
    shap_values = calculate_shap_values(explainer, X)
    
    # Get prediction
    prediction = model.predict(X[sample_idx:sample_idx+1])[0]
    print(f"Predicted price: ${prediction:,.2f}")
    
    # Display top features affecting this prediction
    sample_shap = shap_values[sample_idx]
    sample_features = X[sample_idx] if isinstance(X, np.ndarray) else X.iloc[sample_idx].values
    
    # Create DataFrame for analysis
    shap_df = pd.DataFrame({
        'Feature': feature_names,
        'Value': sample_features,
        'SHAP': sample_shap
    })
    shap_df['Abs_SHAP'] = abs(shap_df['SHAP'])
    shap_df = shap_df.sort_values('Abs_SHAP', ascending=False)
    
    print("\nTop 10 features affecting this prediction:")
    print(shap_df[['Feature', 'Value', 'SHAP']].head(10).to_string(index=False))
    
    # Plot waterfall
    if show_plot:
        plt.figure(figsize=(10, 6))
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_values[sample_idx],
                base_values=explainer.expected_value,
                data=sample_features,
                feature_names=feature_names
            )
        )
        plt.tight_layout()
        plt.show()
    
    return shap_values[sample_idx]


def plot_shap_summary(model, X, feature_names, max_display=20, save_path=None):
    """
    Plot SHAP summary showing feature importance across all predictions.
    
    Parameters:
    -----------
    model : XGBoost model
        Trained model
    X : array-like
        Data to explain
    feature_names : list
        Feature names
    max_display : int
        Number of top features to display
    save_path : str
        Path to save plot
    """
    check_shap_available()
    
    print("\n--- Creating SHAP Summary Plot ---")
    
    # Create explainer
    explainer = create_explainer(model, X[:100])
    
    # Calculate SHAP values
    shap_values = calculate_shap_values(explainer, X)
    
    # Create summary plot
    plt.figure(figsize=(12, 8))
    shap.summary_plot(
        shap_values,
        X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=feature_names),
        max_display=max_display,
        show=False
    )
    plt.title('SHAP Feature Importance Summary', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    plt.show()


def plot_shap_dependence(model, X, feature_names, feature, interaction_feature=None, save_path=None):
    """
    Plot SHAP dependence plot for a specific feature.
    
    Parameters:
    -----------
    model : XGBoost model
        Trained model
    X : array-like
        Data to explain
    feature_names : list
        Feature names
    feature : str
        Feature to plot
    interaction_feature : str
        Feature to color by (auto-detected if None)
    save_path : str
        Path to save plot
    """
    check_shap_available()
    
    print(f"\n--- Creating SHAP Dependence Plot for '{feature}' ---")
    
    # Create explainer
    explainer = create_explainer(model, X[:100])
    
    # Calculate SHAP values
    shap_values = calculate_shap_values(explainer, X)
    
    # Create dependence plot
    plt.figure(figsize=(10, 6))
    
    if isinstance(X, pd.DataFrame):
        X_df = X
    else:
        X_df = pd.DataFrame(X, columns=feature_names)
    
    shap.dependence_plot(
        feature,
        shap_values,
        X_df,
        interaction_index=interaction_feature,
        show=False
    )
    plt.title(f'SHAP Dependence Plot: {feature}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    plt.show()


def generate_shap_report(model, X_test, feature_names, output_dir='model'):
    """
    Generate a complete SHAP analysis report.
    
    Parameters:
    -----------
    model : XGBoost model
        Trained model
    X_test : array-like
        Test data
    feature_names : list
        Feature names
    output_dir : str
        Directory to save plots
    """
    check_shap_available()
    
    print("\n" + "=" * 70)
    print("GENERATING SHAP EXPLAINABILITY REPORT")
    print("=" * 70)
    
    # Create output directory
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Summary plot
    print("\n[1/3] Creating summary plot...")
    plot_shap_summary(
        model, X_test, feature_names,
        max_display=15,
        save_path=f'{output_dir}/shap_summary.png'
    )
    
    # 2. Individual prediction explanations (first 3 samples)
    print("\n[2/3] Explaining individual predictions...")
    for idx in range(min(3, len(X_test))):
        explain_prediction(
            model, X_test, feature_names,
            sample_idx=idx,
            show_plot=False
        )
    
    # 3. Dependence plots for top features
    print("\n[3/3] Creating dependence plots...")
    top_features = ['grade', 'sqft_living', 'lat']
    for feature in top_features:
        if feature in feature_names:
            try:
                plot_shap_dependence(
                    model, X_test[:1000], feature_names,  # Use subset for speed
                    feature=feature,
                    save_path=f'{output_dir}/shap_dependence_{feature}.png'
                )
            except Exception as e:
                print(f"Could not create dependence plot for {feature}: {e}")
    
    print("\n" + "=" * 70)
    print("SHAP REPORT COMPLETED")
    print("=" * 70)
    print(f"\nGenerated files in {output_dir}/:")
    print("  - shap_summary.png")
    print("  - shap_dependence_*.png")


if __name__ == "__main__":
    if not SHAP_AVAILABLE:
        print("\n❌ SHAP is not installed!")
        print("\nTo use SHAP explainability features:")
        print("  1. Install SHAP: pip install shap")
        print("  2. Train your model: python run_example.py")
        print("  3. Run this script: python src/shap_explainer.py")
    else:
        print("✓ SHAP is available!")
        print("\nTo generate SHAP explainability report:")
        print("  1. Train the model first: python run_example.py")
        print("  2. Then run:")
        print("\n     from src.shap_explainer import generate_shap_report")
        print("     from src.preprocess import preprocess_pipeline")
        print("     from src.predict import load_model")
        print("\n     data = preprocess_pipeline('data/home_prices.csv')")
        print("     model = load_model('model/xgb_model.pkl')")
        print("     generate_shap_report(model, data['X_test'], data['feature_names'])")
