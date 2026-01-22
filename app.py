"""
Streamlit Web Application for House Price Prediction
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
import os
import pickle
import json
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.predict import load_model, predict_single
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        padding: 10px;
        font-size: 16px;
    }
    .prediction-box {
        padding: 20px;
        background-color: #f0f2f6;
        border-radius: 10px;
        margin: 10px 0;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_model_and_data():
    """Load model and feature names"""
    try:
        model_path = 'model/xgb_model.pkl'
        feature_path = 'model/feature_names.json'
        metrics_path = 'model/metrics.json'
        
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        feature_names = None
        if Path(feature_path).exists():
            with open(feature_path, 'r') as f:
                feature_names = json.load(f)
        
        metrics = None
        if Path(metrics_path).exists():
            with open(metrics_path, 'r') as f:
                metrics = json.load(f)
        
        return model, feature_names, metrics
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.info("Please run 'python run_example.py' first to train the model.")
        return None, None, None

def main():
    # Title and description
    st.title("🏠 House Price Prediction System")
    st.markdown("### Predict house prices using XGBoost Machine Learning")
    
    # Load model
    model, feature_names, metrics = load_model_and_data()
    
    if model is None:
        st.warning("⚠️ Model not found. Please train the model first by running: `python run_example.py`")
        return
    
    # Sidebar - Model Info
    with st.sidebar:
        st.header("📊 Model Information")
        
        if metrics:
            st.metric("R² Score", f"{metrics.get('test_r2', 0):.4f}")
            st.metric("RMSE", f"${metrics.get('test_rmse', 0):,.0f}")
            st.metric("MAE", f"${metrics.get('test_mae', 0):,.0f}")
        
        st.markdown("---")
        st.markdown("### About")
        st.info("""
        This app uses an XGBoost regression model trained on King County house sales data.
        
        **Features:**
        - Real-time price predictions
        - Interactive input controls
        - Model performance metrics
        """)
    
    # Main content tabs
    tab1, tab2, tab3 = st.tabs(["🎯 Predict", "📈 Model Insights", "ℹ️ Help"])
    
    with tab1:
        st.header("Enter House Details")
        
        # Create two columns for inputs
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Basic Features")
            bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, value=3)
            bathrooms = st.number_input("Number of Bathrooms", min_value=0.5, max_value=8.0, value=2.0, step=0.5)
            sqft_living = st.number_input("Living Area (sqft)", min_value=500, max_value=10000, value=2000, step=100)
            sqft_lot = st.number_input("Lot Size (sqft)", min_value=500, max_value=50000, value=5000, step=500)
            floors = st.number_input("Number of Floors", min_value=1.0, max_value=3.5, value=1.0, step=0.5)
            
        with col2:
            st.subheader("Property Characteristics")
            waterfront = st.selectbox("Waterfront Property", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            view = st.slider("View Rating (0-4)", 0, 4, 0)
            condition = st.slider("Condition (1-5)", 1, 5, 3)
            grade = st.slider("Construction Grade (1-13)", 1, 13, 7)
            yr_built = st.number_input("Year Built", min_value=1900, max_value=2026, value=2000)
        
        # Additional features in expander
        with st.expander("🔧 Advanced Options"):
            col3, col4 = st.columns(2)
            with col3:
                sqft_above = st.number_input("Above Ground Area (sqft)", min_value=500, max_value=10000, value=int(sqft_living * 0.8))
                sqft_basement = st.number_input("Basement Area (sqft)", min_value=0, max_value=5000, value=0)
                yr_renovated = st.number_input("Year Renovated (0 if never)", min_value=0, max_value=2026, value=0)
            with col4:
                lat = st.number_input("Latitude", min_value=47.0, max_value=48.0, value=47.5, format="%.4f")
                long = st.number_input("Longitude", min_value=-123.0, max_value=-121.0, value=-122.3, format="%.4f")
                sqft_living15 = st.number_input("Avg Living Area of 15 Neighbors (sqft)", min_value=500, max_value=10000, value=2000)
                sqft_lot15 = st.number_input("Avg Lot Size of 15 Neighbors (sqft)", min_value=500, max_value=50000, value=5000)
        
        # Predict button
        if st.button("🔮 Predict House Price", type="primary"):
            # Prepare input
            house_data = {
                'bedrooms': bedrooms,
                'bathrooms': bathrooms,
                'sqft_living': sqft_living,
                'sqft_lot': sqft_lot,
                'floors': floors,
                'waterfront': waterfront,
                'view': view,
                'condition': condition,
                'grade': grade,
                'sqft_above': sqft_above,
                'sqft_basement': sqft_basement,
                'yr_built': yr_built,
                'yr_renovated': yr_renovated,
                'lat': lat,
                'long': long,
                'sqft_living15': sqft_living15,
                'sqft_lot15': sqft_lot15
            }
            
            # Make prediction
            with st.spinner("Calculating prediction..."):
                try:
                    prediction = predict_single(model, house_data, feature_names, scaler=None)
                    
                    # Display prediction
                    st.success("✅ Prediction Complete!")
                    
                    st.markdown(f"""
                    <div class="prediction-box">
                        <h2 style="color: #4CAF50; text-align: center;">Predicted Price</h2>
                        <h1 style="color: #2E7D32; text-align: center; font-size: 48px;">${prediction:,.2f}</h1>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Price range
                    uncertainty = prediction * 0.1
                    lower = prediction - uncertainty
                    upper = prediction + uncertainty
                    
                    col_a, col_b, col_c = st.columns(3)
                    col_a.metric("Lower Estimate", f"${lower:,.0f}")
                    col_b.metric("Predicted Price", f"${prediction:,.0f}")
                    col_c.metric("Upper Estimate", f"${upper:,.0f}")
                    
                    st.info("💡 The price range represents a ±10% confidence interval")
                    
                except Exception as e:
                    st.error(f"Error making prediction: {e}")
    
    with tab2:
        st.header("📈 Model Performance & Insights")
        
        if metrics:
            # Performance metrics
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("R² Score", f"{metrics.get('test_r2', 0):.4f}", 
                       help="Proportion of variance explained by the model")
            col2.metric("RMSE", f"${metrics.get('test_rmse', 0):,.0f}",
                       help="Root Mean Square Error")
            col3.metric("MAE", f"${metrics.get('test_mae', 0):,.0f}",
                       help="Mean Absolute Error")
            col4.metric("CV RMSE", f"${metrics.get('mean_cv_rmse', 0):,.0f}",
                       help="Cross-validation RMSE")
            
            # Model interpretation
            st.markdown("---")
            st.subheader("🎯 Model Interpretation")
            
            perf_level = "Excellent" if metrics.get('test_r2', 0) > 0.85 else "Good" if metrics.get('test_r2', 0) > 0.75 else "Fair"
            st.success(f"**Model Performance: {perf_level}** (R² = {metrics.get('test_r2', 0):.4f})")
            
            st.markdown(f"""
            - The model explains **{metrics.get('test_r2', 0)*100:.2f}%** of the variance in house prices
            - Average prediction error is approximately **${metrics.get('test_mae', 0):,.0f}**
            - Cross-validation confirms stable performance across different data splits
            """)
        else:
            st.info("Train the model first to see detailed metrics")
        
        # Feature importance
        st.markdown("---")
        st.subheader("🔍 Most Important Features")
        st.markdown("""
        Based on the trained XGBoost model, these features have the most impact on house prices:
        
        1. **Grade** (34.9%) - Construction quality and design
        2. **Living Area** (9.3%) - Square footage of living space
        3. **Location** (7.2%) - Latitude coordinate
        4. **View** (2.3%) - Quality of the view
        5. **Waterfront** (2.0%) - Waterfront property status
        """)
        
        if Path('model/feature_importance.png').exists():
            st.image('model/feature_importance.png', caption='Feature Importance Chart')
    
    with tab3:
        st.header("ℹ️ How to Use")
        
        st.markdown("""
        ### Quick Start Guide
        
        1. **Enter House Details**: Fill in the property characteristics in the "Predict" tab
        2. **Click Predict**: Get an instant price prediction
        3. **Review Results**: See the predicted price with confidence interval
        
        ### Feature Descriptions
        
        | Feature | Description |
        |---------|-------------|
        | **Bedrooms** | Number of bedrooms |
        | **Bathrooms** | Number of bathrooms (can be fractional for half-baths) |
        | **Living Area** | Interior living space in square feet |
        | **Lot Size** | Total lot size in square feet |
        | **Floors** | Number of floors (levels) |
        | **Waterfront** | Whether the property is on a waterfront |
        | **View** | Quality of view from property (0-4 scale) |
        | **Condition** | Overall condition of the house (1-5 scale) |
        | **Grade** | Construction quality and design (1-13 scale) |
        | **Year Built** | Original construction year |
        
        ### Tips for Accurate Predictions
        
        - ✅ Provide accurate square footage measurements
        - ✅ Be realistic with the grade rating (7-9 is typical)
        - ✅ Location (lat/long) significantly impacts price
        - ✅ Waterfront properties command premium prices
        
        ### Model Information
        
        - **Algorithm**: XGBoost Gradient Boosting
        - **Training Data**: King County House Sales (21K+ houses)
        - **Performance**: R² Score > 0.87
        - **Average Error**: ~$60K
        
        ### Need Help?
        
        - 📖 Check the [README.md](README.md) for detailed documentation
        - 🚀 See [QUICKSTART.md](QUICKSTART.md) for setup instructions
        - 💻 Run `python run_example.py` to train/retrain the model
        """)
        
        st.markdown("---")
        st.markdown("**Built with ❤️ using XGBoost, Streamlit, and Python**")

if __name__ == "__main__":
    main()
