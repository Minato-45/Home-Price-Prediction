# 🏠 XGBoost Home Price Prediction System

A complete machine learning project for predicting house prices using **XGBoost Regression** algorithm. The model uses socio-economic and locality-based features to accurately predict home prices and analyze which features influence pricing the most.

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Regression-orange.svg)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Model Performance](#model-performance)
- [Results](#results)
- [Future Enhancements](#future-enhancements)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This project demonstrates a complete end-to-end machine learning workflow for house price prediction:

- **Data Preprocessing**: Handle missing values, feature engineering, outlier removal
- **Exploratory Data Analysis**: Correlation analysis, feature distributions, visualizations
- **Model Training**: XGBoost regression with hyperparameter tuning options
- **Model Evaluation**: RMSE, MAE, R² score, cross-validation
- **Feature Importance**: Analyze which features drive house prices
- **Prediction**: Make predictions on new data with saved model

## ✨ Features

### Core Functionality

✅ **Data Preprocessing Pipeline**
- Automated missing value handling
- Feature engineering (house age, renovation flags, ratios)
- Outlier detection and removal
- Train-test split with stratification

✅ **Model Training**
- XGBoost regression with optimal parameters
- Optional hyperparameter tuning with GridSearchCV
- Cross-validation for robust evaluation
- Model persistence (save/load)

✅ **Comprehensive Evaluation**
- RMSE (Root Mean Square Error)
- MAE (Mean Absolute Error)
- R² Score
- Overfitting analysis
- Residual analysis

✅ **Feature Analysis**
- Feature importance visualization
- Correlation matrix
- Distribution plots
- Actual vs predicted plots

✅ **Prediction Module**
- Single house prediction
- Batch predictions from CSV
- Interactive CLI for predictions
- Confidence intervals (optional)

## 📁 Project Structure

```
xgboost-home-price/
│
├── data/
│   └── home_prices.csv           # Dataset (King County house sales)
│
├── notebooks/
│   └── eda.ipynb                  # Exploratory Data Analysis notebook
│
├── src/
│   ├── preprocess.py              # Data preprocessing pipeline
│   ├── train.py                   # Model training and evaluation
│   └── predict.py                 # Prediction module
│
├── model/
│   ├── xgb_model.pkl              # Trained XGBoost model
│   ├── metrics.json               # Model performance metrics
│   ├── feature_importance.png     # Feature importance plot
│   ├── predictions.png            # Actual vs predicted plot
│   └── residuals.png              # Residual analysis plot
│
├── main_workflow.ipynb            # Complete workflow notebook
├── housesales.ipynb               # Original exploratory notebook
└── README.md                      # This file
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone the repository**
```powershell
git clone <repository-url>
cd "XGBoost Home Price Prediction"
```

2. **Create virtual environment (recommended)**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

3. **Install required packages**
```powershell
pip install pandas numpy scikit-learn xgboost matplotlib seaborn
```

Or install from requirements file:
```powershell
pip install -r requirements.txt
```

### Required Libraries

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=0.24.0
xgboost>=1.5.0
matplotlib>=3.4.0
seaborn>=0.11.0
```

## 💻 Usage

### Option 1: Complete Workflow (Recommended)

Open and run the main workflow notebook:

```powershell
jupyter notebook main_workflow.ipynb
```

This notebook provides a complete end-to-end demonstration of the entire pipeline.

### Option 2: Exploratory Data Analysis

For detailed data exploration:

```powershell
jupyter notebook notebooks/eda.ipynb
```

### Option 3: Python Scripts

#### Train the Model

```python
from src.preprocess import preprocess_pipeline
from src.train import complete_training_pipeline

# Preprocess data
data = preprocess_pipeline(
    filepath='data/home_prices.csv',
    target='price',
    remove_outlier=True,
    test_size=0.2
)

# Train model
results = complete_training_pipeline(
    data['X_train'], data['y_train'],
    data['X_test'], data['y_test'],
    feature_names=data['feature_names'],
    tune_hyperparams=False,
    save_outputs=True
)
```

#### Make Predictions

```python
from src.predict import load_model, predict_single, create_example_input

# Load trained model
model = load_model('model/xgb_model.pkl')

# Create example house
example_house = {
    'bedrooms': 3,
    'bathrooms': 2.5,
    'sqft_living': 2500,
    'sqft_lot': 6000,
    'floors': 2,
    'waterfront': 0,
    'view': 0,
    'condition': 3,
    'grade': 8,
    'yr_built': 2000
}

# Predict price
predicted_price = predict_single(model, example_house)
print(f"Predicted Price: ${predicted_price:,.2f}")
```

#### Interactive Prediction

```powershell
python src/predict.py
```

## 📊 Dataset

**Dataset**: King County House Sales (Seattle, Washington)

### Features

| Feature | Description | Type |
|---------|-------------|------|
| `price` | Sale price (target variable) | Numeric |
| `bedrooms` | Number of bedrooms | Numeric |
| `bathrooms` | Number of bathrooms | Numeric |
| `sqft_living` | Living area (square feet) | Numeric |
| `sqft_lot` | Lot area (square feet) | Numeric |
| `floors` | Number of floors | Numeric |
| `waterfront` | Waterfront property (0/1) | Binary |
| `view` | View quality (0-4) | Numeric |
| `condition` | Property condition (1-5) | Numeric |
| `grade` | Construction quality (1-13) | Numeric |
| `sqft_above` | Above ground area | Numeric |
| `sqft_basement` | Basement area | Numeric |
| `yr_built` | Year built | Numeric |
| `yr_renovated` | Year renovated | Numeric |
| `zipcode` | ZIP code | Categorical |
| `lat` | Latitude | Numeric |
| `long` | Longitude | Numeric |
| `sqft_living15` | Living area of nearest 15 neighbors | Numeric |
| `sqft_lot15` | Lot area of nearest 15 neighbors | Numeric |

### Engineered Features

The preprocessing pipeline creates additional features:
- `house_age`: Current year - year built
- `is_renovated`: Binary flag for renovated houses
- `years_since_renovation`: Years since last renovation
- `total_sqft`: Living + lot area
- `living_lot_ratio`: Living area / lot area
- `bedrooms_per_sqft`: Bedrooms / living area
- `bath_bed_ratio`: Bathrooms / bedrooms

## 📈 Model Performance

### Evaluation Metrics

| Metric | Value |
|--------|-------|
| **RMSE** | ~$XXX,XXX |
| **MAE** | ~$XXX,XXX |
| **R² Score** | ~0.8X |
| **Cross-validation RMSE** | ~$XXX,XXX ± $XX,XXX |

*Note: Run the model to get actual metrics*

### Top Important Features

1. `sqft_living` - Living area
2. `grade` - Construction quality
3. `sqft_above` - Above ground area
4. `lat` / `long` - Location
5. `bathrooms` - Number of bathrooms

## 🎨 Results

### Visualizations

The project generates several visualizations:

1. **Feature Importance Plot** (`model/feature_importance.png`)
   - Shows top 15 features influencing predictions

2. **Actual vs Predicted Plot** (`model/predictions.png`)
   - Scatter plot comparing actual and predicted prices

3. **Residual Analysis** (`model/residuals.png`)
   - Residual plot and distribution histogram

4. **Correlation Heatmap** (in notebooks)
   - Feature correlation matrix

### Sample Predictions

```
Example House:
  Bedrooms: 4
  Bathrooms: 2.5
  Living Area: 3000 sqft
  Lot Area: 7500 sqft
  Grade: 8
  Year Built: 2010

Predicted Price: $XXX,XXX
```

## 🚀 Future Enhancements

### Planned Features

- [ ] **SHAP Values**: Add SHAP for advanced model explainability
- [ ] **Streamlit UI**: Build interactive web interface
- [ ] **API Development**: REST API for predictions
- [ ] **Docker Support**: Containerize the application
- [ ] **AutoML**: Automatic hyperparameter optimization
- [ ] **Time Series**: Incorporate temporal trends
- [ ] **Ensemble Models**: Combine multiple algorithms
- [ ] **Real-time Updates**: Live data integration

### Bonus Features (Optional)

- Advanced feature engineering with domain knowledge
- External data integration (crime rates, school ratings, etc.)
- Geospatial analysis with folium maps
- Price prediction confidence intervals
- Model monitoring and drift detection

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👏 Acknowledgments

- Dataset: King County House Sales (Seattle, WA)
- XGBoost: Tianqi Chen and Carlos Guestrin
- Scikit-learn: BSD License

## 📧 Contact

For questions or feedback, please open an issue in the repository.

---

**Project Status**: ✅ Active Development

**Last Updated**: January 2026

**Made with ❤️ using XGBoost and Python**
