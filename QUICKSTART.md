# 🚀 Quick Start Guide - XGBoost Home Price Prediction

This guide will help you get started with the project in just a few minutes!

## ⚡ 1. Installation (2 minutes)

### Install Python packages:
```powershell
pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter
```

Or use requirements file:
```powershell
pip install -r requirements.txt
```

## 📚 2. Choose Your Path

### Option A: Complete Workflow Notebook (Recommended for beginners)

```powershell
jupyter notebook main_workflow.ipynb
```

**What it does:**
- Loads and explores the data
- Preprocesses features
- Trains XGBoost model
- Evaluates performance
- Makes predictions
- Saves model and visualizations

**Time:** 5-10 minutes to run all cells

---

### Option B: Exploratory Data Analysis

```powershell
jupyter notebook notebooks/eda.ipynb
```

**What it does:**
- Detailed data exploration
- Correlation analysis
- Feature distributions
- Outlier detection
- Geographic analysis

**Time:** 10-15 minutes to explore

---

### Option C: Python Scripts (For advanced users)

#### Step 1: Train the model

```python
# train_model.py
from src.preprocess import preprocess_pipeline
from src.train import complete_training_pipeline

# Preprocess data
data = preprocess_pipeline('data/home_prices.csv')

# Train model
results = complete_training_pipeline(
    data['X_train'], data['y_train'],
    data['X_test'], data['y_test'],
    feature_names=data['feature_names']
)

print(f"Model R² Score: {results['metrics']['test_r2']:.4f}")
```

Run it:
```powershell
python train_model.py
```

#### Step 2: Make predictions

```python
# make_prediction.py
from src.predict import load_model, predict_single

# Load trained model
model = load_model('model/xgb_model.pkl')

# Example house
house = {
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

# Predict
price = predict_single(model, house)
print(f"Predicted Price: ${price:,.2f}")
```

Run it:
```powershell
python make_prediction.py
```

---

### Option D: Interactive CLI

```powershell
python src/predict.py
```

Then follow the prompts to enter house features and get predictions!

---

## 📊 3. Understanding the Output

After training, you'll find:

### Files Created:
- `model/xgb_model.pkl` - Trained model
- `model/metrics.json` - Performance metrics
- `model/feature_importance.png` - Feature importance plot
- `model/predictions.png` - Actual vs predicted plot
- `model/residuals.png` - Residual analysis

### Key Metrics:
- **RMSE**: Average prediction error (lower is better)
- **R² Score**: How well model explains variance (0-1, higher is better)
- **MAE**: Mean absolute error (lower is better)

### Good Performance:
- R² > 0.80: Excellent
- R² > 0.70: Good
- R² > 0.60: Fair

---

## 🎯 4. Making Your Own Predictions

### Modify these values in the notebook or script:

```python
my_house = {
    'bedrooms': 4,           # Number of bedrooms
    'bathrooms': 3,          # Number of bathrooms
    'sqft_living': 3000,     # Living area in sqft
    'sqft_lot': 7500,        # Lot size in sqft
    'floors': 2,             # Number of floors
    'waterfront': 0,         # 0=No, 1=Yes
    'view': 2,               # View rating (0-4)
    'condition': 4,          # Condition (1-5)
    'grade': 9,              # Construction quality (1-13)
    'sqft_above': 2500,      # Above ground sqft
    'sqft_basement': 500,    # Basement sqft
    'yr_built': 2015,        # Year built
    'yr_renovated': 0,       # Year renovated (0 if never)
    'lat': 47.5,             # Latitude
    'long': -122.3,          # Longitude
    'sqft_living15': 2800,   # Avg living area of 15 nearest
    'sqft_lot15': 7000       # Avg lot size of 15 nearest
}

predicted_price = predict_single(model, my_house)
```

---

## 🔧 5. Troubleshooting

### Issue: ModuleNotFoundError
```
Solution: Make sure you're in the project directory
cd "XGBoost Home Price Prediction"
```

### Issue: File not found errors
```
Solution: Check that data/home_prices.csv exists
If not, the CSV was moved from root to data/ folder
```

### Issue: Model not trained
```
Solution: Run the training first (Option A or C above)
```

---

## 📖 6. Next Steps

Once you're comfortable:

1. **Tune Hyperparameters**: Set `tune_hyperparams=True` in training
2. **Add SHAP Values**: Install `pip install shap` for explainability
3. **Build Web UI**: Install `pip install streamlit` and create interface
4. **Customize Features**: Modify feature engineering in `src/preprocess.py`
5. **Deploy Model**: Package for production use

---

## 💡 Pro Tips

1. **Start with the main_workflow.ipynb** - it's self-explanatory
2. **Read the comments** - they explain what each step does
3. **Experiment with features** - try different house configurations
4. **Check feature importance** - see what matters most for price
5. **Compare your predictions** - use actual listings to validate

---

## 🆘 Need Help?

- Check [README.md](README.md) for detailed documentation
- Review code comments in each module
- Open an issue in the repository

---

**Happy predicting! 🎉**

**Estimated time to first prediction: 5 minutes**
