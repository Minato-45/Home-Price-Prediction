# 🎯 Advanced Features Guide

This guide covers the advanced features included in the XGBoost Home Price Prediction System.

## 📑 Table of Contents

1. [Streamlit Web Application](#streamlit-web-application)
2. [SHAP Explainability](#shap-explainability)
3. [Batch Predictions](#batch-predictions)
4. [Hyperparameter Tuning](#hyperparameter-tuning)
5. [Model Monitoring](#model-monitoring)

---

## 🌐 Streamlit Web Application

### Overview
A beautiful web interface for making predictions through your browser.

### Launch the App
```powershell
streamlit run app.py
```

### Features
- ✨ Interactive UI with sliders and inputs
- 📊 Real-time predictions
- 📈 Model performance dashboard
- 💡 Built-in help and documentation

### Deployment
Deploy to Streamlit Cloud for free:
```bash
# Push to GitHub
git push origin main

# Visit share.streamlit.io and connect your repo
```

See [STREAMLIT_GUIDE.md](STREAMLIT_GUIDE.md) for detailed instructions.

---

## 🔍 SHAP Explainability

### What is SHAP?
SHAP (SHapley Additive exPlanations) provides detailed insights into how each feature contributes to predictions.

### Installation
```powershell
pip install shap
```

### Basic Usage
```python
from src.shap_explainer import generate_shap_report
from src.preprocess import preprocess_pipeline
from src.predict import load_model

# Load data and model
data = preprocess_pipeline('data/home_prices.csv')
model = load_model('model/xgb_model.pkl')

# Generate SHAP report
generate_shap_report(model, data['X_test'], data['feature_names'])
```

### What You Get

**1. Summary Plot** - Shows feature importance with impact direction
```python
from src.shap_explainer import plot_shap_summary

plot_shap_summary(model, X_test, feature_names, max_display=20)
```

**2. Individual Explanations** - Understand specific predictions
```python
from src.shap_explainer import explain_prediction

explain_prediction(model, X_test, feature_names, sample_idx=0)
```

**3. Dependence Plots** - See how feature values affect predictions
```python
from src.shap_explainer import plot_shap_dependence

plot_shap_dependence(model, X_test, feature_names, feature='grade')
```

### Interpreting SHAP Values

- **Red points**: High feature values
- **Blue points**: Low feature values
- **Position on x-axis**: Feature value
- **Position on y-axis**: Impact on prediction

Example: High `grade` values (red) push predictions higher (positive SHAP)

---

## 📦 Batch Predictions

### Overview
Process multiple houses at once from a CSV file.

### Usage

**Method 1: Command Line**
```powershell
python batch_predict.py input.csv output.csv
```

**Method 2: Interactive**
```powershell
python batch_predict.py
# Then follow the prompts
```

**Method 3: Python Script**
```python
from src.predict import load_model, predict_batch
import pandas as pd

# Load model
model = load_model('model/xgb_model.pkl')

# Load data
df = pd.read_csv('input.csv')

# Predict
predictions = predict_batch(model, df, feature_names)

# Save
df['predicted_price'] = predictions
df.to_csv('output.csv', index=False)
```

### Input CSV Format
Your CSV should include these columns:
```
bedrooms,bathrooms,sqft_living,sqft_lot,floors,waterfront,view,condition,grade,...
3,2.5,2500,6000,2,0,0,3,8,...
4,3,3000,7500,2,0,2,4,9,...
```

Missing columns will be filled with default values.

---

## ⚙️ Hyperparameter Tuning

### Overview
Optimize model parameters for better performance using GridSearchCV.

### Quick Tuning

Edit `run_example.py` and set:
```python
results = complete_training_pipeline(
    data['X_train'], data['y_train'],
    data['X_test'], data['y_test'],
    feature_names=data['feature_names'],
    tune_hyperparams=True,  # Enable tuning
    save_outputs=True
)
```

### Custom Tuning

```python
from src.train import hyperparameter_tuning

# Define parameter grid
param_grid = {
    'max_depth': [3, 5, 7, 9],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'n_estimators': [100, 200, 300, 500],
    'subsample': [0.6, 0.8, 1.0],
    'colsample_bytree': [0.6, 0.8, 1.0]
}

# Run tuning (takes longer)
best_model = hyperparameter_tuning(X_train, y_train, cv=5)
```

### Parameters Explained

| Parameter | Description | Typical Range |
|-----------|-------------|---------------|
| `max_depth` | Tree depth | 3-10 |
| `learning_rate` | Step size | 0.01-0.3 |
| `n_estimators` | Number of trees | 100-1000 |
| `subsample` | Data sampling ratio | 0.5-1.0 |
| `colsample_bytree` | Feature sampling ratio | 0.5-1.0 |

### Tips for Better Performance

- **Start simple**: Use default parameters first
- **Tune iteratively**: Adjust one parameter at a time
- **Use cross-validation**: Get robust performance estimates
- **Consider trade-offs**: More trees = better accuracy but slower

---

## 📊 Model Monitoring

### Performance Tracking

Monitor your model's performance over time:

```python
import json
from datetime import datetime

# Load metrics
with open('model/metrics.json', 'r') as f:
    metrics = json.load(f)

print(f"Model trained: {metrics['timestamp']}")
print(f"R² Score: {metrics['test_r2']:.4f}")
print(f"RMSE: ${metrics['test_rmse']:,.2f}")
```

### Creating Performance Logs

```python
# Add to your training script
import json
from datetime import datetime

metrics_log = {
    'timestamp': datetime.now().isoformat(),
    'test_r2': test_r2,
    'test_rmse': test_rmse,
    'test_mae': test_mae,
    'hyperparameters': model.get_params(),
    'data_version': 'v1.0'
}

# Append to log file
with open('model/performance_log.json', 'a') as f:
    json.dump(metrics_log, f)
    f.write('\n')
```

### Model Comparison

Compare different model versions:

```python
import pandas as pd

# Load all metrics
logs = []
with open('model/performance_log.json', 'r') as f:
    for line in f:
        logs.append(json.loads(line))

df_logs = pd.DataFrame(logs)
print(df_logs[['timestamp', 'test_r2', 'test_rmse']].sort_values('timestamp'))
```

---

## 🎯 Best Practices

### For Production Use

1. **Version Control**
   - Track model versions
   - Log training parameters
   - Save feature names with model

2. **Data Validation**
   - Check input ranges
   - Handle missing values
   - Validate feature types

3. **Error Handling**
   - Graceful degradation
   - Logging and monitoring
   - User-friendly error messages

4. **Performance Optimization**
   - Cache predictions when possible
   - Use batch processing for multiple predictions
   - Consider model compression

### For Research/Development

1. **Experiment Tracking**
   - Document all experiments
   - Version datasets
   - Record hyperparameters

2. **Model Evaluation**
   - Use multiple metrics
   - Perform cross-validation
   - Test on holdout set

3. **Feature Engineering**
   - Try different transformations
   - Test interaction terms
   - Remove low-importance features

---

## 🚀 Next-Level Features

### Coming Soon

- **AutoML Integration**: Automatic model selection and tuning
- **Time Series Analysis**: Incorporate temporal trends
- **API Development**: REST API with FastAPI
- **Docker Support**: Containerized deployment
- **Real-time Updates**: Live data integration

### Contributing

Want to add features? See our contribution guidelines in the repository.

---

## 📚 Resources

- **XGBoost Documentation**: https://xgboost.readthedocs.io/
- **SHAP Documentation**: https://shap.readthedocs.io/
- **Streamlit Documentation**: https://docs.streamlit.io/
- **Scikit-learn**: https://scikit-learn.org/

---

## 💡 Tips & Tricks

### Performance Tips

1. **Use GPU**: For large datasets, enable GPU training
   ```python
   model = xgb.XGBRegressor(tree_method='gpu_hist')
   ```

2. **Feature Selection**: Remove low-importance features
   ```python
   important_features = feature_importance_df[
       feature_importance_df['Importance'] > 0.01
   ]['Feature'].tolist()
   ```

3. **Early Stopping**: Prevent overfitting
   ```python
   model.fit(
       X_train, y_train,
       eval_set=[(X_test, y_test)],
       early_stopping_rounds=10
   )
   ```

### Debugging Tips

1. **Check Feature Alignment**: Ensure training and prediction features match
2. **Validate Data Types**: All features should be numeric
3. **Handle Outliers**: Consider robust scaling or outlier removal
4. **Monitor Logs**: Check model/ directory for saved metrics

---

**Happy modeling! 🎉**
