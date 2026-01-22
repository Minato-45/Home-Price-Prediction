"""
XGBoost Home Price Prediction System
====================================

A complete machine learning project for predicting house prices using XGBoost.

Quick Start:
-----------
1. Install requirements: pip install -r requirements.txt
2. Run main workflow: jupyter notebook main_workflow.ipynb
3. Or explore EDA: jupyter notebook notebooks/eda.ipynb

Modules:
--------
- src/preprocess.py: Data preprocessing pipeline
- src/train.py: Model training and evaluation
- src/predict.py: Making predictions

For detailed documentation, see README.md
"""

import sys
import os

# Add src to path for easier imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
