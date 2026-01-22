"""
XGBoost Home Price Prediction - Source Package

This package contains modules for house price prediction using XGBoost:
- preprocess: Data preprocessing and feature engineering
- train: Model training and evaluation
- predict: Making predictions with trained model
"""

__version__ = "1.0.0"
__author__ = "Your Name"

# Make modules importable
from . import preprocess
from . import train
from . import predict

__all__ = ['preprocess', 'train', 'predict']
