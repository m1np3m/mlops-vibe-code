
"""
AutoML System - Production-ready AutoML with AutoGluon and MLflow
"""

__version__ = "1.0.0"
__author__ = "AutoML System"

from .data_loader import DataLoader
from .feature_engineering import FeatureEngineer
from .model_trainer import ModelTrainer
from .evaluator import ModelEvaluator
from .mlflow_tracker import MLflowTracker
from .utils import setup_logging, ensure_dir, load_config
from .overfitting_analyzer import OverfittingAnalyzer

__all__ = [
    "DataLoader",
    "FeatureEngineer",
    "ModelTrainer",
    "ModelEvaluator",
    "MLflowTracker",
    "setup_logging",
    "ensure_dir",
    "load_config",
    "OverfittingAnalyzer",
]
