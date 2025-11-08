
"""
Model evaluation module with comprehensive metrics and visualizations
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, List, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score
)
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns


logger = logging.getLogger('automl_system.evaluator')


class ModelEvaluator:
    """
    Comprehensive model evaluation with metrics and visualizations
    """
    
    def __init__(self, task_type: str):
        """
        Initialize ModelEvaluator
        
        Args:
            task_type: Task type (binary_classification, multiclass_classification, regression)
        """
        self.task_type = task_type
        self.metrics = {}
        
    def evaluate(self, 
                 y_true: pd.Series, 
                 y_pred: pd.Series,
                 y_pred_proba: Optional[pd.DataFrame] = None) -> Dict[str, float]:
        """
        Evaluate model predictions
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Prediction probabilities (for classification)
            
        Returns:
            Dictionary of metrics
        """
        logger.info("Evaluating model...")
        
        if 'classification' in self.task_type:
            metrics = self._evaluate_classification(y_true, y_pred, y_pred_proba)
        else:
            metrics = self._evaluate_regression(y_true, y_pred)
        
        self.metrics = metrics
        self._log_metrics(metrics)
        
        return metrics
    
    def _evaluate_classification(self,
                                 y_true: pd.Series,
                                 y_pred: pd.Series,
                                 y_pred_proba: Optional[pd.DataFrame] = None) -> Dict[str, float]:
        """
        Evaluate classification model
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Prediction probabilities
            
        Returns:
            Dictionary of classification metrics
        """
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        
        # Determine average method for multi-class
        average = 'binary' if self.task_type == 'binary_classification' else 'weighted'
        
        metrics['precision'] = precision_score(y_true, y_pred, average=average, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, average=average, zero_division=0)
        metrics['f1_score'] = f1_score(y_true, y_pred, average=average, zero_division=0)
        
        # ROC AUC (if probabilities available)
        if y_pred_proba is not None:
            try:
                if self.task_type == 'binary_classification':
                    # For binary, use probability of positive class
                    if y_pred_proba.shape[1] == 2:
                        metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba.iloc[:, 1])
                    else:
                        metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
                else:
                    # For multi-class, use ovr strategy
                    metrics['roc_auc'] = roc_auc_score(
                        y_true, y_pred_proba, 
                        multi_class='ovr', 
                        average='weighted'
                    )
            except Exception as e:
                logger.warning(f"Could not calculate ROC AUC: {e}")
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        return metrics
    
    def _evaluate_regression(self, y_true: pd.Series, y_pred: pd.Series) -> Dict[str, float]:
        """
        Evaluate regression model
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Dictionary of regression metrics
        """
        metrics = {}
        
        metrics['rmse'] = np.sqrt(mean_squared_error(y_true, y_pred))
        metrics['mae'] = mean_absolute_error(y_true, y_pred)
        metrics['r2_score'] = r2_score(y_true, y_pred)
        
        # Additional metrics
        metrics['mse'] = mean_squared_error(y_true, y_pred)
        
        # Mean Absolute Percentage Error (if no zeros in y_true)
        if (y_true != 0).all():
            mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
            metrics['mape'] = mape
        
        return metrics
    
    def _log_metrics(self, metrics: Dict[str, float]) -> None:
        """
        Log metrics to console
        
        Args:
            metrics: Dictionary of metrics
        """
        logger.info("\n" + "=" * 60)
        logger.info("Model Evaluation Metrics")
        logger.info("=" * 60)
        
        for metric_name, value in metrics.items():
            if metric_name != 'confusion_matrix':
                logger.info(f"{metric_name}: {value:.4f}")
    
    def plot_confusion_matrix(self, 
                            y_true: pd.Series, 
                            y_pred: pd.Series,
                            output_path: str,
                            normalize: bool = False) -> str:
        """
        Plot confusion matrix
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            output_path: Output file path
            normalize: Whether to normalize the confusion matrix
            
        Returns:
            Path to saved plot
        """
        if 'classification' not in self.task_type:
            logger.warning("Confusion matrix only available for classification tasks")
            return ""
        
        from .utils import ensure_dir
        ensure_dir(output_path.rsplit('/', 1)[0])
        
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='.2f' if normalize else 'd', cmap='Blues')
        plt.title('Confusion Matrix' + (' (Normalized)' if normalize else ''))
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved confusion matrix to {output_path}")
        return output_path
    
    def plot_feature_importance(self,
                               feature_importance: pd.DataFrame,
                               output_path: str,
                               top_n: int = 20) -> str:
        """
        Plot feature importance
        
        Args:
            feature_importance: Feature importance DataFrame
            output_path: Output file path
            top_n: Number of top features to plot
            
        Returns:
            Path to saved plot
        """
        from .utils import ensure_dir
        ensure_dir(output_path.rsplit('/', 1)[0])
        
        # Get top N features
        fi_plot = feature_importance.head(top_n)
        
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(fi_plot)), fi_plot['importance'].values)
        plt.yticks(range(len(fi_plot)), fi_plot['feature'].values if 'feature' in fi_plot.columns else fi_plot.index)
        plt.xlabel('Importance')
        plt.title(f'Top {top_n} Feature Importance')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved feature importance plot to {output_path}")
        return output_path
    
    def plot_regression_results(self,
                               y_true: pd.Series,
                               y_pred: pd.Series,
                               output_path: str) -> str:
        """
        Plot regression predictions vs actual
        
        Args:
            y_true: True values
            y_pred: Predicted values
            output_path: Output file path
            
        Returns:
            Path to saved plot
        """
        if self.task_type != 'regression':
            logger.warning("Regression plot only available for regression tasks")
            return ""
        
        from .utils import ensure_dir
        ensure_dir(output_path.rsplit('/', 1)[0])
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Scatter plot: Predicted vs Actual
        axes[0].scatter(y_true, y_pred, alpha=0.5)
        axes[0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        axes[0].set_xlabel('Actual Values')
        axes[0].set_ylabel('Predicted Values')
        axes[0].set_title('Predicted vs Actual')
        axes[0].grid(True, alpha=0.3)
        
        # Residuals plot
        residuals = y_true - y_pred
        axes[1].scatter(y_pred, residuals, alpha=0.5)
        axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[1].set_xlabel('Predicted Values')
        axes[1].set_ylabel('Residuals')
        axes[1].set_title('Residual Plot')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved regression results plot to {output_path}")
        return output_path
    
    def generate_classification_report(self, y_true: pd.Series, y_pred: pd.Series) -> str:
        """
        Generate detailed classification report
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Classification report string
        """
        if 'classification' not in self.task_type:
            logger.warning("Classification report only available for classification tasks")
            return ""
        
        report = classification_report(y_true, y_pred)
        logger.info("\nClassification Report:\n" + report)
        return report
    
    def compare_models(self, leaderboard: pd.DataFrame, output_path: str) -> str:
        """
        Plot model comparison from leaderboard
        
        Args:
            leaderboard: Leaderboard DataFrame
            output_path: Output file path
            
        Returns:
            Path to saved plot
        """
        from .utils import ensure_dir
        ensure_dir(output_path.rsplit('/', 1)[0])
        
        # Plot top 10 models
        top_models = leaderboard.head(10)
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Score comparison
        axes[0].barh(range(len(top_models)), top_models['score_val'].values)
        axes[0].set_yticks(range(len(top_models)))
        axes[0].set_yticklabels(top_models['model'].values)
        axes[0].set_xlabel('Validation Score')
        axes[0].set_title('Model Performance Comparison')
        axes[0].invert_yaxis()
        
        # Training time comparison (if available)
        if 'fit_time' in top_models.columns:
            axes[1].barh(range(len(top_models)), top_models['fit_time'].values)
            axes[1].set_yticks(range(len(top_models)))
            axes[1].set_yticklabels(top_models['model'].values)
            axes[1].set_xlabel('Training Time (seconds)')
            axes[1].set_title('Training Time Comparison')
            axes[1].invert_yaxis()
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved model comparison plot to {output_path}")
        return output_path
