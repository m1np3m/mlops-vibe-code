"""
Model training module with AutoGluon TabularPredictor integration
"""

import pandas as pd
import torch
import logging
from typing import Dict, Any, Optional, List
from autogluon.tabular import TabularPredictor
import os
import shutil
from autogluon.common import space

logger = logging.getLogger("automl_system.model_trainer")


class ModelTrainer:
    """
    Handles model training using AutoGluon TabularPredictor
    """

    def __init__(self, config: Dict[str, Any], task_type: str):
        """
        Initialize ModelTrainer

        Args:
            config: Configuration dictionary
            task_type: Task type (binary_classification, multiclass_classification, regression)
        """
        self.config = config
        self.autogluon_config = config.get("autogluon", {})
        self.task_type = task_type
        self.feature_importance = None

    def _get_eval_metric(self) -> str:
        """
        Get evaluation metric based on task type

        Returns:
            Evaluation metric string
        """
        # User-specified metric takes precedence
        if "eval_metric" in self.autogluon_config:
            return self.autogluon_config["eval_metric"]

        # Default metrics based on task type
        if self.task_type == "binary_classification":
            return "roc_auc"
        elif self.task_type == "multiclass_classification":
            return "accuracy"
        else:  # regression
            return "rmse"

    def _get_problem_type(self) -> str:
        """
        Convert task type to AutoGluon problem type

        Returns:
            AutoGluon problem type
        """
        if "classification" in self.task_type:
            return (
                "binary" if self.task_type == "binary_classification" else "multiclass"
            )
        else:
            return "regression"

    def train(
        self,
        train_data: pd.DataFrame,
        target_column: str,
        tuning_data: Optional[pd.DataFrame] = None,
        model_path: Optional[str] = None,
        presets: Optional[str] = None,
        time_limit: Optional[int] = None,
        hyperparameters: Optional[Dict] = None,
        excluded_model_types: Optional[List[str]] = None,
        infer_limit: Optional[float] = None,
        verbosity: int = 2,
    ) -> TabularPredictor:
        """
        Train AutoGluon model

        Args:
            train_data: Training DataFrame
            target_column: Target column name
            tuning_data: Optional validation data for tuning
            model_path: Path to save model
            presets: AutoGluon preset (best_quality, high_quality, medium_quality, etc.)
            time_limit: Training time limit in seconds
            hyperparameters: Custom hyperparameters
            excluded_model_types: List of model types to exclude
            infer_limit: Inference time limit per row
            verbosity: Logging verbosity (0-3)

        Returns:
            Trained TabularPredictor
        """
        logger.info("=" * 60)
        logger.info("Starting AutoGluon Training")
        logger.info("=" * 60)

        # Set default model path if not provided
        if model_path is None:
            model_path = self.config["data"]["model_output_dir"]

        # Remove existing model directory to avoid "Learner is already fit" error
        if os.path.exists(model_path):
            logger.info(f"Removing existing model directory: {model_path}")
            shutil.rmtree(model_path)

        # Get training parameters
        preset = presets or self.autogluon_config.get("presets", "best_quality")
        time_lim = time_limit or self.autogluon_config.get("time_limit", 600)
        eval_metric = self._get_eval_metric()
        problem_type = self._get_problem_type()

        logger.info(f"Task Type: {self.task_type}")
        logger.info(f"Problem Type: {problem_type}")
        logger.info(f"Evaluation Metric: {eval_metric}")
        logger.info(f"Preset: {preset}")
        logger.info(f"Time Limit: {time_lim} seconds")
        logger.info(f"Training Data Shape: {train_data.shape}")

        if tuning_data is not None:
            logger.info(f"Tuning Data Shape: {tuning_data.shape}")

        # Build AutoGluon parameters
        ag_params = {
            "label": target_column,
            "eval_metric": eval_metric,
            "problem_type": problem_type,
            "path": model_path,
            "verbosity": verbosity,
        }

        # Initialize predictor
        predictor = TabularPredictor(**ag_params)

        # Build fit parameters
        fit_params = {
            "train_data": train_data,
            "presets": preset,
            "time_limit": time_lim,
        }

        # Add optional parameters
        if tuning_data is not None:
            fit_params["tuning_data"] = tuning_data
            fit_params["use_bag_holdout"] = True
            logger.info("Using tuning_data as holdout set with use_bag_holdout=True")

        if hyperparameters:
            fit_params["hyperparameters"] = hyperparameters
            logger.info(f"Custom Hyperparameters: {hyperparameters}")
        else:
            nn_options = {  # specifies non-default hyperparameter values for neural network models
                "num_epochs": 10,  # number of training epochs (controls training time of NN models)
                "learning_rate": space.Real(
                    1e-4, 1e-2, default=5e-4, log=True
                ),  # learning rate used in training (real-valued hyperparameter searched on log-scale)
                "activation": space.Categorical(
                    "relu", "softrelu", "tanh"
                ),  # activation function used in NN (categorical hyperparameter, default = first entry)
                "dropout_prob": space.Real(
                    0.0, 0.5, default=0.1
                ),  # dropout probability (real-valued hyperparameter)
            }

            gbm_options = {  # specifies non-default hyperparameter values for lightGBM gradient boosted trees
                "num_boost_round": 100,  # number of boosting rounds (controls training time of GBM models)
                "num_leaves": space.Int(
                    lower=26, upper=66, default=36
                ),  # number of leaves in trees (integer hyperparameter)
            }

            hyperparameters = {  # hyperparameters of each model type
                "GBM": gbm_options,
                "NN_TORCH": nn_options,  # NOTE: comment this line out if you get errors on Mac OSX
            }  # When these keys are missing from hyperparameters dict, no models of that type are trained
            fit_params["hyperparameters"] = hyperparameters
            logger.info(f"Hyperparameters: {hyperparameters}")
            time_limit = 2 * 60  # train various models for ~2 min
            num_trials = 5  # try at most 5 different hyperparameter configurations for each type of model
            search_strategy = "auto"  # to tune hyperparameters using random search routine with a local scheduler

            hyperparameter_tune_kwargs = (
                {  # HPO is not performed unless hyperparameter_tune_kwargs is specified
                    "num_trials": num_trials,
                    "scheduler": "local",
                    "searcher": search_strategy,
                }
            )  # Refer to TabularPredictor.fit docstring for all valid values
            fit_params["hyperparameter_tune_kwargs"] = hyperparameter_tune_kwargs
            logger.info(f"Hyperparameter Tune kwargs: {hyperparameter_tune_kwargs}")

        if excluded_model_types:
            fit_params["excluded_model_types"] = excluded_model_types
            logger.info(f"Excluded Model Types: {excluded_model_types}")

        if infer_limit:
            fit_params["infer_limit"] = infer_limit
            logger.info(f"Inference Limit: {infer_limit} seconds per row")
        if torch.cuda.is_available():
            fit_params["num_gpus"] = 1
            logger.info("Using GPU for training")
        else:
            logger.info("No GPU available, using CPU for training")
        # Train model
        logger.info("\nTraining models...")
        predictor.fit(**fit_params)
        self.predictor = predictor

        logger.info("\n" + "=" * 60)
        logger.info("Training Completed!")
        logger.info("=" * 60)

        # Get model info
        self._log_model_info()

        return self.predictor

    def _log_model_info(self) -> None:
        """
        Log information about trained models
        """
        if self.predictor is None:
            logger.warning("No predictor available")
            return

        # Get leaderboard
        leaderboard = self.predictor.leaderboard(silent=True)

        logger.info("\n" + "=" * 60)
        logger.info("Model Leaderboard (Top 5)")
        logger.info("=" * 60)
        logger.info("\n" + str(leaderboard.head()))

        # Best model
        best_model = leaderboard.iloc[0]["model"]
        best_score = leaderboard.iloc[0]["score_val"]

        logger.info(f"\nBest Model: {best_model}")
        logger.info(f"Best Validation Score: {best_score:.4f}")

        # Get feature importance
        try:
            self.feature_importance = self.predictor.feature_importance(data=None)
            logger.info(f"\nTop 10 Important Features:")
            logger.info("\n" + str(self.feature_importance.head(10)))
        except Exception as e:
            logger.warning(f"Could not extract feature importance: {e}")

    def predict(self, data: pd.DataFrame) -> pd.Series:
        """
        Make predictions

        Args:
            data: Input DataFrame

        Returns:
            Predictions
        """
        if self.predictor is None:
            raise ValueError("Model not trained. Call train() first.")

        predictions = self.predictor.predict(data)
        return predictions

    def predict_proba(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Get prediction probabilities (classification only)

        Args:
            data: Input DataFrame

        Returns:
            Prediction probabilities
        """
        if self.predictor is None:
            raise ValueError("Model not trained. Call train() first.")

        if "classification" not in self.task_type:
            raise ValueError("predict_proba only available for classification tasks")

        predictions = self.predictor.predict_proba(data)
        return predictions

    def get_leaderboard(self) -> pd.DataFrame:
        """
        Get model leaderboard

        Returns:
            Leaderboard DataFrame
        """
        if self.predictor is None:
            raise ValueError("Model not trained. Call train() first.")

        return self.predictor.leaderboard(silent=True)

    def get_feature_importance(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Get feature importance

        Args:
            data: Input DataFrame

        Returns:
            Feature importance DataFrame
        """
        if self.predictor is None:
            raise ValueError("Model not trained. Call train() first.")

        if self.feature_importance is None:
            self.feature_importance = self.predictor.feature_importance(data=data)
        return self.feature_importance

    def load_model(self, model_path: str) -> TabularPredictor:
        """
        Load a trained model

        Args:
            model_path: Path to saved model

        Returns:
            Loaded TabularPredictor
        """
        logger.info(f"Loading model from {model_path}")
        self.predictor = TabularPredictor.load(model_path)
        logger.info("Model loaded successfully")
        return self.predictor

    def save_artifacts(self, output_dir: str) -> Dict[str, str]:
        """
        Save model artifacts

        Args:
            output_dir: Output directory

        Returns:
            Dictionary of saved file paths
        """
        from .utils import ensure_dir, save_json

        ensure_dir(output_dir)

        artifacts = {}

        # Save leaderboard
        leaderboard_path = f"{output_dir}/leaderboard.csv"
        leaderboard = self.get_leaderboard()
        leaderboard.to_csv(leaderboard_path, index=False)
        artifacts["leaderboard"] = leaderboard_path
        logger.info(f"Saved leaderboard to {leaderboard_path}")

        # Save feature importance
        if self.feature_importance is not None:
            fi_path = f"{output_dir}/feature_importance.csv"
            self.feature_importance.to_csv(fi_path)
            artifacts["feature_importance"] = fi_path
            logger.info(f"Saved feature importance to {fi_path}")

        return artifacts
