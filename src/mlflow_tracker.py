
"""
MLflow experiment tracking module
"""

import mlflow
import mlflow.sklearn
import logging
from typing import Dict, Any, Optional
import os
from datetime import datetime


logger = logging.getLogger('automl_system.mlflow_tracker')


class MLflowTracker:
    """
    Manages MLflow experiment tracking for AutoML runs
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize MLflowTracker
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.mlflow_config = config.get('mlflow', {})
        self.experiment_name = None
        self.run_name = None
        self.run_id = None
        
        # Set up MLflow
        self._setup_mlflow()
    
    def _setup_mlflow(self) -> None:
        """
        Set up MLflow tracking
        """
        # Set tracking URI
        tracking_uri = self.mlflow_config.get('tracking_uri', './mlruns')
        mlflow.set_tracking_uri(tracking_uri)
        logger.info(f"MLflow tracking URI: {tracking_uri}")
        
        # Set experiment
        experiment_name = self.mlflow_config.get('experiment_name', 'automl_experiment')
        self.experiment_name = experiment_name
        
        # Create experiment if it doesn't exist
        try:
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if experiment is None:
                mlflow.create_experiment(experiment_name)
                logger.info(f"Created new MLflow experiment: {experiment_name}")
            else:
                logger.info(f"Using existing MLflow experiment: {experiment_name}")
        except Exception as e:
            logger.warning(f"Could not set up MLflow experiment: {e}")
        
        mlflow.set_experiment(experiment_name)
    
    def start_run(self, run_name: Optional[str] = None) -> str:
        """
        Start a new MLflow run
        
        Args:
            run_name: Optional run name
            
        Returns:
            Run ID
        """
        # Generate unique run name if not provided
        if run_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_name = f"automl_run_{timestamp}"
        
        self.run_name = run_name
        
        # Start run
        mlflow.start_run(run_name=run_name)
        self.run_id = mlflow.active_run().info.run_id
        
        logger.info(f"Started MLflow run: {run_name} (ID: {self.run_id})")
        
        return self.run_id
    
    def log_params(self, params: Dict[str, Any]) -> None:
        """
        Log parameters to MLflow
        
        Args:
            params: Dictionary of parameters
        """
        try:
            # Flatten nested dictionaries
            flat_params = self._flatten_dict(params)
            
            for key, value in flat_params.items():
                # MLflow has limits on param values
                if value is not None:
                    mlflow.log_param(key, str(value)[:250])
            
            logger.info(f"Logged {len(flat_params)} parameters to MLflow")
        except Exception as e:
            logger.warning(f"Error logging parameters: {e}")
    
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """
        Log metrics to MLflow
        
        Args:
            metrics: Dictionary of metrics
            step: Optional step number
        """
        try:
            for key, value in metrics.items():
                if isinstance(value, (int, float)) and key != 'confusion_matrix':
                    mlflow.log_metric(key, value, step=step)
            
            logger.info(f"Logged {len(metrics)} metrics to MLflow")
        except Exception as e:
            logger.warning(f"Error logging metrics: {e}")
    
    def log_artifact(self, artifact_path: str, artifact_folder: Optional[str] = None) -> None:
        """
        Log artifact to MLflow
        
        Args:
            artifact_path: Path to artifact file
            artifact_folder: Optional folder name in MLflow
        """
        try:
            if os.path.exists(artifact_path):
                if artifact_folder:
                    mlflow.log_artifact(artifact_path, artifact_folder)
                else:
                    mlflow.log_artifact(artifact_path)
                logger.info(f"Logged artifact: {artifact_path}")
            else:
                logger.warning(f"Artifact not found: {artifact_path}")
        except Exception as e:
            logger.warning(f"Error logging artifact: {e}")
    
    def log_artifacts(self, artifacts_dir: str) -> None:
        """
        Log all artifacts in a directory
        
        Args:
            artifacts_dir: Directory containing artifacts
        """
        try:
            if os.path.exists(artifacts_dir):
                mlflow.log_artifacts(artifacts_dir)
                logger.info(f"Logged artifacts from: {artifacts_dir}")
            else:
                logger.warning(f"Artifacts directory not found: {artifacts_dir}")
        except Exception as e:
            logger.warning(f"Error logging artifacts: {e}")
    
    def log_model(self, model_path: str, artifact_path: str = "model") -> None:
        """
        Log model to MLflow
        
        Args:
            model_path: Path to model
            artifact_path: Artifact path in MLflow
        """
        try:
            # For AutoGluon, we log the entire model directory as artifacts
            if os.path.exists(model_path):
                mlflow.log_artifacts(model_path, artifact_path)
                logger.info(f"Logged model from: {model_path}")
            else:
                logger.warning(f"Model path not found: {model_path}")
        except Exception as e:
            logger.warning(f"Error logging model: {e}")
    
    def log_data_info(self, data_info: Dict[str, Any]) -> None:
        """
        Log data information
        
        Args:
            data_info: Dictionary with data information
        """
        try:
            # Log as parameters
            self.log_params({'data_' + k: v for k, v in data_info.items()})
            
            logger.info("Logged data information")
        except Exception as e:
            logger.warning(f"Error logging data info: {e}")
    
    def register_model(self, 
                      model_path: str,
                      model_name: str,
                      tags: Optional[Dict[str, Any]] = None) -> None:
        """
        Register model to MLflow Model Registry
        
        Args:
            model_path: Path to model
            model_name: Name for registered model
            tags: Optional tags for the model
        """
        try:
            # Log model first
            self.log_model(model_path)
            
            # Register model
            model_uri = f"runs:/{self.run_id}/model"
            
            result = mlflow.register_model(model_uri, model_name)
            
            # Add tags if provided
            if tags:
                client = mlflow.tracking.MlflowClient()
                for key, value in tags.items():
                    client.set_model_version_tag(
                        model_name, 
                        result.version, 
                        key, 
                        value
                    )
            
            logger.info(f"Registered model: {model_name} (version {result.version})")
        except Exception as e:
            logger.warning(f"Error registering model: {e}")
    
    def set_tags(self, tags: Dict[str, Any]) -> None:
        """
        Set tags for the current run
        
        Args:
            tags: Dictionary of tags
        """
        try:
            for key, value in tags.items():
                mlflow.set_tag(key, value)
            
            logger.info(f"Set {len(tags)} tags")
        except Exception as e:
            logger.warning(f"Error setting tags: {e}")
    
    def end_run(self, status: str = "FINISHED") -> None:
        """
        End the current MLflow run
        
        Args:
            status: Run status (FINISHED, FAILED, KILLED)
        """
        try:
            mlflow.end_run(status=status)
            logger.info(f"Ended MLflow run with status: {status}")
        except Exception as e:
            logger.warning(f"Error ending run: {e}")
    
    def _flatten_dict(self, d: Dict[str, Any], parent_key: str = '', sep: str = '.') -> Dict[str, Any]:
        """
        Flatten nested dictionary
        
        Args:
            d: Dictionary to flatten
            parent_key: Parent key for recursion
            sep: Separator for nested keys
            
        Returns:
            Flattened dictionary
        """
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        return dict(items)
    
    def get_run_info(self) -> Dict[str, Any]:
        """
        Get current run information
        
        Returns:
            Dictionary with run information
        """
        if self.run_id is None:
            return {}
        
        run = mlflow.get_run(self.run_id)
        
        return {
            'run_id': self.run_id,
            'run_name': self.run_name,
            'experiment_name': self.experiment_name,
            'status': run.info.status,
            'start_time': run.info.start_time,
            'end_time': run.info.end_time,
        }
