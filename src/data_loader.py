"""
Data loading and preprocessing module with automatic task detection
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Tuple, Optional, List, Any
from sklearn.model_selection import train_test_split
from pathlib import Path


logger = logging.getLogger("automl_system.data_loader")


class DataLoader:
    """
    Handles data ingestion, quality checks, and automatic task detection
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize DataLoader

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.data_config = config.get("data", {})
        self.task_type = None
        self.num_classes = None
        self.target_column = None

    def load_data(
        self,
        file_path: str,
        target_column: Optional[str] = None,
        file_format: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Load data from various formats

        Args:
            file_path: Path to data file
            target_column: Name of target column
            file_format: File format (csv, parquet, json). Auto-detected if None

        Returns:
            Loaded DataFrame
        """
        logger.info(f"Loading data from {file_path}")

        # Auto-detect format from extension
        if file_format is None:
            file_format = Path(file_path).suffix.lower().replace(".", "")

        # Load based on format
        if file_format == "csv":
            df = pd.read_csv(file_path)
        elif file_format == "parquet":
            df = pd.read_parquet(file_path)
        elif file_format == "json":
            df = pd.read_json(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_format}")

        logger.info(f"Loaded data with shape: {df.shape}")

        # Set target column
        if target_column:
            self.target_column = target_column
            if target_column not in df.columns:
                raise ValueError(f"Target column '{target_column}' not found in data")

        return df

    def check_data_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform data quality checks

        Args:
            df: Input DataFrame

        Returns:
            Dictionary with quality metrics
        """
        logger.info("Performing data quality checks...")

        quality_report = {
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "missing_values": {},
            "duplicate_rows": df.duplicated().sum(),
            "duplicate_percentage": round(df.duplicated().sum() / len(df) * 100, 2),
            "column_types": {str(k): v for k, v in df.dtypes.value_counts().to_dict().items()},
            "memory_usage_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 2),
        }

        # Missing values per column
        missing = df.isnull().sum()
        quality_report["missing_values"] = {
            col: {"count": int(count), "percentage": round(count / len(df) * 100, 2)}
            for col, count in missing.items()
            if count > 0
        }

        quality_report["columns_with_missing"] = len(quality_report["missing_values"])

        # Log summary
        logger.info(f"Data shape: {df.shape}")
        logger.info(
            f"Duplicate rows: {quality_report['duplicate_rows']} ({quality_report['duplicate_percentage']}%)"
        )
        logger.info(
            f"Columns with missing values: {quality_report['columns_with_missing']}"
        )

        if quality_report["missing_values"]:
            logger.warning("Missing values detected:")
            for col, info in quality_report["missing_values"].items():
                logger.warning(f"  {col}: {info['count']} ({info['percentage']}%)")

        return quality_report

    def detect_task_type(self, df: pd.DataFrame, target_column: str) -> str:
        """
        Automatically detect task type (binary classification, multi-class, or regression)

        Args:
            df: Input DataFrame
            target_column: Target column name

        Returns:
            Task type: 'binary_classification', 'multiclass_classification', or 'regression'
        """
        logger.info(f"Detecting task type for target column: {target_column}")

        target = df[target_column]
        unique_values = target.nunique()

        # Check if numeric
        is_numeric = pd.api.types.is_numeric_dtype(target)

        # Determine task type
        if is_numeric:
            # Check if it's classification or regression
            # If unique values are small and values are integers, likely classification
            if unique_values <= 20 and target.dtype in [
                "int64",
                "int32",
                "int16",
                "int8",
            ]:
                if unique_values == 2:
                    task_type = "binary_classification"
                    logger.info(
                        f"Detected task type: Binary Classification (2 classes)"
                    )
                else:
                    task_type = "multiclass_classification"
                    logger.info(
                        f"Detected task type: Multi-class Classification ({unique_values} classes)"
                    )
            else:
                task_type = "regression"
                logger.info(
                    f"Detected task type: Regression ({unique_values} unique values)"
                )
        else:
            # Categorical target
            if unique_values == 2:
                task_type = "binary_classification"
                logger.info(f"Detected task type: Binary Classification (2 classes)")
            else:
                task_type = "multiclass_classification"
                logger.info(
                    f"Detected task type: Multi-class Classification ({unique_values} classes)"
                )

        self.task_type = task_type
        self.num_classes = unique_values if "classification" in task_type else None

        # Log target distribution
        logger.info(f"Target value distribution:\n{target.value_counts().head(10)}")

        return task_type

    def handle_imbalanced_data(
        self, df: pd.DataFrame, target_column: str
    ) -> Dict[str, float]:
        """
        Check for imbalanced data

        Args:
            df: Input DataFrame
            target_column: Target column name

        Returns:
            Dictionary with class distribution
        """
        target = df[target_column]

        if "classification" in self.task_type:
            value_counts = target.value_counts()
            distribution = (value_counts / len(df) * 100).to_dict()

            # Check imbalance
            max_ratio = value_counts.max() / value_counts.min()

            if max_ratio > 3:
                logger.warning(
                    f"Imbalanced dataset detected! Max/Min ratio: {max_ratio:.2f}"
                )
                logger.warning(
                    "Consider using stratified splitting and appropriate eval metrics"
                )

            return distribution

        return {}

    def split_data(
        self,
        df: pd.DataFrame,
        target_column: str,
        test_size: float = 0.2,
        val_size: float = 0.1,
        random_state: int = 42,
        stratify: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets

        Args:
            df: Input DataFrame
            target_column: Target column name
            test_size: Proportion for test set
            val_size: Proportion for validation set (from training data)
            random_state: Random seed
            stratify: Whether to use stratified splitting (for classification)

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        logger.info(f"Splitting data: test={test_size}, val={val_size}")

        # Determine if stratification should be used
        use_stratify = stratify and "classification" in self.task_type
        stratify_param = df[target_column] if use_stratify else None

        # First split: train+val vs test
        train_val, test = train_test_split(
            df, test_size=test_size, random_state=random_state, stratify=stratify_param
        )

        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)  # Adjust validation size
        stratify_param_val = train_val[target_column] if use_stratify else None

        train, val = train_test_split(
            train_val,
            test_size=val_size_adjusted,
            random_state=random_state,
            stratify=stratify_param_val,
        )

        logger.info(
            f"Split sizes - Train: {len(train)}, Val: {len(val)}, Test: {len(test)}"
        )

        # Log target distribution in each split
        if "classification" in self.task_type:
            logger.info(
                f"Train target distribution:\n{train[target_column].value_counts()}"
            )
            logger.info(
                f"Val target distribution:\n{val[target_column].value_counts()}"
            )
            logger.info(
                f"Test target distribution:\n{test[target_column].value_counts()}"
            )

        return train, val, test

    def save_processed_data(
        self,
        train: pd.DataFrame,
        val: pd.DataFrame,
        test: pd.DataFrame,
        output_dir: str,
    ) -> Dict[str, str]:
        """
        Save processed data splits

        Args:
            train: Training DataFrame
            val: Validation DataFrame
            test: Test DataFrame
            output_dir: Output directory

        Returns:
            Dictionary with file paths
        """
        from .utils import ensure_dir

        ensure_dir(output_dir)

        paths = {
            "train": f"{output_dir}/train.csv",
            "val": f"{output_dir}/val.csv",
            "test": f"{output_dir}/test.csv",
        }

        train.to_csv(paths["train"], index=False)
        val.to_csv(paths["val"], index=False)
        test.to_csv(paths["test"], index=False)

        logger.info(f"Saved processed data to {output_dir}")

        return paths
