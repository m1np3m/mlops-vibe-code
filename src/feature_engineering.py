
"""
Feature engineering module that works with AutoGluon's built-in capabilities
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Any, Optional


logger = logging.getLogger('automl_system.feature_engineering')


class FeatureEngineer:
    """
    Lightweight feature engineering that complements AutoGluon's built-in feature processing
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize FeatureEngineer
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.feature_config = config.get('feature_engineering', {})
        self.feature_metadata = {}
        
    def analyze_features(self, df: pd.DataFrame, target_column: str) -> Dict[str, Any]:
        """
        Analyze feature characteristics
        
        Args:
            df: Input DataFrame
            target_column: Target column name
            
        Returns:
            Feature analysis dictionary
        """
        logger.info("Analyzing features...")
        
        features = [col for col in df.columns if col != target_column]
        
        analysis = {
            'total_features': len(features),
            'numeric_features': [],
            'categorical_features': [],
            'datetime_features': [],
            'high_cardinality_features': [],
            'constant_features': [],
            'feature_types': {}
        }
        
        for col in features:
            dtype = df[col].dtype
            nunique = df[col].nunique()
            
            # Categorize feature type
            if pd.api.types.is_numeric_dtype(dtype):
                analysis['numeric_features'].append(col)
                feature_type = 'numeric'
            elif pd.api.types.is_datetime64_any_dtype(dtype):
                analysis['datetime_features'].append(col)
                feature_type = 'datetime'
            else:
                analysis['categorical_features'].append(col)
                feature_type = 'categorical'
            
            # Check for high cardinality (>50 unique values for categorical)
            if feature_type == 'categorical' and nunique > 50:
                analysis['high_cardinality_features'].append(col)
            
            # Check for constant features
            if nunique == 1:
                analysis['constant_features'].append(col)
            
            # Store metadata
            analysis['feature_types'][col] = {
                'type': feature_type,
                'dtype': str(dtype),
                'unique_values': int(nunique),
                'missing_percentage': round(df[col].isnull().sum() / len(df) * 100, 2)
            }
        
        self.feature_metadata = analysis
        
        # Log summary
        logger.info(f"Total features: {analysis['total_features']}")
        logger.info(f"Numeric features: {len(analysis['numeric_features'])}")
        logger.info(f"Categorical features: {len(analysis['categorical_features'])}")
        logger.info(f"Datetime features: {len(analysis['datetime_features'])}")
        
        if analysis['high_cardinality_features']:
            logger.warning(f"High cardinality features: {analysis['high_cardinality_features']}")
        
        if analysis['constant_features']:
            logger.warning(f"Constant features (will be dropped): {analysis['constant_features']}")
        
        return analysis
    
    def basic_feature_selection(self, 
                                df: pd.DataFrame, 
                                target_column: str,
                                drop_constant: bool = True,
                                drop_high_missing: bool = True,
                                missing_threshold: float = 0.5) -> pd.DataFrame:
        """
        Basic feature selection (drop constant and high missing features)
        
        Args:
            df: Input DataFrame
            target_column: Target column name
            drop_constant: Whether to drop constant features
            drop_high_missing: Whether to drop features with high missing rate
            missing_threshold: Threshold for dropping features (0-1)
            
        Returns:
            Processed DataFrame
        """
        logger.info("Performing basic feature selection...")
        
        df_processed = df.copy()
        features = [col for col in df.columns if col != target_column]
        dropped_features = []
        
        for col in features:
            # Drop constant features
            if drop_constant and df[col].nunique() == 1:
                df_processed = df_processed.drop(columns=[col])
                dropped_features.append(f"{col} (constant)")
                continue
            
            # Drop high missing features
            if drop_high_missing:
                missing_rate = df[col].isnull().sum() / len(df)
                if missing_rate > missing_threshold:
                    df_processed = df_processed.drop(columns=[col])
                    dropped_features.append(f"{col} (missing: {missing_rate:.2%})")
        
        if dropped_features:
            logger.info(f"Dropped {len(dropped_features)} features:")
            for feat in dropped_features:
                logger.info(f"  - {feat}")
        else:
            logger.info("No features dropped")
        
        return df_processed
    
    def get_feature_groups(self) -> Dict[str, List[str]]:
        """
        Get feature groups by type
        
        Returns:
            Dictionary of feature groups
        """
        if not self.feature_metadata:
            logger.warning("Feature metadata not available. Run analyze_features first.")
            return {}
        
        return {
            'numeric': self.feature_metadata['numeric_features'],
            'categorical': self.feature_metadata['categorical_features'],
            'datetime': self.feature_metadata['datetime_features']
        }
    
    def save_feature_metadata(self, filepath: str) -> None:
        """
        Save feature metadata to JSON
        
        Args:
            filepath: Output file path
        """
        from .utils import save_json
        
        save_json(self.feature_metadata, filepath)
        logger.info(f"Saved feature metadata to {filepath}")
    
    def suggest_autogluon_params(self, df: pd.DataFrame, target_column: str) -> Dict[str, Any]:
        """
        Suggest AutoGluon parameters based on data characteristics
        
        Args:
            df: Input DataFrame
            target_column: Target column name
            
        Returns:
            Suggested parameters
        """
        if not self.feature_metadata:
            self.analyze_features(df, target_column)
        
        suggestions = {}
        
        # Suggest eval_metric based on task type
        # This will be overridden by config if specified
        
        # Suggest time_limit based on data size
        n_rows = len(df)
        n_features = self.feature_metadata['total_features']
        
        if n_rows < 1000 and n_features < 20:
            suggestions['suggested_time_limit'] = 300  # 5 minutes
        elif n_rows < 10000 and n_features < 50:
            suggestions['suggested_time_limit'] = 600  # 10 minutes
        else:
            suggestions['suggested_time_limit'] = 1200  # 20 minutes
        
        logger.info(f"Suggested AutoGluon parameters: {suggestions}")
        
        return suggestions
