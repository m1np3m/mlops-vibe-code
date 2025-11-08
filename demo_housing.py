#!/usr/bin/env python3
"""
Demo script using California Housing dataset
Demonstrates the full AutoML pipeline workflow
"""

import os
import sys
import pandas as pd
from sklearn.datasets import fetch_california_housing

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from main import run_automl_pipeline
from src.utils import ensure_dir


def prepare_housing_data(output_path: str = "data/raw/housing.csv"):
    """
    Download and prepare California Housing dataset

    Args:
        output_path: Path to save the dataset

    Returns:
        Path to saved dataset
    """
    print("=" * 80)
    print("Preparing California Housing Dataset")
    print("=" * 80)

    # Ensure directory exists
    ensure_dir(os.path.dirname(output_path))

    # Load dataset
    print("Downloading California Housing dataset...")
    housing = fetch_california_housing(as_frame=True)

    # Combine features and target
    df = housing.frame

    print(f"Dataset shape: {df.shape}")
    print(f"Target column: {housing.target_names[0]}")
    print(f"\nFirst few rows:")
    print(df.head())

    print(f"\nDataset statistics:")
    print(df.describe())

    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"\n✅ Dataset saved to: {output_path}")

    return output_path, housing.target_names[0]


def run_demo(config_path: str = "configs/config.yaml"):
    """
    Run the housing price prediction demo

    Args:
        config_path: Path to configuration file
    """
    print("\n" + "=" * 80)
    print("AutoML System Demo - California Housing Price Prediction")
    print("=" * 80)
    print("\nThis demo will:")
    print("  1. Download the California Housing dataset")
    print("  2. Perform data quality checks and feature analysis")
    print("  3. Train multiple models using AutoGluon")
    print("  4. Evaluate model performance")
    print("  5. Generate visualizations")
    print("  6. Track everything in MLflow")
    print("\n" + "=" * 80)

    # Prepare data
    data_path, target_column = prepare_housing_data()

    # Run AutoML pipeline
    print("\n" + "=" * 80)
    print("Running AutoML Pipeline")
    print("=" * 80)

    results = run_automl_pipeline(
        data_path=data_path,
        target_column=target_column,
        config_path=config_path,
        run_name="housing_price_demo",
    )

    # Print summary
    print("\n" + "=" * 80)
    print("Demo Completed Successfully!")
    print("=" * 80)
    print(f"\n📊 Results Summary:")
    print(f"   - Task Type: {results['task_type']}")
    print(f"   - MLflow Run ID: {results['run_id']}")
    print(f"\n📈 Test Set Performance:")

    for metric_name, value in results["metrics"].items():
        if metric_name != "confusion_matrix":
            print(f"   - {metric_name}: {value:.4f}")

    print(f"\n📁 Outputs:")
    print(f"   - Model: models/autogluon_model/")
    print(f"   - Results: results/")
    print(f"   - Plots: results/plots/")
    print(f"   - MLflow UI: Run 'mlflow ui' to view experiments")

    print("\n" + "=" * 80)
    print("Next Steps:")
    print("=" * 80)
    print("1. View MLflow experiments:")
    print("   $ cd /home/ubuntu/automl_system")
    print("   $ mlflow ui")
    print("   Then open http://localhost:5000 in your browser")
    print("\n2. View generated plots:")
    print("   $ ls results/plots/")
    print("\n3. Check model leaderboard:")
    print("   $ cat results/leaderboard.csv")
    print("\n4. Use the trained model:")
    print("   from autogluon.tabular import TabularPredictor")
    print("   predictor = TabularPredictor.load('models/autogluon_model/')")
    print("   predictions = predictor.predict(new_data)")
    print("\n" + "=" * 80)


def main():
    """
    Main entry point for demo
    """
    import argparse

    parser = argparse.ArgumentParser(description="AutoML Housing Price Demo")
    parser.add_argument(
        "--config", type=str, default="configs/config.yaml", help="Path to config file"
    )

    args = parser.parse_args()

    try:
        run_demo(config_path=args.config)
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
