#!/usr/bin/env python3
"""
Main pipeline orchestrator for AutoML system
"""

import os
import sys
import argparse
import pandas as pd
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src import (
    DataLoader,
    FeatureEngineer,
    ModelTrainer,
    ModelEvaluator,
    MLflowTracker,
    OverfittingAnalyzer,
    setup_logging,
    ensure_dir,
    load_config,
)

from src.utils import save_json


def run_automl_pipeline(
    data_path: str,
    target_column: str,
    config_path: str = "configs/config.yaml",
    run_name: str = None,
):
    """
    Run end-to-end AutoML pipeline

    Args:
        data_path: Path to input data file
        target_column: Name of target column
        config_path: Path to configuration file
        run_name: Optional name for MLflow run
    """
    # Load configuration
    config = load_config(config_path)

    # Setup logging
    logger = setup_logging(
        log_level=config["logging"]["level"], log_file=config["logging"].get("log_file")
    )

    logger.info("=" * 80)
    logger.info("AutoML Pipeline Started")
    logger.info("=" * 80)
    logger.info(f"Data: {data_path}")
    logger.info(f"Target: {target_column}")
    logger.info(f"Config: {config_path}")

    # Create output directories
    ensure_dir(config["data"]["processed_data_dir"])
    ensure_dir(config["data"]["results_dir"])
    if config["visualization"]["enabled"]:
        ensure_dir(config["visualization"]["output_dir"])

    # ===========================
    # 1. Data Loading
    # ===========================
    logger.info("\n" + "=" * 80)
    logger.info("Step 1: Data Loading and Quality Checks")
    logger.info("=" * 80)

    data_loader = DataLoader(config)
    df = data_loader.load_data(data_path, target_column=target_column)

    # Quality checks
    quality_report = data_loader.check_data_quality(df)
    logger.info(f"Data quality report: {quality_report}")
    save_json(
        quality_report, f"{config['data']['results_dir']}/data_quality_report.json"
    )

    # Detect task type
    task_type = data_loader.detect_task_type(df, target_column)

    # Check for imbalanced data
    class_distribution = data_loader.handle_imbalanced_data(df, target_column)

    # ===========================
    # 2. Feature Engineering
    # ===========================
    logger.info("\n" + "=" * 80)
    logger.info("Step 2: Feature Engineering")
    logger.info("=" * 80)

    feature_engineer = FeatureEngineer(config)
    feature_analysis = feature_engineer.analyze_features(df, target_column)

    # Save feature metadata
    feature_engineer.save_feature_metadata(
        f"{config['data']['results_dir']}/feature_metadata.json"
    )

    # Basic feature selection (optional)
    if config["feature_engineering"].get("feature_selection", {}).get("enabled", True):
        df = feature_engineer.basic_feature_selection(
            df,
            target_column,
            drop_constant=config["feature_engineering"]["feature_selection"][
                "drop_constant"
            ],
            drop_high_missing=config["feature_engineering"]["feature_selection"][
                "drop_high_missing"
            ],
            missing_threshold=config["feature_engineering"]["feature_selection"][
                "missing_threshold"
            ],
        )

    # ===========================
    # 3. Data Splitting
    # ===========================
    logger.info("\n" + "=" * 80)
    logger.info("Step 3: Data Splitting")
    logger.info("=" * 80)

    train_data, val_data, test_data = data_loader.split_data(
        df,
        target_column=target_column,
        test_size=config["data"]["test_size"],
        val_size=config["data"]["val_size"],
        random_state=config["data"]["random_state"],
        stratify=config["data"]["stratify"],
    )

    # Save processed data
    data_paths = data_loader.save_processed_data(
        train_data, val_data, test_data, config["data"]["processed_data_dir"]
    )

    # ===========================
    # 4. MLflow Setup
    # ===========================
    logger.info("\n" + "=" * 80)
    logger.info("Step 4: MLflow Experiment Tracking Setup")
    logger.info("=" * 80)

    mlflow_tracker = MLflowTracker(config)
    run_id = mlflow_tracker.start_run(run_name=run_name)

    # Log configuration and data info
    mlflow_tracker.log_params(
        {
            "task_type": task_type,
            "target_column": target_column,
            "train_size": len(train_data),
            "val_size": len(val_data),
            "test_size": len(test_data),
            "n_features": len(train_data.columns) - 1,
            **config["autogluon"],
        }
    )

    mlflow_tracker.set_tags(
        {
            **config["mlflow"]["tags"],
            "task_type": task_type,
            "data_file": os.path.basename(data_path),
        }
    )

    # ===========================
    # 5. Model Training
    # ===========================
    logger.info("\n" + "=" * 80)
    logger.info("Step 5: Model Training with AutoGluon")
    logger.info("=" * 80)

    model_trainer = ModelTrainer(config, task_type)

    # Train model
    logger.info("Training model...")
    predictor = model_trainer.train(
        train_data=train_data,
        target_column=target_column,
        tuning_data=val_data if config["autogluon"]["use_tuning_data"] else None,
        model_path=config["data"]["model_output_dir"],
        presets=config["autogluon"]["presets"],
        time_limit=config["autogluon"]["time_limit"],
        hyperparameters=config["autogluon"]["hyperparameters"],
        excluded_model_types=config["autogluon"]["excluded_model_types"],
        infer_limit=config["autogluon"]["infer_limit"],
        verbosity=config["autogluon"]["verbosity"],
    )

    # Save model artifacts
    model_artifacts = model_trainer.save_artifacts(config["data"]["results_dir"])

    # ===========================
    # 6. Model Evaluation
    # ===========================
    logger.info("\n" + "=" * 80)
    logger.info("Step 6: Model Evaluation")
    logger.info("=" * 80)

    evaluator = ModelEvaluator(task_type)

    # Get predictions
    y_test = test_data[target_column]
    X_test = test_data.drop(columns=[target_column])
    y_pred = model_trainer.predict(X_test)

    # Get probabilities for classification
    y_pred_proba = None
    if "classification" in task_type:
        y_pred_proba = model_trainer.predict_proba(X_test)

    # Evaluate
    metrics = evaluator.evaluate(y_test, y_pred, y_pred_proba)

    # Save metrics
    save_json(metrics, f"{config['data']['results_dir']}/test_metrics.json")

    # Log to MLflow
    mlflow_tracker.log_metrics(metrics)

    # Classification report
    if "classification" in task_type:
        classification_report = evaluator.generate_classification_report(y_test, y_pred)

        # Save report
        with open(
            f"{config['data']['results_dir']}/classification_report.txt", "w"
        ) as f:
            f.write(classification_report)

    # ===========================
    # 7. Visualizations
    # ===========================
    if config["visualization"]["enabled"]:
        logger.info("\n" + "=" * 80)
        logger.info("Step 7: Generating Visualizations")
        logger.info("=" * 80)

        plot_dir = config["visualization"]["output_dir"]

        # Feature importance
        feature_importance = model_trainer.get_feature_importance(test_data)
        fi_plot_path = evaluator.plot_feature_importance(
            feature_importance, f"{plot_dir}/feature_importance.png"
        )
        mlflow_tracker.log_artifact(fi_plot_path, "plots")

        # Task-specific plots
        if "classification" in task_type:
            # Confusion matrix
            cm_plot_path = evaluator.plot_confusion_matrix(
                y_test, y_pred, f"{plot_dir}/confusion_matrix.png"
            )
            mlflow_tracker.log_artifact(cm_plot_path, "plots")

            # Normalized confusion matrix
            cm_norm_plot_path = evaluator.plot_confusion_matrix(
                y_test,
                y_pred,
                f"{plot_dir}/confusion_matrix_normalized.png",
                normalize=True,
            )
            mlflow_tracker.log_artifact(cm_norm_plot_path, "plots")
        else:
            # Regression plots
            reg_plot_path = evaluator.plot_regression_results(
                y_test, y_pred, f"{plot_dir}/regression_results.png"
            )
            mlflow_tracker.log_artifact(reg_plot_path, "plots")

        # Model comparison
        leaderboard = model_trainer.get_leaderboard()
        comparison_plot_path = evaluator.compare_models(
            leaderboard, f"{plot_dir}/model_comparison.png"
        )
        mlflow_tracker.log_artifact(comparison_plot_path, "plots")

    # ===========================
    # 8. Save to MLflow
    # ===========================
    logger.info("\n" + "=" * 80)
    logger.info("Step 8: Saving Artifacts to MLflow")
    logger.info("=" * 80)

    # Log model
    mlflow_tracker.log_model(config["data"]["model_output_dir"])

    # Log artifacts
    mlflow_tracker.log_artifact(
        f"{config['data']['results_dir']}/data_quality_report.json"
    )
    mlflow_tracker.log_artifact(
        f"{config['data']['results_dir']}/feature_metadata.json"
    )
    mlflow_tracker.log_artifact(f"{config['data']['results_dir']}/test_metrics.json")
    mlflow_tracker.log_artifact(model_artifacts["leaderboard"])
    if "feature_importance" in model_artifacts:
        mlflow_tracker.log_artifact(model_artifacts["feature_importance"])

    # Register model (optional)
    if config["mlflow"]["enable_model_registry"]:
        model_name = (
            config["mlflow"]["registered_model_name"] or f"automl_{task_type}_model"
        )
        mlflow_tracker.register_model(
            config["data"]["model_output_dir"],
            model_name,
            tags={"task_type": task_type},
        )

    # End run
    mlflow_tracker.end_run(status="FINISHED")

    # ===========================
    # 9. Overfitting Analysis
    # ===========================
    if config.get("overfitting_analysis", {}).get("enabled", False):
        logger.info("\n" + "=" * 80)
        logger.info("Step 9: Overfitting Analysis (Validation vs Test)")
        logger.info("=" * 80)

        oa_cfg = config["overfitting_analysis"]
        metrics_list = oa_cfg.get("metrics")
        analyzer = OverfittingAnalyzer(
            task_type=task_type,
            metrics=metrics_list,
            gap_threshold=oa_cfg.get("gap_threshold", 0.05),
            n_bootstrap=oa_cfg.get("n_bootstrap", 200),
            random_state=config["data"].get("random_state"),
            top_k_models=oa_cfg.get("top_k_models", 10),
        )

        leaderboard = model_trainer.get_leaderboard()
        results_df = analyzer.analyze(
            predictor=predictor,
            leaderboard=leaderboard,
            val_df=val_data,
            test_df=test_data,
            target_column=target_column,
        )

        # Save reports
        out_dir = oa_cfg.get("output_dir", f"{config['data']['results_dir']}/overfitting")
        report_paths = analyzer.save_reports(results_df, out_dir)

        # Plots
        plot_paths = analyzer.generate_plots(results_df, out_dir)

        # Log to MLflow
        for p in list(report_paths.values()) + list(plot_paths.values()):
            mlflow_tracker.log_artifact(p, artifact_path="overfitting")

        # Log summary stats as params
        try:
            n_flagged = int(results_df["overfit_flag"].sum())
            avg_gap = float(results_df["gap"].mean())
            mlflow_tracker.log_params({
                "overfit_n_flagged": n_flagged,
                "overfit_avg_gap": avg_gap,
            })
        except Exception:
            pass

    # ===========================
    # Summary
    # ===========================
    logger.info("\n" + "=" * 80)
    logger.info("AutoML Pipeline Completed Successfully!")
    logger.info("=" * 80)
    logger.info(f"Task Type: {task_type}")
    logger.info(f"MLflow Run ID: {run_id}")
    logger.info(f"Model saved to: {config['data']['model_output_dir']}")
    logger.info(f"Results saved to: {config['data']['results_dir']}")

    # Print best model info
    leaderboard = model_trainer.get_leaderboard()
    best_model = leaderboard.iloc[0]
    logger.info(f"\nBest Model: {best_model['model']}")
    logger.info(f"Validation Score: {best_model['score_val']:.4f}")

    # Print test metrics
    logger.info("\nTest Set Performance:")
    for metric_name, value in metrics.items():
        if metric_name != "confusion_matrix":
            logger.info(f"  {metric_name}: {value:.4f}")

    logger.info("\n" + "=" * 80)

    return {
        "predictor": predictor,
        "metrics": metrics,
        "overfitting": report_paths if config.get("overfitting_analysis", {}).get("enabled", False) else None,
        "run_id": run_id,
        "task_type": task_type,
    }


def main():
    """
    Main entry point
    """
    parser = argparse.ArgumentParser(description="AutoML Pipeline with AutoGluon")
    parser.add_argument(
        "--data", type=str, required=True, help="Path to input data file"
    )
    parser.add_argument("--target", type=str, required=True, help="Target column name")
    parser.add_argument(
        "--config", type=str, default="configs/config.yaml", help="Path to config file"
    )
    parser.add_argument("--run-name", type=str, default=None, help="MLflow run name")

    args = parser.parse_args()

    # Run pipeline
    try:
        results = run_automl_pipeline(
            data_path=args.data,
            target_column=args.target,
            config_path=args.config,
            run_name=args.run_name,
        )

        print("\n✅ AutoML pipeline completed successfully!")
        print(f"📊 MLflow Run ID: {results['run_id']}")
        print(f"🎯 Task Type: {results['task_type']}")

    except Exception as e:
        print(f"\n❌ Pipeline failed with error: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
