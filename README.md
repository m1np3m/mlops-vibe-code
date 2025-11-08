# AutoML System with AutoGluon & MLflow 

A production-ready, comprehensive AutoML system built with AutoGluon and MLflow for automated machine learning workflows. This system handles the complete ML pipeline from data ingestion to model deployment with experiment tracking.

![AutoML System](https://img.shields.io/badge/AutoML-AutoGluon-blue)
![MLflow](https://img.shields.io/badge/Tracking-MLflow-orange)
![Python](https://img.shields.io/badge/Python-3.8%2B-green)

## 🚀 Features

### Core Capabilities
- **Multi-Format Data Support**: CSV, Parquet, and JSON file formats
- **Automatic Task Detection**: Binary classification, multi-class classification, and regression
- **Data Quality Checks**: Automatic detection of missing values, duplicates, and data issues
- **Smart Feature Engineering**: Leverages AutoGluon's built-in feature processing with custom enhancements
- **Model Training**: AutoGluon's powerful ensemble methods with configurable presets
- **Comprehensive Evaluation**: Multiple metrics, confusion matrices, feature importance, and visualizations
- **Experiment Tracking**: Complete MLflow integration with model registry
- **Production-Ready**: Clean, modular, extensible architecture

### Key Highlights
✅ **Zero-Configuration Start**: Works out-of-the-box with sensible defaults  
✅ **Flexible Configuration**: YAML-based config for easy customization  
✅ **Automatic Handling**: Task detection, imbalanced data, feature selection  
✅ **Rich Visualizations**: Feature importance, confusion matrices, regression plots  
✅ **MLflow Integration**: Track all experiments, parameters, metrics, and models  
✅ **Model Registry**: Automatic model registration for deployment  

## 📁 Project Structure

```
automl_system/
├── data/
│   ├── raw/              # Raw input data
│   ├── processed/        # Processed train/val/test splits
│   └── features/         # Feature metadata
├── src/
│   ├── __init__.py       # Package initialization
│   ├── data_loader.py    # Data ingestion & quality checks
│   ├── feature_engineering.py  # Feature analysis & processing
│   ├── model_trainer.py  # AutoGluon model training
│   ├── evaluator.py      # Model evaluation & metrics
│   ├── mlflow_tracker.py # MLflow experiment tracking
│   └── utils.py          # Helper functions
├── configs/
│   └── config.yaml       # Configuration file
├── mlruns/               # MLflow tracking data
├── models/               # Trained models
├── results/              # Evaluation results & plots
├── main.py               # Main pipeline orchestrator
├── demo_housing.py       # Housing price demo
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## 🔧 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone or navigate to the project directory:**
```bash
cd /home/ubuntu/automl_system
```

2. **Create a virtual environment (recommended):**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

**Note**: AutoGluon may take several minutes to install as it includes many ML frameworks.

## 🎯 Quick Start

### Run the Housing Price Demo

The easiest way to get started is to run the included demo:

```bash
python demo_housing.py
```

This will:
1. Download the California Housing dataset
2. Run the complete AutoML pipeline
3. Train multiple models and select the best
4. Generate evaluation metrics and visualizations
5. Track everything in MLflow

### View Results in MLflow

After running the demo, start the MLflow UI:

```bash
mlflow ui
```

Then open http://localhost:5000 in your browser to explore:
- All experiment runs
- Parameters and metrics
- Model artifacts
- Visualizations

## 📖 Usage

### Basic Usage

Run the AutoML pipeline on your own data:

```bash
python main.py --data path/to/your/data.csv --target target_column_name
```

### Custom Configuration

Create a custom config file or modify `configs/config.yaml`:

```bash
python main.py \
    --data data/raw/mydata.csv \
    --target price \
    --config configs/my_config.yaml \
    --run-name my_experiment
```

### Python API

Use the system programmatically:

```python
from main import run_automl_pipeline

results = run_automl_pipeline(
    data_path='data/mydata.csv',
    target_column='target',
    config_path='configs/config.yaml',
    run_name='my_experiment'
)

# Access results
predictor = results['predictor']
metrics = results['metrics']
task_type = results['task_type']

# Make predictions
predictions = predictor.predict(new_data)
```

## ⚙️ Configuration

The system is configured via `configs/config.yaml`. Key sections:

### AutoGluon Settings

```yaml
autogluon:
  presets: "best_quality"  # Options: best_quality, high_quality, medium_quality
  time_limit: 600          # Training time in seconds
  eval_metric: null        # Auto-detect or specify: roc_auc, accuracy, rmse, etc.
  verbosity: 2             # 0-4: Silent to Debug
```

### Available Presets

| Preset | Description | Speed | Accuracy | Use Case |
|--------|-------------|-------|----------|----------|
| `best_quality` | Highest accuracy | Slow | Highest | Production models |
| `high_quality` | Great accuracy | Medium | High | Most use cases |
| `medium_quality` | Balanced | Fast | Good | Quick experiments |
| `optimize_for_deployment` | Fast inference | Medium | Good | Real-time serving |

### Evaluation Metrics

**Classification:**
- `accuracy` - Overall accuracy
- `roc_auc` - Area under ROC curve (default for binary)
- `f1`, `f1_weighted` - F1 scores
- `precision`, `recall` - Precision and recall

**Regression:**
- `rmse` - Root Mean Squared Error (default)
- `mae` - Mean Absolute Error
- `r2` - R-squared score
- `mape` - Mean Absolute Percentage Error

### Data Configuration

```yaml
data:
  test_size: 0.2           # Test set proportion
  val_size: 0.1            # Validation set proportion
  stratify: true           # Stratified split for classification
  drop_high_missing_features: true
  missing_threshold: 0.5   # Drop features with >50% missing
```

### MLflow Configuration

```yaml
mlflow:
  tracking_uri: "./mlruns"
  experiment_name: "automl_experiment"
  enable_model_registry: true
```

## 📊 Outputs

After running the pipeline, you'll find:

### Results Directory (`results/`)
- `data_quality_report.json` - Data quality metrics
- `feature_metadata.json` - Feature analysis
- `test_metrics.json` - Model evaluation metrics
- `leaderboard.csv` - Model comparison
- `feature_importance.csv` - Feature importance scores
- `classification_report.txt` - Detailed classification metrics (for classification)

### Plots Directory (`results/plots/`)
- `feature_importance.png` - Top features visualization
- `confusion_matrix.png` - Confusion matrix (classification)
- `confusion_matrix_normalized.png` - Normalized confusion matrix
- `regression_results.png` - Predicted vs Actual + Residuals (regression)
- `model_comparison.png` - Model performance comparison
 - `overfitting_gap_bar_<metric>.png` - Validation-Test gap per model (bar)
 - `overfitting_val_vs_test_<metric>.png` - Validation vs Test scatter
 - `overfitting_gap_hist_<metric>.png` - Gap distribution histogram
 - `overfitting_gap_heatmap.png` - Heatmap of gaps across metrics

### Models Directory (`models/`)
- Complete AutoGluon model artifacts
- Can be loaded with `TabularPredictor.load()`

## 🔬 Advanced Usage

### Exclude Specific Model Types

```yaml
autogluon:
  excluded_model_types: ['KNN', 'NN_TORCH']  # Exclude slow models
```

Available models: `KNN`, `NN_TORCH`, `NN_MXNET`, `GBM`, `CAT`, `XGB`, `RF`, `XT`, `LR`, `AG_AUTOMM`

### Custom Hyperparameters

```yaml
autogluon:
  hyperparameters: 
    GBM: {}
    CAT: {}
    XGB: {}
    RF: {'n_estimators': 300}
```

Or use presets:
```yaml
autogluon:
  hyperparameters: "very_light"  # Options: very_light, light, default, heavy
```

### Inference Time Limits

For production deployments with latency requirements:

```yaml
autogluon:
  infer_limit: 0.00005  # 0.05ms per row
```

### Using Your Own Data

#### CSV Format
```python
import pandas as pd

# Prepare your data
df = pd.read_csv('mydata.csv')

# Run pipeline
from main import run_automl_pipeline
results = run_automl_pipeline(
    data_path='mydata.csv',
    target_column='target'
)
```

#### Parquet or JSON
The system auto-detects format from file extension:

```bash
python main.py --data data.parquet --target target_col
python main.py --data data.json --target target_col
```

## 🧪 Model Evaluation

### Classification Metrics

The system automatically computes:
- **Accuracy**: Overall correctness
- **Precision**: Positive prediction accuracy
- **Recall**: True positive detection rate
- **F1 Score**: Harmonic mean of precision and recall
- **ROC AUC**: Area under ROC curve
- **Confusion Matrix**: Classification breakdown

### Regression Metrics

- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **R² Score**: Coefficient of determination
- **MAPE**: Mean Absolute Percentage Error (when applicable)

### Feature Importance

AutoGluon provides feature importance through permutation importance, showing which features contribute most to predictions.

## 🔄 Loading and Using Trained Models

```python
from autogluon.tabular import TabularPredictor
import pandas as pd

# Load the trained model
predictor = TabularPredictor.load('models/autogluon_model/')

# Make predictions
new_data = pd.read_csv('new_data.csv')
predictions = predictor.predict(new_data)

# Get prediction probabilities (classification)
probabilities = predictor.predict_proba(new_data)

# Get feature importance
feature_importance = predictor.feature_importance(new_data)
```

## 📈 Experiment Tracking with MLflow

### View All Runs

```bash
mlflow ui
# Open http://localhost:5000
```

### Compare Experiments

In the MLflow UI:
1. Select multiple runs
2. Click "Compare"
3. View side-by-side metrics, parameters, and plots

### Model Registry

Best models are automatically registered:
- View in MLflow UI → Models
- Transition stages: None → Staging → Production
- Track model versions and lineage

### Programmatic Access

```python
import mlflow

# Load a specific run
run = mlflow.get_run("run_id")
metrics = run.data.metrics
params = run.data.params

# Load a registered model
model = mlflow.pyfunc.load_model("models:/model_name/production")
predictions = model.predict(data)
```

## 🛠️ Extending the System

### Add Custom Preprocessing

Edit `src/feature_engineering.py`:

```python
def custom_feature_transform(self, df):
    # Add your custom transformations
    df['new_feature'] = df['feature1'] * df['feature2']
    return df
```

### Add Custom Metrics

Edit `src/evaluator.py`:

```python
def custom_metric(self, y_true, y_pred):
    # Add your custom metric
    score = your_metric_function(y_true, y_pred)
    return score
```

### Add Custom Models

AutoGluon supports custom models:

```python
from autogluon.tabular import TabularPredictor

predictor = TabularPredictor(label='target')
predictor.fit(
    train_data,
    hyperparameters={'CUSTOM': custom_model_dict}
)
```

## 🐛 Troubleshooting

### Common Issues

**Issue**: `ModuleNotFoundError: No module named 'autogluon'`  
**Solution**: Install AutoGluon: `pip install autogluon.tabular`

**Issue**: Out of memory during training  
**Solution**: Reduce `time_limit` or use a lighter preset:
```yaml
autogluon:
  presets: "medium_quality"
  time_limit: 300
```

**Issue**: Training takes too long  
**Solution**: Use faster preset or exclude slow models:
```yaml
autogluon:
  presets: "medium_quality"
  excluded_model_types: ['NN_TORCH', 'KNN']
```

**Issue**: MLflow UI not starting  
**Solution**: Check if port 5000 is available: `mlflow ui --port 5001`

### Getting Help

1. Check AutoGluon documentation: https://auto.gluon.ai/
2. MLflow documentation: https://mlflow.org/docs/latest/index.html
3. Check logs in console output
4. Review `results/` directory for detailed reports

## 📚 Additional Resources

### AutoGluon Resources
- [AutoGluon Documentation](https://auto.gluon.ai/stable/index.html)
- [Tutorials](https://auto.gluon.ai/stable/tutorials/index.html)
- [API Reference](https://auto.gluon.ai/stable/api/index.html)

### MLflow Resources
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [Tracking Guide](https://mlflow.org/docs/latest/tracking.html)
- [Model Registry](https://mlflow.org/docs/latest/model-registry.html)

## 🎓 Example Workflows

### Workflow 1: Quick Experiment

```bash
# Quick 5-minute experiment
python main.py \
    --data data.csv \
    --target price \
    --run-name quick_test
```

Then modify `config.yaml`:
```yaml
autogluon:
  presets: "medium_quality"
  time_limit: 300
```

### Workflow 2: Production Model

```bash
# High-quality production model
python main.py \
    --data large_dataset.csv \
    --target conversion \
    --run-name production_v1
```

With config:
```yaml
autogluon:
  presets: "best_quality"
  time_limit: 3600  # 1 hour
  infer_limit: 0.0001  # Fast inference
```

### Workflow 3: Hyperparameter Tuning

Use separate tuning data:
```yaml
autogluon:
  use_tuning_data: true
  hyperparameters: "heavy"
  time_limit: 1800
```

## 🤝 Contributing

This system is designed to be extensible. To add features:

1. Follow the existing code structure
2. Add appropriate logging
3. Update configuration schema if needed
4. Document your changes in code and README

## 📄 License

This project is provided as-is for educational and commercial use.

## 🙏 Acknowledgments

Built with:
- [AutoGluon](https://auto.gluon.ai/) - AutoML framework
- [MLflow](https://mlflow.org/) - Experiment tracking
- [scikit-learn](https://scikit-learn.org/) - ML utilities
- [pandas](https://pandas.pydata.org/) - Data manipulation

---

## 📧 Support

For issues and questions:
1. Check this README
2. Review AutoGluon and MLflow documentation
3. Check MLflow UI for run details
4. Review log files and console output

---

**Happy AutoML-ing! 🚀**
### Overfitting Analysis

Enable validation vs test gap analysis and significance testing:

```yaml
overfitting_analysis:
  enabled: true
  metrics: ["accuracy", "f1_weighted", "roc_auc"]  # classification default
  gap_threshold: 0.05
  n_bootstrap: 200
  top_k_models: 10
  output_dir: "results/overfitting"
```

Outputs:
- `overfitting_summary.csv|json|md` with val/test per-model scores, gaps, gap%, p-values, and flags.
- 4 plots under `results/overfitting/` to visualize gaps and generalization.

Interpretation:
- Gap ≈ 0: Good generalization
- Gap > 0.05: Potential overfitting (validation better than test)
- Gap < 0: Validation harder or robust generalization
