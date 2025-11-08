# Quick Start Guide

## 🚀 Get Started in 3 Steps

### Step 1: Install Dependencies

```bash
cd /home/ubuntu/automl_system
pip install -r requirements.txt
```

**Note**: AutoGluon installation may take 5-10 minutes.

### Step 2: Run the Demo

```bash
python demo_housing.py
```

This will:
- Download the California Housing dataset
- Train multiple ML models
- Generate evaluation metrics and plots
- Track everything in MLflow

### Step 3: View Results

**View MLflow UI:**
```bash
mlflow ui
# Open http://localhost:5000 in browser
```

**View Generated Plots:**
```bash
ls results/plots/
```

**Check Model Performance:**
```bash
cat results/test_metrics.json
```

---

## 📊 Using Your Own Data

### Option 1: Command Line

```bash
python main.py --data path/to/your/data.csv --target target_column
```

### Option 2: Python API

```python
from main import run_automl_pipeline

results = run_automl_pipeline(
    data_path='mydata.csv',
    target_column='target',
    run_name='my_experiment'
)

# Get trained model
predictor = results['predictor']

# Make predictions
predictions = predictor.predict(new_data)
```

---

## ⚙️ Customize Configuration

Edit `configs/config.yaml`:

### Quick Experiment (5 minutes)
```yaml
autogluon:
  presets: "medium_quality"
  time_limit: 300
```

### Production Model (1 hour)
```yaml
autogluon:
  presets: "best_quality"
  time_limit: 3600
```

### Exclude Slow Models
```yaml
autogluon:
  excluded_model_types: ['NN_TORCH', 'KNN']
```

### Detect Overfitting (Validation vs Test)
```yaml
overfitting_analysis:
  enabled: true
  gap_threshold: 0.05
  n_bootstrap: 200
  output_dir: "results/overfitting"
```

Check outputs:
```bash
ls results/overfitting/
cat results/overfitting/overfitting_summary.md
```

---

## 📈 Common Workflows

### Workflow 1: Quick Test
```bash
# 5-minute quick test
python main.py --data data.csv --target price --run-name quick_test
```

### Workflow 2: Compare Presets
Run with different presets and compare in MLflow:
```bash
# Medium quality
python main.py --data data.csv --target price --run-name medium_preset
# Edit config to "best_quality"
python main.py --data data.csv --target price --run-name best_preset
# View comparison in MLflow UI
mlflow ui
```

### Workflow 3: Production Deployment
```python
from autogluon.tabular import TabularPredictor

# Load trained model
predictor = TabularPredictor.load('models/autogluon_model/')

# Make predictions
predictions = predictor.predict(new_data)
probabilities = predictor.predict_proba(new_data)  # For classification
```

---

## 🎯 Expected Outputs

After running the pipeline, you'll find:

```
automl_system/
├── data/
│   ├── processed/
│   │   ├── train.csv
│   │   ├── val.csv
│   │   └── test.csv
├── models/
│   └── autogluon_model/      # Trained model
├── results/
│   ├── data_quality_report.json
│   ├── feature_metadata.json
│   ├── test_metrics.json
│   ├── leaderboard.csv
│   ├── feature_importance.csv
│   └── plots/
│       ├── feature_importance.png
│       ├── confusion_matrix.png
│       └── model_comparison.png
└── mlruns/                    # MLflow tracking data
```

---

## 🐛 Troubleshooting

### Installation Issues

**Problem**: AutoGluon installation fails  
**Solution**: Install in a fresh virtual environment:
```bash
python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Runtime Issues

**Problem**: Out of memory  
**Solution**: Reduce time limit or use lighter preset:
```yaml
autogluon:
  presets: "medium_quality"
  time_limit: 300
```

**Problem**: Training too slow  
**Solution**: Exclude slow models:
```yaml
autogluon:
  excluded_model_types: ['NN_TORCH', 'KNN']
```

### MLflow Issues

**Problem**: MLflow UI doesn't start  
**Solution**: Use different port:
```bash
mlflow ui --port 5001
```

---

## 📚 Learn More

- **Full Documentation**: See [README.md](README.md)
- **Configuration Options**: See [configs/config.yaml](configs/config.yaml)
- **AutoGluon Docs**: https://auto.gluon.ai/
- **MLflow Docs**: https://mlflow.org/docs/latest/

---

## 🎓 Next Steps

1. ✅ Run the demo
2. ✅ Try with your own data
3. ✅ Experiment with different configurations
4. ✅ Compare results in MLflow
5. ✅ Deploy the best model

**Happy AutoML-ing! 🚀**
