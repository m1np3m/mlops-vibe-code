"""
Overfitting analysis module: compares validation vs test metrics per model
and generates summary reports and visualizations.
"""

from typing import Dict, Any, List, Optional, Tuple
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger("automl_system.overfitting_analyzer")


class OverfittingAnalyzer:
    """
    Computes validation vs test metric gaps per model and flags overfitting.
    Supports multiple metrics, bootstrap significance testing, and plots.
    """

    def __init__(
        self,
        task_type: str,
        metrics: Optional[List[str]] = None,
        gap_threshold: float = 0.05,
        n_bootstrap: int = 200,
        random_state: Optional[int] = None,
        top_k_models: int = 10,
    ) -> None:
        self.task_type = task_type
        self.gap_threshold = gap_threshold
        self.n_bootstrap = n_bootstrap
        self.random_state = random_state
        self.top_k_models = top_k_models
        self.rng = np.random.default_rng(random_state)

        if metrics is None:
            if "classification" in task_type:
                self.metrics = ["accuracy", "f1_weighted", "roc_auc"]
            else:
                self.metrics = ["rmse", "mae", "r2"]
        else:
            self.metrics = metrics

    # ---------------------- Metric Utilities ----------------------
    def _compute_classification_metrics(
        self,
        y_true: pd.Series,
        y_pred: pd.Series,
        y_pred_proba: Optional[pd.DataFrame],
    ) -> Dict[str, float]:
        from sklearn.metrics import (
            accuracy_score,
            f1_score,
            roc_auc_score,
        )

        out: Dict[str, float] = {}
        if "accuracy" in self.metrics:
            out["accuracy"] = float(accuracy_score(y_true, y_pred))

        if "f1" in self.metrics or "f1_weighted" in self.metrics:
            avg = "weighted" if "f1_weighted" in self.metrics else "binary"
            # For multiclass, average must be one of ['micro','macro','weighted']
            if avg == "binary" and len(pd.Series(y_true).unique()) > 2:
                avg = "weighted"
            out["f1_weighted" if avg == "weighted" else "f1"] = float(
                f1_score(y_true, y_pred, average=avg)
            )

        if "roc_auc" in self.metrics and y_pred_proba is not None:
            try:
                if y_pred_proba.ndim == 1 or y_pred_proba.shape[1] == 1:
                    # Binary probability for positive class
                    out["roc_auc"] = float(roc_auc_score(y_true, y_pred_proba))
                else:
                    # Multiclass one-vs-rest
                    out["roc_auc"] = float(
                        roc_auc_score(
                            y_true,
                            y_pred_proba,
                            multi_class="ovr",
                            average="weighted",
                        )
                    )
            except Exception as e:
                logger.warning(f"ROC AUC computation failed: {e}")
        return out

    def _compute_regression_metrics(
        self, y_true: pd.Series, y_pred: pd.Series
    ) -> Dict[str, float]:
        from sklearn.metrics import (
            mean_squared_error,
            mean_absolute_error,
            r2_score,
        )

        out: Dict[str, float] = {}
        if "rmse" in self.metrics:
            out["rmse"] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        if "mae" in self.metrics:
            out["mae"] = float(mean_absolute_error(y_true, y_pred))
        if "r2" in self.metrics:
            out["r2"] = float(r2_score(y_true, y_pred))
        return out

    def _metric_direction(self, metric: str) -> str:
        """
        Return 'higher' if higher is better, 'lower' otherwise.
        """
        if metric in {"rmse", "mae"}:
            return "lower"
        return "higher"

    # ---------------------- Core Analysis ----------------------
    def _predict_for_model(
        self,
        predictor,
        X: pd.DataFrame,
        model_name: Optional[str] = None,
        proba: bool = False,
    ) -> pd.DataFrame:
        if proba:
            return predictor.predict_proba(X, model=model_name)
        else:
            return predictor.predict(X, model=model_name)

    def _compute_metrics_for_dataset(
        self,
        predictor,
        df: pd.DataFrame,
        target_column: str,
        model_name: Optional[str],
    ) -> Dict[str, float]:
        y_true = df[target_column]
        X = df.drop(columns=[target_column])

        y_pred = self._predict_for_model(predictor, X, model_name, proba=False)
        y_pred_proba = None
        if "classification" in self.task_type:
            try:
                y_pred_proba = self._predict_for_model(
                    predictor, X, model_name, proba=True
                )
            except Exception:
                y_pred_proba = None

        if "classification" in self.task_type:
            return self._compute_classification_metrics(y_true, y_pred, y_pred_proba)
        else:
            return self._compute_regression_metrics(y_true, y_pred)

    def _bootstrap_pvalue(
        self,
        predictor,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        target_column: str,
        model_name: str,
        metric: str,
    ) -> float:
        """
        Bootstrap p-value for H0: gap <= 0 vs H1: gap > 0 (overfitting).
        Returns the proportion of bootstrap samples where gap <= 0.
        """
        try:
            val_idx = np.arange(len(val_df))
            test_idx = np.arange(len(test_df))
            gaps: List[float] = []

            for _ in range(self.n_bootstrap):
                vb = self.rng.choice(val_idx, size=len(val_idx), replace=True)
                tb = self.rng.choice(test_idx, size=len(test_idx), replace=True)
                val_b = val_df.iloc[vb]
                test_b = test_df.iloc[tb]

                m_val = self._compute_metrics_for_dataset(
                    predictor, val_b, target_column, model_name
                ).get(metric)
                m_test = self._compute_metrics_for_dataset(
                    predictor, test_b, target_column, model_name
                ).get(metric)
                if m_val is None or m_test is None:
                    continue
                gap = m_val - m_test
                gaps.append(float(gap))

            if not gaps:
                return float("nan")
            # One-sided p-value: P(gap <= 0)
            pval = float(np.mean(np.array(gaps) <= 0.0))
            return pval
        except Exception as e:
            logger.warning(f"Bootstrap p-value failed for {model_name}/{metric}: {e}")
            return float("nan")

    def analyze(
        self,
        predictor,
        leaderboard: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        target_column: str,
    ) -> pd.DataFrame:
        """
        Compute per-model, per-metric validation/test scores, gaps, and flags.
        """
        # Select top-k models by validation score where available
        if "score_val" in leaderboard.columns:
            lb_sorted = leaderboard.sort_values("score_val", ascending=False)
        else:
            lb_sorted = leaderboard
        models = list(lb_sorted["model"].head(self.top_k_models))

        records: List[Dict[str, Any]] = []
        for model_name in models:
            # Compute metrics for val and test
            val_metrics = self._compute_metrics_for_dataset(
                predictor, val_df, target_column, model_name
            )
            test_metrics = self._compute_metrics_for_dataset(
                predictor, test_df, target_column, model_name
            )

            for metric in self.metrics:
                val_score = val_metrics.get(metric)
                test_score = test_metrics.get(metric)
                if val_score is None or test_score is None:
                    continue

                gap = float(val_score - test_score)
                # Gap % relative to |val| for higher-is-better; for lower-is-better use test/val sign
                direction = self._metric_direction(metric)
                if direction == "higher":
                    gap_pct = float(gap / (abs(val_score) + 1e-12))
                else:
                    # For lower-is-better, invert so positive gap indicates potential overfit
                    # Here val_score - test_score > 0 means test is worse (higher error)
                    gap_pct = float(gap / (abs(val_score) + 1e-12))

                overfit = bool(gap > self.gap_threshold)

                pval = self._bootstrap_pvalue(
                    predictor, val_df, test_df, target_column, model_name, metric
                )

                records.append(
                    {
                        "model": model_name,
                        "metric": metric,
                        "val_score": float(val_score),
                        "test_score": float(test_score),
                        "gap": gap,
                        "gap_pct": gap_pct,
                        "overfit_flag": overfit,
                        "p_value": pval,
                    }
                )

        results_df = pd.DataFrame.from_records(records)
        return results_df

    # ---------------------- Visualization & Reporting ----------------------
    def _ensure_dir(self, path: str) -> None:
        from .utils import ensure_dir
        ensure_dir(path)

    def generate_plots(self, results_df: pd.DataFrame, output_dir: str) -> Dict[str, str]:
        self._ensure_dir(output_dir)
        paths: Dict[str, str] = {}
        if results_df.empty:
            return paths

        # Primary metric: first in list
        primary_metric = self.metrics[0]
        df_primary = results_df[results_df["metric"] == primary_metric]

        # 1) Bar chart of gap per model (primary metric)
        plt.figure(figsize=(12, 6))
        order = df_primary.sort_values("gap", ascending=False)
        plt.bar(order["model"], order["gap"])
        plt.xticks(rotation=45, ha="right")
        plt.ylabel("Gap (val - test)")
        plt.title(f"Validation-Test Gap per Model ({primary_metric})")
        plt.tight_layout()
        p1 = f"{output_dir}/overfitting_gap_bar_{primary_metric}.png"
        plt.savefig(p1, dpi=150, bbox_inches="tight")
        plt.close()
        paths["gap_bar"] = p1

        # 2) Scatter: val vs test (primary metric)
        plt.figure(figsize=(8, 8))
        plt.scatter(df_primary["val_score"], df_primary["test_score"], alpha=0.8)
        mmin = float(min(df_primary["val_score"].min(), df_primary["test_score"].min()))
        mmax = float(max(df_primary["val_score"].max(), df_primary["test_score"].max()))
        plt.plot([mmin, mmax], [mmin, mmax], "r--", label="y=x")
        plt.xlabel(f"Validation {primary_metric}")
        plt.ylabel(f"Test {primary_metric}")
        plt.title(f"Validation vs Test ({primary_metric})")
        plt.legend()
        plt.tight_layout()
        p2 = f"{output_dir}/overfitting_val_vs_test_{primary_metric}.png"
        plt.savefig(p2, dpi=150, bbox_inches="tight")
        plt.close()
        paths["val_vs_test"] = p2

        # 3) Histogram of gaps (primary metric)
        plt.figure(figsize=(10, 6))
        sns.histplot(df_primary["gap"], bins=20, kde=True)
        plt.axvline(self.gap_threshold, color="r", linestyle="--", label="threshold")
        plt.xlabel("Gap (val - test)")
        plt.title(f"Distribution of Gaps ({primary_metric})")
        plt.legend()
        plt.tight_layout()
        p3 = f"{output_dir}/overfitting_gap_hist_{primary_metric}.png"
        plt.savefig(p3, dpi=150, bbox_inches="tight")
        plt.close()
        paths["gap_hist"] = p3

        # 4) Heatmap of gaps across metrics
        pivot = results_df.pivot_table(
            index="model", columns="metric", values="gap", aggfunc="mean"
        )
        plt.figure(figsize=(12, max(6, 0.5 * len(pivot))))
        sns.heatmap(pivot, annot=True, fmt=".3f", cmap="coolwarm", center=0)
        plt.title("Gap Heatmap (val - test) across metrics")
        plt.tight_layout()
        p4 = f"{output_dir}/overfitting_gap_heatmap.png"
        plt.savefig(p4, dpi=150, bbox_inches="tight")
        plt.close()
        paths["gap_heatmap"] = p4

        return paths

    def save_reports(self, results_df: pd.DataFrame, output_dir: str) -> Dict[str, str]:
        self._ensure_dir(output_dir)
        paths: Dict[str, str] = {}
        csv_path = f"{output_dir}/overfitting_summary.csv"
        json_path = f"{output_dir}/overfitting_summary.json"
        md_path = f"{output_dir}/overfitting_summary.md"

        results_df.to_csv(csv_path, index=False)
        paths["csv"] = csv_path

        from .utils import save_json
        save_json(results_df.to_dict(orient="records"), json_path)
        paths["json"] = json_path

        # Markdown summary
        try:
            flagged = results_df[results_df["overfit_flag"]]
            top_flagged = flagged.sort_values("gap", ascending=False).head(10)
            lines: List[str] = []
            lines.append("# Overfitting Analysis Summary\n")
            lines.append(f"Total models analyzed: {results_df['model'].nunique()}\n")
            lines.append(f"Metrics evaluated: {', '.join(self.metrics)}\n")
            lines.append(f"Gap threshold: {self.gap_threshold}\n")
            lines.append(f"Flagged overfitting entries: {len(flagged)}\n")
            lines.append("\n## Top Flagged (by gap)\n")
            lines.append("Model | Metric | Val | Test | Gap | Gap% | p-value\n")
            lines.append("---|---|---:|---:|---:|---:|---:\n")
            for _, r in top_flagged.iterrows():
                lines.append(
                    f"{r['model']}|{r['metric']}|{r['val_score']:.4f}|{r['test_score']:.4f}|{r['gap']:.4f}|{r['gap_pct']:.2%}|{r['p_value'] if pd.notna(r['p_value']) else 'NA'}\n"
                )
            with open(md_path, "w") as f:
                f.writelines(lines)
            paths["md"] = md_path
        except Exception as e:
            logger.warning(f"Failed to write Markdown summary: {e}")
        return paths

