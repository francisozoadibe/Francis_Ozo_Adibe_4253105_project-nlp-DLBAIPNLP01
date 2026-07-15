
"""
Evaluation module for assessing model performance with comprehensive metrics and visualizations.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                            f1_score, confusion_matrix, classification_report,
                            roc_curve, auc, roc_auc_score)
from sklearn.calibration import calibration_curve
from typing import Dict, List, Tuple, Optional, Any
import logging
from pathlib import Path

from config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Evaluator:
    """
    Class for evaluating classification models with comprehensive metrics and visualizations.
    """
    
    def __init__(self, config: Config):
        """
        Initialize the evaluator.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.metrics = {}
        self.results = {}
        
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                         y_pred_proba: Optional[np.ndarray] = None,
                         average: str = 'weighted') -> Dict[str, Any]:
        """
        Calculate comprehensive evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities
            average: Averaging method for multi-class
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
            'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average=average, zero_division=0)
        }
        
        # Add classification report
        metrics['classification_report'] = classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        )
        
        # Add confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
        
        # Add AUC if probabilities available
        if y_pred_proba is not None:
            try:
                n_classes = y_pred_proba.shape[1] if len(y_pred_proba.shape) > 1 else 2
                if n_classes == 2:
                    auc_score = roc_auc_score(y_true, y_pred_proba[:, 1])
                    metrics['auc'] = auc_score
                else:
                    auc_score = roc_auc_score(
                        y_true, y_pred_proba, 
                        multi_class='ovr', 
                        average=average
                    )
                    metrics['auc'] = auc_score
            except:
                pass
        
        return metrics
    
    def evaluate_all_models(self, models_predictions: Dict[str, Tuple[np.ndarray, np.ndarray]],
                           y_true: np.ndarray,
                           y_pred_proba: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, Dict]:
        """
        Evaluate multiple models.
        
        Args:
            models_predictions: Dictionary of model predictions
            y_true: True labels
            y_pred_proba: Dictionary of predicted probabilities
            
        Returns:
            Dictionary of metrics for each model
        """
        results = {}
        
        for model_name, (y_pred, _) in models_predictions.items():
            proba = y_pred_proba.get(model_name) if y_pred_proba else None
            results[model_name] = self.calculate_metrics(y_true, y_pred, proba)
        
        self.results = results
        return results
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                             labels: List[str], title: str = "Confusion Matrix",
                             figsize: Tuple[int, int] = (10, 8),
                             save_path: Optional[Path] = None) -> None:
        """
        Plot confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            labels: List of class labels
            title: Plot title
            figsize: Figure size
            save_path: Path to save the figure
        """
        cm = confusion_matrix(y_true, y_pred)
        cm_percentage = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Plot count matrix
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=labels, yticklabels=labels, ax=ax1)
        ax1.set_title(f'{title} (Counts)')
        ax1.set_xlabel('Predicted')
        ax1.set_ylabel('Actual')
        
        # Plot percentage matrix
        sns.heatmap(cm_percentage, annot=True, fmt='.1f', cmap='Blues',
                   xticklabels=labels, yticklabels=labels, ax=ax2)
        ax2.set_title(f'{title} (Percentages)')
        ax2.set_xlabel('Predicted')
        ax2.set_ylabel('Actual')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_roc_curves(self, y_true: np.ndarray, 
                        y_pred_proba_dict: Dict[str, np.ndarray],
                        labels: List[str],
                        figsize: Tuple[int, int] = (10, 8),
                        save_path: Optional[Path] = None) -> None:
        """
        Plot ROC curves for multiple models.
        
        Args:
            y_true: True labels
            y_pred_proba_dict: Dictionary of predicted probabilities for each model
            labels: Class labels
            figsize: Figure size
            save_path: Path to save the figure
        """
        plt.figure(figsize=figsize)
        
        n_classes = len(np.unique(y_true))
        
        if n_classes == 2:
            # Binary classification
            for model_name, y_pred_proba in y_pred_proba_dict.items():
                fpr, tpr, _ = roc_curve(y_true, y_pred_proba[:, 1])
                roc_auc = auc(fpr, tpr)
                plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.3f})')
        else:
            # Multi-class classification - use one-vs-rest
            colors = plt.cm.tab10(np.linspace(0, 1, min(n_classes, 10)))
            
            for idx, model_name in enumerate(y_pred_proba_dict.keys()):
                y_pred_proba = y_pred_proba_dict[model_name]
                for i in range(n_classes):
                    y_true_binary = (y_true == i).astype(int)
                    fpr, tpr, _ = roc_curve(y_true_binary, y_pred_proba[:, i])
                    roc_auc = auc(fpr, tpr)
                    if i == 0:
                        plt.plot(fpr, tpr, color=colors[idx % len(colors)], 
                                linestyle='-', label=f'{model_name} (AUC avg)')
                    else:
                        plt.plot(fpr, tpr, color=colors[idx % len(colors)], 
                                linestyle='--', alpha=0.3)
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves')
        plt.legend(loc='lower right')
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_precision_recall_curves(self, y_true: np.ndarray,
                                     y_pred_proba_dict: Dict[str, np.ndarray],
                                     labels: List[str],
                                     figsize: Tuple[int, int] = (10, 8),
                                     save_path: Optional[Path] = None) -> None:
        """
        Plot Precision-Recall curves for multiple models.
        
        Args:
            y_true: True labels
            y_pred_proba_dict: Dictionary of predicted probabilities for each model
            labels: Class labels
            figsize: Figure size
            save_path: Path to save the figure
        """
        from sklearn.metrics import precision_recall_curve
        
        plt.figure(figsize=figsize)
        
        n_classes = len(np.unique(y_true))
        
        if n_classes == 2:
            # Binary classification
            for model_name, y_pred_proba in y_pred_proba_dict.items():
                precision, recall, _ = precision_recall_curve(y_true, y_pred_proba[:, 1])
                plt.plot(recall, precision, label=model_name)
        else:
            # Multi-class - plot macro average
            for model_name, y_pred_proba in y_pred_proba_dict.items():
                # Compute average precision-recall curve
                precisions = []
                recalls = []
                
                for i in range(n_classes):
                    y_true_binary = (y_true == i).astype(int)
                    precision, recall, _ = precision_recall_curve(y_true_binary, y_pred_proba[:, i])
                    
                    # Interpolate to common recall points
                    common_recall = np.linspace(0, 1, 100)
                    interp_precision = np.interp(common_recall, recall[::-1], precision[::-1])
                    precisions.append(interp_precision)
                    recalls.append(common_recall)
                
                # Compute macro average
                avg_precision = np.mean(precisions, axis=0)
                plt.plot(recalls[0], avg_precision, label=model_name)
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curves')
        plt.legend(loc='lower left')
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_calibration_curves(self, y_true: np.ndarray,
                                y_pred_proba_dict: Dict[str, np.ndarray],
                                labels: List[str],
                                n_bins: int = 10,
                                figsize: Tuple[int, int] = (10, 8),
                                save_path: Optional[Path] = None) -> None:
        """
        Plot calibration curves for multiple models.
        
        Args:
            y_true: True labels
            y_pred_proba_dict: Dictionary of predicted probabilities for each model
            labels: Class labels
            n_bins: Number of bins for calibration curve
            figsize: Figure size
            save_path: Path to save the figure
        """
        plt.figure(figsize=figsize)
        
        n_classes = len(np.unique(y_true))
        
        if n_classes == 2:
            # Binary classification
            for model_name, y_pred_proba in y_pred_proba_dict.items():
                prob_true, prob_pred = calibration_curve(
                    y_true, y_pred_proba[:, 1], n_bins=n_bins
                )
                plt.plot(prob_pred, prob_true, marker='o', label=model_name)
        else:
            # Multi-class - plot for each class
            colors = plt.cm.tab10(np.linspace(0, 1, min(n_classes, 10)))
            
            for model_name, y_pred_proba in y_pred_proba_dict.items():
                for i in range(min(n_classes, 5)):  # Limit to 5 classes for readability
                    y_true_binary = (y_true == i).astype(int)
                    prob_true, prob_pred = calibration_curve(
                        y_true_binary, y_pred_proba[:, i], n_bins=n_bins
                    )
                    label = f'{model_name} - {labels[i] if i < len(labels) else i}'
                    plt.plot(prob_pred, prob_true, marker='o', 
                            color=colors[i % len(colors)], linestyle='-', label=label)
        
        plt.plot([0, 1], [0, 1], 'k--', label='Perfectly Calibrated')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.0])
        plt.xlabel('Mean Predicted Probability')
        plt.ylabel('Fraction of Positives')
        plt.title('Calibration Curves')
        plt.legend(loc='best')
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_performance_comparison(self, metrics_dict: Dict[str, Dict],
                                   figsize: Tuple[int, int] = (12, 8),
                                   save_path: Optional[Path] = None) -> None:
        """
        Plot performance comparison across models.
        
        Args:
            metrics_dict: Dictionary of model metrics
            figsize: Figure size
            save_path: Path to save the figure
        """
        # Extract metrics
        model_names = list(metrics_dict.keys())
        accuracies = [metrics_dict[name]['accuracy'] for name in model_names]
        precisions = [metrics_dict[name]['precision'] for name in model_names]
        recalls = [metrics_dict[name]['recall'] for name in model_names]
        f1_scores = [metrics_dict[name]['f1_score'] for name in model_names]
        
        x = np.arange(len(model_names))
        width = 0.2
        
        fig, ax = plt.subplots(figsize=figsize)
        
        bars1 = ax.bar(x - 1.5*width, accuracies, width, label='Accuracy', color='royalblue')
        bars2 = ax.bar(x - 0.5*width, precisions, width, label='Precision', color='forestgreen')
        bars3 = ax.bar(x + 0.5*width, recalls, width, label='Recall', color='coral')
        bars4 = ax.bar(x + 1.5*width, f1_scores, width, label='F1-Score', color='goldenrod')
        
        ax.set_xlabel('Models')
        ax.set_ylabel('Score')
        ax.set_title('Model Performance Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add value labels
        for bars in [bars1, bars2, bars3, bars4]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def generate_report(self, metrics_dict: Dict[str, Dict],
                       output_path: Optional[Path] = None) -> str:
        """
        Generate a comprehensive evaluation report.
        
        Args:
            metrics_dict: Dictionary of model metrics
            output_path: Path to save the report
            
        Returns:
            Report as string
        """
        report = []
        report.append("=" * 80)
        report.append("TEXT CLASSIFICATION MODEL EVALUATION REPORT")
        report.append("=" * 80)
        report.append("")
        
        # Model comparison
        report.append("MODEL PERFORMANCE COMPARISON")
        report.append("-" * 40)
        report.append(f"{'Model':<25} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        report.append("-" * 80)
        
        for model_name, metrics in metrics_dict.items():
            report.append(
                f"{model_name:<25} {metrics['accuracy']:<12.4f} "
                f"{metrics['precision']:<12.4f} {metrics['recall']:<12.4f} "
                f"{metrics['f1_score']:<12.4f}"
            )
        
        report.append("")
        
        # Best model
        best_model = max(metrics_dict.items(), key=lambda x: x[1]['accuracy'])
        report.append(f"BEST PERFORMING MODEL: {best_model[0]}")
        report.append(f"Accuracy: {best_model[1]['accuracy']:.4f}")
        report.append(f"F1-Score: {best_model[1]['f1_score']:.4f}")
        report.append("")
        
        # Detailed classification report for best model
        if 'classification_report' in best_model[1]:
            report.append("DETAILED CLASSIFICATION REPORT (Best Model)")
            report.append("-" * 40)
            
            clf_report = best_model[1]['classification_report']
            report.append(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
            report.append("-" * 60)
            
            for class_name, metrics in clf_report.items():
                if class_name not in ['accuracy', 'macro avg', 'weighted avg']:
                    report.append(
                        f"{class_name:<15} {metrics['precision']:<12.3f} "
                        f"{metrics['recall']:<12.3f} {metrics['f1-score']:<12.3f} "
                        f"{metrics['support']:<10}"
                    )
            
            report.append("-" * 60)
            report.append(
                f"{'weighted avg':<15} {clf_report['weighted avg']['precision']:<12.3f} "
                f"{clf_report['weighted avg']['recall']:<12.3f} "
                f"{clf_report['weighted avg']['f1-score']:<12.3f}"
            )
        
        report.append("")
        report.append("=" * 80)
        report.append("END OF REPORT")
        report.append("=" * 80)
        
        report_text = "\n".join(report)
        
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report_text)
            logger.info(f"Report saved to {output_path}")
        
        return report_text
    
    def evaluate_scenarios(self, models_predictions: Dict[str, Tuple[np.ndarray, np.ndarray]],
                           dataset_sizes: List[int], y_true: np.ndarray,
                           save_dir: Optional[Path] = None) -> Dict:
        """
        Evaluate models on different dataset sizes/scenarios.
        
        Args:
            models_predictions: Dictionary of model predictions for each scenario
            dataset_sizes: List of dataset sizes used
            y_true: True labels for each scenario
            save_dir: Directory to save results
            
        Returns:
            Dictionary of results for each scenario
        """
        scenario_results = {}
        
        for size in dataset_sizes:
            logger.info(f"Evaluating on dataset size: {size}")
            
            # Get predictions for this size
            size_predictions = models_predictions.get(size, {})
            if not size_predictions:
                continue
            
            # Evaluate each model
            results = {}
            for model_name, (y_pred, y_pred_proba) in size_predictions.items():
                metrics = self.calculate_metrics(y_true, y_pred, y_pred_proba)
                results[model_name] = metrics
            
            scenario_results[size] = results
            
            # Save results
            if save_dir:
                size_dir = save_dir / f'size_{size}'
                size_dir.mkdir(exist_ok=True)
                
                # Save report
                report_path = size_dir / 'report.txt'
                self.generate_report(results, report_path)
        
        return scenario_results