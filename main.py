
"""
Main application module for the text classification system.
"""

import sys
import logging
from pathlib import Path
import argparse
from datetime import datetime
import numpy as np
import pandas as pd

from config import Config
from data_loader import DataLoader
from preprocessor import TextPreprocessor
from feature_extractor import FeatureExtractor
from model_trainer import ModelTrainer
from evaluator import Evaluator
from classifier import DocumentClassifier
from utils import setup_logging, save_results

# Setup logging
setup_logging()

logger = logging.getLogger(__name__)

def run_experiment(dataset_type: str, model_names: list = None, 
                  test_scenarios: list = None, save_results: bool = True):
    """
    Run a complete experiment with the text classification system.
    
    Args:
        dataset_type: Type of dataset to use
        model_names: List of model names to train
        test_scenarios: List of dataset sizes to test
        save_results: Whether to save results
    """
    logger.info("=" * 80)
    logger.info("TEXT CLASSIFICATION SYSTEM EXPERIMENT")
    logger.info("=" * 80)
    logger.info(f"Started at: {datetime.now()}")
    
    # Initialize configuration
    config = Config()
    config.create_directories()
    
    # Step 1: Load data
    logger.info("\n" + "=" * 40)
    logger.info("STEP 1: DATA LOADING")
    logger.info("=" * 40)
    
    data_loader = DataLoader(config)
    
    if dataset_type == '20newsgroups':
        documents, labels, target_names = data_loader.load_20newsgroups()
    elif dataset_type == 'reuters':
        documents, labels, target_names = data_loader.load_reuters_dataset()
    else:
        logger.error(f"Unknown dataset type: {dataset_type}")
        sys.exit(1)
    
    # Split data
    data_loader.split_data(documents, labels, target_names)
    
    logger.info(f"Dataset: {dataset_type}")
    logger.info(f"Number of categories: {len(target_names)}")
    logger.info(f"Training samples: {len(data_loader.X_train)}")
    logger.info(f"Validation samples: {len(data_loader.X_val)}")
    logger.info(f"Test samples: {len(data_loader.X_test)}")
    
    # Step 2: Preprocess data
    logger.info("\n" + "=" * 40)
    logger.info("STEP 2: DATA PREPROCESSING")
    logger.info("=" * 40)
    
    preprocessor = TextPreprocessor(config)
    
    X_train_processed = preprocessor.preprocess_batch(data_loader.X_train)
    X_val_processed = preprocessor.preprocess_batch(data_loader.X_val)
    X_test_processed = preprocessor.preprocess_batch(data_loader.X_test)
    
    # Show sample of processed text
    if X_train_processed:
        logger.info(f"Sample processed text: {X_train_processed[0][:200]}...")
    
    # Step 3: Feature extraction
    logger.info("\n" + "=" * 40)
    logger.info("STEP 3: FEATURE EXTRACTION")
    logger.info("=" * 40)
    
    feature_extractor = FeatureExtractor(config)
    
    # Fit vectorizer on training data
    X_train_features = feature_extractor.fit_transform(X_train_processed, vectorizer_type='tfidf')
    X_val_features = feature_extractor.transform(X_val_processed)
    X_test_features = feature_extractor.transform(X_test_processed)
    
    logger.info(f"Feature matrix shape: {X_train_features.shape}")
    
    # Step 4: Model training
    logger.info("\n" + "=" * 40)
    logger.info("STEP 4: MODEL TRAINING")
    logger.info("=" * 40)
    
    trainer = ModelTrainer(config)
    
    # Create and train models
    if model_names is None:
        models = trainer.create_models()
    else:
        all_models = trainer.create_models()
        models = {name: all_models[name] for name in model_names if name in all_models}
    
    # Train with cross-validation
    performance = trainer.train_models(
        X_train_features, 
        data_loader.y_train,
        models=models
    )
    
    # Step 5: Model evaluation
    logger.info("\n" + "=" * 40)
    logger.info("STEP 5: MODEL EVALUATION")
    logger.info("=" * 40)
    
    evaluator = Evaluator(config)
    
    # Evaluate on test set
    test_results = trainer.evaluate_models(X_test_features, data_loader.y_test)
    
    # Step 6: Generate visualization and reports
    logger.info("\n" + "=" * 40)
    logger.info("STEP 6: VISUALIZATION & REPORTING")
    logger.info("=" * 40)
    
    # Plot confusion matrix for best model
    best_model_name = trainer.best_model_name
    best_model = trainer.best_model
    
    if best_model is not None:
        y_pred = best_model.predict(X_test_features)
        
        # Select fewer labels for visualization if too many
        vis_labels = target_names[:10] if len(target_names) > 10 else target_names
        
        evaluator.plot_confusion_matrix(
            data_loader.y_test, 
            y_pred,
            labels=vis_labels,
            title=f'Confusion Matrix - {best_model_name}',
            save_path=config.REPORTS_DIR / 'figures' / 'confusion_matrix.png'
        )
    
    # Plot performance comparison
    metrics_dict = {name: {'accuracy': res['accuracy'], 
                          'precision': res.get('precision', 0),
                          'recall': res.get('recall', 0),
                          'f1_score': res.get('f1_score', 0)}
                   for name, res in test_results.items()}
    
    evaluator.plot_performance_comparison(
        metrics_dict,
        save_path=config.REPORTS_DIR / 'figures' / 'performance_comparison.png'
    )
    
    # Generate report
    report_path = config.REPORTS_DIR / 'performance_report.txt'
    evaluator.generate_report(test_results, report_path)
    
    # Step 7: Test scenarios (different dataset sizes)
    if test_scenarios:
        logger.info("\n" + "=" * 40)
        logger.info("STEP 7: SCENARIO TESTING")
        logger.info("=" * 40)
        
        scenario_results = {}
        
        for size in test_scenarios:
            logger.info(f"\nTesting with {size} samples...")
            
            # Subsample training data
            if size < len(data_loader.X_train):
                indices = np.random.choice(len(data_loader.X_train), size, replace=False)
                X_train_subset = X_train_features[indices]
                y_train_subset = data_loader.y_train[indices]
            else:
                X_train_subset = X_train_features
                y_train_subset = data_loader.y_train
            
            # Train models on subset
            subset_models = {}
            for name, model in models.items():
                if name != 'Deep Learning':  # Skip deep learning for scenarios
                    model_copy = model.__class__(**model.get_params())
                    model_copy.fit(X_train_subset, y_train_subset)
                    subset_models[name] = model_copy
            
            # Evaluate
            subset_predictions = {}
            for name, model in subset_models.items():
                y_pred = model.predict(X_test_features)
                subset_predictions[name] = (y_pred, None)
            
            # Store results
            scenario_results[size] = {
                'predictions': subset_predictions,
                'y_true': data_loader.y_test
            }
            
            # Evaluate scenario
            scenario_eval = evaluator.evaluate_all_models(
                {k: (v[0], None) for k, v in subset_predictions.items()},
                data_loader.y_test
            )
            
            logger.info(f"Results for {size} samples:")
            for name, metrics in scenario_eval.items():
                logger.info(f"  {name}: Accuracy = {metrics['accuracy']:.4f}")
    
    # Step 8: Save results
    if save_results:
        logger.info("\n" + "=" * 40)
        logger.info("STEP 8: SAVING RESULTS")
        logger.info("=" * 40)
        
        # Save best model
        if best_model is not None:
            trainer.save_model(best_model, best_model_name, 
                             config.MODELS_DIR / 'best_model.pkl')
        
        # Save vectorizer
        feature_extractor.save_vectorizer(config.MODELS_DIR / 'vectorizer.pkl')
        
        # Save target names
        import joblib
        joblib.dump(target_names, config.MODELS_DIR / 'target_names.pkl')
        
        # Save results summary
        summary = {
            'dataset': dataset_type,
            'best_model': best_model_name,
            'best_accuracy': float(trainer.best_accuracy),
            'test_results': {k: {'accuracy': float(v['accuracy'])} 
                           for k, v in test_results.items()},
            'target_names': target_names,
            'config': vars(config)
        }
        
        save_results(summary, config.REPORTS_DIR / 'results_summary.json')
    
    logger.info("\n" + "=" * 80)
    logger.info("EXPERIMENT COMPLETED SUCCESSFULLY!")
    logger.info(f"Completed at: {datetime.now()}")
    logger.info("=" * 80)
    
    return best_model_name, trainer.best_accuracy, test_results

def main():
    """
    Main entry point for the text classification system.
    """
    parser = argparse.ArgumentParser(description='Text Classification System')
    parser.add_argument('--dataset', type=str, default='20newsgroups',
                       choices=['20newsgroups', 'reuters', 'custom'],
                       help='Dataset to use')
    parser.add_argument('--models', type=str, nargs='+',
                       help='Models to train (default: all)')
    parser.add_argument('--scenarios', type=int, nargs='+',
                       default=[100, 500, 1000, 2000],
                       help='Dataset sizes for scenario testing')
    parser.add_argument('--no-save', action='store_false',
                       dest='save_results',
                       help='Disable saving results')
    
    args = parser.parse_args()
    
    # Run experiment
    run_experiment(
        dataset_type=args.dataset,
        model_names=args.models,
        test_scenarios=args.scenarios,
        save_results=args.save_results
    )

if __name__ == "__main__":
    main()