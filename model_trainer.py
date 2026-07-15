
"""
Model training module for multi-class text classification.
"""

import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import Dict, Any, Tuple, Optional, List
import logging
import joblib
from pathlib import Path

from config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelTrainer:
    """
    Class for training and managing multiple classification models.
    """
    
    def __init__(self, config: Config):
        """
        Initialize the model trainer.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.best_accuracy = 0
        self.model_performance = {}
        
    def create_models(self) -> Dict[str, Any]:
        """
        Create dictionary of machine learning models.
        
        Returns:
            Dictionary of model objects
        """
        models = {
            'Naive Bayes': MultinomialNB(alpha=self.config.NAIVE_BAYES_ALPHA),
            'SVM': SVC(kernel=self.config.SVM_KERNEL, 
                      C=self.config.SVM_C,
                      random_state=self.config.RANDOM_SEED,
                      probability=True),
            'Logistic Regression': LogisticRegression(
                C=self.config.LOGISTIC_REGRESSION_C,
                max_iter=self.config.LOGISTIC_REGRESSION_MAX_ITER,
                random_state=self.config.RANDOM_SEED,
                multi_class='multinomial',
                solver='lbfgs'
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=self.config.RANDOM_SEED,
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=self.config.RANDOM_SEED
            ),
            'XGBoost': XGBClassifier(**self.config.XGBOOST_PARAMS),
            'LightGBM': LGBMClassifier(
                n_estimators=100,
                learning_rate=0.1,
                num_leaves=31,
                random_state=self.config.RANDOM_SEED
            ),
            'MLP': MLPClassifier(
                hidden_layer_sizes=(100, 50),
                activation='relu',
                solver='adam',
                max_iter=500,
                random_state=self.config.RANDOM_SEED
            )
        }
        
        self.models = models
        return models
    
    def train_models(self, X_train: np.ndarray, y_train: np.ndarray,
                    models: Optional[Dict[str, Any]] = None,
                    cv_folds: int = None) -> Dict[str, Dict]:
        """
        Train all models and evaluate with cross-validation.
        
        Args:
            X_train: Training features
            y_train: Training labels
            models: Dictionary of models to train (uses all if None)
            cv_folds: Number of cross-validation folds
            
        Returns:
            Dictionary of model performances
        """
        if models is None:
            models = self.create_models()
        
        if cv_folds is None:
            cv_folds = self.config.CV_FOLDS
        
        self.model_performance = {}
        
        logger.info(f"Training {len(models)} models with {cv_folds}-fold CV...")
        
        for name, model in models.items():
            logger.info(f"Training {name}...")
            
            try:
                # Cross-validation scores
                cv_scores = cross_val_score(
                    model, X_train, y_train, 
                    cv=cv_folds, 
                    scoring='accuracy',
                    n_jobs=-1
                )
                
                mean_cv_accuracy = cv_scores.mean()
                std_cv_accuracy = cv_scores.std()
                
                # Train on full training data
                model.fit(X_train, y_train)
                
                # Store performance
                self.model_performance[name] = {
                    'model': model,
                    'cv_mean': mean_cv_accuracy,
                    'cv_std': std_cv_accuracy
                }
                
                logger.info(f"{name} - CV Accuracy: {mean_cv_accuracy:.4f} (+/- {std_cv_accuracy:.4f})")
                
                # Update best model
                if mean_cv_accuracy > self.best_accuracy:
                    self.best_accuracy = mean_cv_accuracy
                    self.best_model = model
                    self.best_model_name = name
                    
            except Exception as e:
                logger.error(f"Error training {name}: {e}")
                continue
        
        logger.info(f"\nBest model: {self.best_model_name} with accuracy: {self.best_accuracy:.4f}")
        
        return self.model_performance
    
    def train_deep_learning_model(self, X_train: np.ndarray, y_train: np.ndarray,
                                 X_val: np.ndarray, y_val: np.ndarray,
                                 num_classes: int, 
                                 embedding_dim: int = 300,
                                 max_sequence_length: int = 100,
                                 epochs: int = 10,
                                 batch_size: int = 32) -> keras.Model:
        """
        Train a deep learning model using TensorFlow/Keras.
        
        Args:
            X_train: Training features (dense or sparse)
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            num_classes: Number of output classes
            embedding_dim: Dimension of embeddings
            max_sequence_length: Maximum sequence length
            epochs: Number of training epochs
            batch_size: Batch size
            
        Returns:
            Trained Keras model
        """
        logger.info("Training deep learning model...")
        
        # Convert sparse to dense if needed
        if hasattr(X_train, 'toarray'):
            X_train_dense = X_train.toarray()
            X_val_dense = X_val.toarray()
        else:
            X_train_dense = X_train
            X_val_dense = X_val
        
        # One-hot encode labels
        y_train_onehot = tf.keras.utils.to_categorical(y_train, num_classes)
        y_val_onehot = tf.keras.utils.to_categorical(y_val, num_classes)
        
        # Build model
        model = keras.Sequential([
            layers.Dense(512, activation='relu', input_shape=(X_train_dense.shape[1],)),
            layers.Dropout(self.config.DL_DROPOUT),
            layers.Dense(256, activation='relu'),
            layers.Dropout(self.config.DL_DROPOUT),
            layers.Dense(128, activation='relu'),
            layers.Dropout(self.config.DL_DROPOUT),
            layers.Dense(num_classes, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Train model
        history = model.fit(
            X_train_dense, y_train_onehot,
            validation_data=(X_val_dense, y_val_onehot),
            epochs=epochs,
            batch_size=batch_size,
            verbose=1
        )
        
        # Store in models
        self.models['Deep Learning'] = model
        self.model_performance['Deep Learning'] = {
            'model': model,
            'history': history
        }
        
        logger.info("Deep learning model training complete")
        
        return model
    
    def train_bert_model(self, X_train: List[str], y_train: np.ndarray,
                        X_val: List[str], y_val: np.ndarray,
                        num_classes: int, epochs: int = 3) -> Any:
        """
        Train a BERT-based model using Hugging Face Transformers.
        
        Args:
            X_train: Training texts
            y_train: Training labels
            X_val: Validation texts
            y_val: Validation labels
            num_classes: Number of output classes
            epochs: Number of training epochs
            
        Returns:
            Trained model
        """
        logger.info("Training BERT model...")
        
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            from transformers import TrainingArguments, Trainer
            from datasets import Dataset
            
            # Load BERT tokenizer and model
            model_name = 'bert-base-uncased'
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            # Tokenize datasets
            def tokenize_function(texts):
                return tokenizer(
                    texts, 
                    padding='max_length',
                    truncation=True,
                    max_length=128,
                    return_tensors='pt'
                )
            
            # Create datasets
            train_dataset = Dataset.from_dict({
                'text': X_train,
                'label': y_train
            })
            
            val_dataset = Dataset.from_dict({
                'text': X_val,
                'label': y_val
            })
            
            # Tokenize
            train_dataset = train_dataset.map(
                lambda x: tokenize_function(x['text']), 
                batched=True
            )
            val_dataset = val_dataset.map(
                lambda x: tokenize_function(x['text']), 
                batched=True
            )
            
            # Load model
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=num_classes
            )
            
            # Training arguments
            training_args = TrainingArguments(
                output_dir='./results',
                num_train_epochs=epochs,
                per_device_train_batch_size=16,
                per_device_eval_batch_size=16,
                warmup_steps=500,
                weight_decay=0.01,
                logging_dir='./logs',
                logging_steps=10,
                evaluation_strategy="epoch",
                save_strategy="epoch",
                load_best_model_at_end=True
            )
            
            # Trainer
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                tokenizer=tokenizer
            )
            
            # Train
            trainer.train()
            
            # Store model
            self.models['BERT'] = model
            self.model_performance['BERT'] = {
                'model': model,
                'trainer': trainer
            }
            
            logger.info("BERT model training complete")
            return model
            
        except ImportError:
            logger.warning("Transformers library not available. Skipping BERT training.")
            return None
    
    def hyperparameter_tuning(self, X_train: np.ndarray, y_train: np.ndarray,
                            model_name: str = 'Logistic Regression',
                            param_grid: Optional[Dict] = None) -> Any:
        """
        Perform hyperparameter tuning using GridSearchCV.
        
        Args:
            X_train: Training features
            y_train: Training labels
            model_name: Name of the model to tune
            param_grid: Parameter grid for search
            
        Returns:
            Best model from grid search
        """
        logger.info(f"Performing hyperparameter tuning for {model_name}")
        
        if model_name not in self.models:
            self.create_models()
        
        base_model = self.models.get(model_name)
        if base_model is None:
            raise ValueError(f"Model {model_name} not found")
        
        # Default parameter grids
        default_params = {
            'Logistic Regression': {
                'C': [0.1, 1.0, 10.0],
                'solver': ['lbfgs', 'liblinear']
            },
            'SVM': {
                'C': [0.1, 1.0, 10.0],
                'kernel': ['linear', 'rbf']
            },
            'Random Forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 20]
            },
            'XGBoost': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1, 0.3]
            }
        }
        
        if param_grid is None:
            param_grid = default_params.get(model_name, {})
        
        if not param_grid:
            logger.warning(f"No parameter grid for {model_name}. Using default.")
            return base_model
        
        # Grid search
        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv=self.config.CV_FOLDS,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        logger.info(f"Best parameters: {grid_search.best_params_}")
        logger.info(f"Best CV accuracy: {grid_search.best_score_:.4f}")
        
        # Update model
        self.models[f'{model_name}_tuned'] = grid_search.best_estimator_
        
        return grid_search.best_estimator_
    
    def evaluate_models(self, X_test: np.ndarray, y_test: np.ndarray,
                       models: Optional[Dict[str, Any]] = None) -> Dict[str, Dict]:
        """
        Evaluate trained models on test data.
        
        Args:
            X_test: Test features
            y_test: Test labels
            models: Dictionary of models to evaluate (uses all if None)
            
        Returns:
            Dictionary of evaluation metrics
        """
        if models is None:
            models = {k: v['model'] for k, v in self.model_performance.items() if 'model' in v}
        
        results = {}
        logger.info("\nEvaluating models on test data...")
        
        for name, model in models.items():
            try:
                # Make predictions
                if hasattr(model, 'predict'):
                    y_pred = model.predict(X_test)
                else:
                    # Deep learning models
                    if hasattr(model, 'predict'):
                        y_pred_proba = model.predict(X_test)
                        y_pred = np.argmax(y_pred_proba, axis=1)
                    else:
                        continue
                
                # Calculate metrics
                accuracy = accuracy_score(y_test, y_pred)
                report = classification_report(y_test, y_pred, output_dict=True)
                
                results[name] = {
                    'accuracy': accuracy,
                    'classification_report': report,
                    'predictions': y_pred
                }
                
                logger.info(f"{name}: Accuracy = {accuracy:.4f}")
                
                # Update best model on test set
                if accuracy > self.best_accuracy:
                    self.best_accuracy = accuracy
                    self.best_model = model
                    self.best_model_name = name
                    
            except Exception as e:
                logger.error(f"Error evaluating {name}: {e}")
                continue
        
        logger.info(f"\nBest model on test set: {self.best_model_name} with accuracy: {self.best_accuracy:.4f}")
        
        return results
    
    def save_model(self, model: Any, model_name: str, 
                  filepath: Optional[Path] = None) -> None:
        """
        Save a trained model to disk.
        
        Args:
            model: Trained model
            model_name: Name of the model
            filepath: Path to save the model
        """
        if filepath is None:
            filepath = self.config.MODELS_DIR / f'{model_name}.pkl'
        
        # Handle different model types
        if hasattr(model, 'save'):  # TensorFlow/Keras models
            model.save(filepath)
        elif hasattr(model, 'save_model'):  # Transformers models
            model.save_pretrained(filepath)
        else:  # Scikit-learn models
            joblib.dump(model, filepath)
        
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: Path) -> Any:
        """
        Load a model from disk.
        
        Args:
            filepath: Path to the model file
            
        Returns:
            Loaded model
        """
        logger.info(f"Loading model from {filepath}")
        
        try:
            # Try to load as Keras model
            model = keras.models.load_model(filepath)
            return model
        except:
            pass
        
        try:
            # Try to load as joblib
            model = joblib.load(filepath)
            return model
        except:
            pass
        
        raise ValueError(f"Unable to load model from {filepath}")