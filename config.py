
"""
Configuration module for the text classification system.
Contains all configuration parameters and settings.
"""

import os
from pathlib import Path

class Config:
    """Configuration class for the system"""
    
    # Paths
    BASE_DIR = Path(__file__).parent
    DATA_DIR = BASE_DIR / 'data'
    RAW_DATA_DIR = DATA_DIR / 'raw'
    PROCESSED_DATA_DIR = DATA_DIR / 'processed'
    MODELS_DIR = BASE_DIR / 'models'
    REPORTS_DIR = BASE_DIR / 'reports'
    
    # Data parameters
    RANDOM_SEED = 42
    TEST_SIZE = 0.2
    VALIDATION_SIZE = 0.1
    
    # Text preprocessing
    REMOVE_STOPWORDS = True
    USE_STEMMING = False
    USE_LEMMATIZATION = True
    MIN_WORD_LENGTH = 2
    MAX_WORD_LENGTH = 30
    
    # Feature extraction
    MAX_FEATURES = 10000
    NGRAM_RANGE = (1, 2)
    MIN_DF = 2
    MAX_DF = 0.8
    
    # Model parameters
    NAIVE_BAYES_ALPHA = 1.0
    SVM_C = 1.0
    SVM_KERNEL = 'linear'
    LOGISTIC_REGRESSION_C = 1.0
    LOGISTIC_REGRESSION_MAX_ITER = 1000
    
    # XGBoost parameters
    XGBOOST_PARAMS = {
        'n_estimators': 100,
        'max_depth': 6,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42,
        'eval_metric': 'mlogloss'
    }
    
    # LightGBM parameters
    LIGHTGBM_PARAMS = {
        'n_estimators': 100,
        'learning_rate': 0.1,
        'num_leaves': 31,
        'random_state': 42,
        'verbose': -1
    }
    
    # Evaluation
    CV_FOLDS = 5
    METRICS = ['accuracy', 'precision', 'recall', 'f1_weighted']
    
    # Logging
    LOG_LEVEL = 'INFO'
    SAVE_MODELS = True
    SAVE_REPORTS = True

    @classmethod
    def create_directories(cls):
        """Create all necessary directories"""
        directories = [
            cls.DATA_DIR,
            cls.RAW_DATA_DIR,
            cls.PROCESSED_DATA_DIR,
            cls.MODELS_DIR,
            cls.REPORTS_DIR,
            cls.REPORTS_DIR / 'figures'
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)