
"""
Document classifier module for making predictions on new documents.
"""

import numpy as np
from typing import List, Optional, Tuple
import logging
import joblib
from pathlib import Path

from config import Config
from preprocessor import TextPreprocessor
from feature_extractor import FeatureExtractor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocumentClassifier:
    """
    Class for classifying documents using trained models.
    """
    
    def __init__(self, config: Optional[Config] = None):
        """
        Initialize the classifier.
        
        Args:
            config: Configuration object
        """
        self.config = config or Config()
        self.preprocessor = TextPreprocessor(self.config)
        self.feature_extractor = FeatureExtractor(self.config)
        self.model = None
        self.vectorizer = None
        self.target_names = None
        
    def load_model(self, model_path: str, vectorizer_path: Optional[str] = None,
                  target_names_path: Optional[str] = None) -> None:
        """
        Load a trained model and associated components.
        
        Args:
            model_path: Path to the model file
            vectorizer_path: Path to the vectorizer file
            target_names_path: Path to the target names file
        """
        logger.info(f"Loading model from {model_path}")
        self.model = joblib.load(model_path)
        
        if vectorizer_path:
            self.feature_extractor.load_vectorizer(vectorizer_path)
            self.vectorizer = self.feature_extractor.vectorizer
        
        if target_names_path:
            self.target_names = joblib.load(target_names_path)
            
        logger.info("Model loaded successfully")
    
    def predict(self, text: str, return_proba: bool = False) -> str:
        """
        Predict the category of a single document.
        
        Args:
            text: Text document to classify
            return_proba: Whether to return probability scores
            
        Returns:
            Predicted category or (category, probabilities) tuple
        """
        if self.model is None:
            raise ValueError("No model loaded. Call load_model() first.")
        
        # Preprocess text
        processed_text = self.preprocessor.preprocess(text)
        
        # Extract features
        if self.vectorizer:
            features = self.vectorizer.transform([processed_text])
        else:
            features = self.feature_extractor.transform([processed_text])
        
        # Make prediction
        if hasattr(self.model, 'predict_proba') and return_proba:
            proba = self.model.predict_proba(features)[0]
            prediction = self.model.predict(features)[0]
            
            if self.target_names:
                return self.target_names[prediction], proba
            return f"Class_{prediction}", proba
        else:
            prediction = self.model.predict(features)[0]
            
            if self.target_names:
                return self.target_names[prediction]
            return f"Class_{prediction}"
    
    def predict_batch(self, texts: List[str], return_proba: bool = False) -> List:
        """
        Predict the categories of multiple documents.
        
        Args:
            texts: List of text documents to classify
            return_proba: Whether to return probability scores
            
        Returns:
            List of predicted categories or (category, probabilities) tuples
        """
        results = []
        for text in texts:
            result = self.predict(text, return_proba)
            results.append(result)
        return results
    
    def predict_with_confidence(self, text: str) -> Tuple[str, float]:
        """
        Predict the category with confidence score.
        
        Args:
            text: Text document to classify
            
        Returns:
            Tuple of (category, confidence)
        """
        if self.model is None:
            raise ValueError("No model loaded. Call load_model() first.")
        
        processed_text = self.preprocessor.preprocess(text)
        
        if self.vectorizer:
            features = self.vectorizer.transform([processed_text])
        else:
            features = self.feature_extractor.transform([processed_text])
        
        if hasattr(self.model, 'predict_proba'):
            proba = self.model.predict_proba(features)[0]
            prediction = self.model.predict(features)[0]
            confidence = np.max(proba)
            
            if self.target_names:
                return self.target_names[prediction], confidence
            return f"Class_{prediction}", confidence
        
        # For models without probability support
        prediction = self.model.predict(features)[0]
        if self.target_names:
            return self.target_names[prediction], 1.0
        return f"Class_{prediction}", 1.0
    
    def save_model(self, model_path: str, vectorizer_path: Optional[str] = None,
                  target_names_path: Optional[str] = None) -> None:
        """
        Save the model and associated components.
        
        Args:
            model_path: Path to save the model
            vectorizer_path: Path to save the vectorizer
            target_names_path: Path to save the target names
        """
        joblib.dump(self.model, model_path)
        logger.info(f"Model saved to {model_path}")
        
        if vectorizer_path and self.vectorizer:
            self.feature_extractor.save_vectorizer(vectorizer_path)
        
        if target_names_path and self.target_names:
            joblib.dump(self.target_names, target_names_path)