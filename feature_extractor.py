
"""
Feature extraction module for converting text to numerical features.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import TruncatedSVD, LatentDirichletAllocation
from gensim.models import Word2Vec, Doc2Vec
from gensim.models.doc2vec import TaggedDocument
from typing import List, Tuple, Optional, Dict
import logging
import joblib

from config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeatureExtractor:
    """
    Class for extracting features from text data.
    """
    
    def __init__(self, config: Config):
        """
        Initialize the feature extractor.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.vectorizer = None
        self.word2vec_model = None
        self.doc2vec_model = None
        self.lda_model = None
        self.svd_model = None
        
    def create_tfidf_vectorizer(self, max_features: Optional[int] = None,
                               ngram_range: Optional[Tuple[int, int]] = None,
                               min_df: Optional[int] = None,
                               max_df: Optional[float] = None):
        """
        Create TF-IDF vectorizer.
        
        Args:
            max_features: Maximum number of features
            ngram_range: Range of n-gram sizes
            min_df: Minimum document frequency
            max_df: Maximum document frequency
            
        Returns:
            TfidfVectorizer instance
        """
        if max_features is None:
            max_features = self.config.MAX_FEATURES
        if ngram_range is None:
            ngram_range = self.config.NGRAM_RANGE
        if min_df is None:
            min_df = self.config.MIN_DF
        if max_df is None:
            max_df = self.config.MAX_DF
        
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=True,
            use_idf=True
        )
        
        return self.vectorizer
    
    def create_count_vectorizer(self, max_features: Optional[int] = None,
                               ngram_range: Optional[Tuple[int, int]] = None):
        """
        Create Count vectorizer.
        
        Args:
            max_features: Maximum number of features
            ngram_range: Range of n-gram sizes
            
        Returns:
            CountVectorizer instance
        """
        if max_features is None:
            max_features = self.config.MAX_FEATURES
        if ngram_range is None:
            ngram_range = self.config.NGRAM_RANGE
        
        self.vectorizer = CountVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=self.config.MIN_DF,
            max_df=self.config.MAX_DF
        )
        
        return self.vectorizer
    
    def fit_transform(self, texts: List[str], vectorizer_type: str = 'tfidf',
                     **kwargs) -> np.ndarray:
        """
        Fit vectorizer and transform texts.
        
        Args:
            texts: List of text documents
            vectorizer_type: 'tfidf' or 'count'
            **kwargs: Additional arguments for vectorizer
            
        Returns:
            Feature matrix
        """
        logger.info(f"Fitting {vectorizer_type} vectorizer...")
        
        if vectorizer_type == 'tfidf':
            vectorizer = self.create_tfidf_vectorizer(**kwargs)
        elif vectorizer_type == 'count':
            vectorizer = self.create_count_vectorizer(**kwargs)
        else:
            raise ValueError(f"Unknown vectorizer type: {vectorizer_type}")
        
        features = vectorizer.fit_transform(texts)
        logger.info(f"Created feature matrix with shape {features.shape}")
        
        return features
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """
        Transform new texts using fitted vectorizer.
        
        Args:
            texts: List of text documents
            
        Returns:
            Feature matrix
        """
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit_transform first.")
        
        features = self.vectorizer.transform(texts)
        logger.info(f"Transformed {len(texts)} documents, shape: {features.shape}")
        
        return features
    
    def create_word2vec(self, texts: List[str], vector_size: int = 100,
                       window: int = 5, min_count: int = 2,
                       workers: int = 4) -> Word2Vec:
        """
        Create Word2Vec model from texts.
        
        Args:
            texts: List of text documents
            vector_size: Size of word vectors
            window: Context window size
            min_count: Minimum word frequency
            workers: Number of workers
            
        Returns:
            Word2Vec model
        """
        logger.info("Creating Word2Vec model...")
        
        # Tokenize texts
        tokenized_texts = [text.split() for text in texts]
        
        # Train Word2Vec model
        self.word2vec_model = Word2Vec(
            sentences=tokenized_texts,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            workers=workers,
            sg=1  # Use skip-gram
        )
        
        logger.info(f"Word2Vec model trained with vocab size: {len(self.word2vec_model.wv)}")
        
        return self.word2vec_model
    
    def create_doc2vec(self, texts: List[str], vector_size: int = 100,
                      window: int = 5, min_count: int = 2,
                      epochs: int = 10) -> Doc2Vec:
        """
        Create Doc2Vec model from texts.
        
        Args:
            texts: List of text documents
            vector_size: Size of document vectors
            window: Context window size
            min_count: Minimum word frequency
            epochs: Number of training epochs
            
        Returns:
            Doc2Vec model
        """
        logger.info("Creating Doc2Vec model...")
        
        # Create tagged documents
        tagged_docs = []
        for i, text in enumerate(texts):
            words = text.split()
            tagged_docs.append(TaggedDocument(words=words, tags=[str(i)]))
        
        # Train Doc2Vec model
        self.doc2vec_model = Doc2Vec(
            documents=tagged_docs,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            epochs=epochs,
            dm=1  # Use distributed memory
        )
        
        logger.info(f"Doc2Vec model trained")
        
        return self.doc2vec_model
    
    def create_lda_model(self, texts: List[str], n_components: int = 20,
                         max_iter: int = 100, learning_method: str = 'online'):
        """
        Create LDA topic model.
        
        Args:
            texts: List of text documents
            n_components: Number of topics
            max_iter: Maximum iterations
            learning_method: 'online' or 'batch'
            
        Returns:
            LatentDirichletAllocation model
        """
        logger.info(f"Creating LDA model with {n_components} topics...")
        
        # Convert texts to document-term matrix
        count_vectorizer = CountVectorizer(
            max_features=self.config.MAX_FEATURES,
            min_df=self.config.MIN_DF,
            max_df=self.config.MAX_DF
        )
        
        doc_term_matrix = count_vectorizer.fit_transform(texts)
        
        # Train LDA model
        self.lda_model = LatentDirichletAllocation(
            n_components=n_components,
            max_iter=max_iter,
            learning_method=learning_method,
            random_state=self.config.RANDOM_SEED
        )
        
        self.lda_model.fit(doc_term_matrix)
        
        logger.info("LDA model trained")
        
        return self.lda_model
    
    def create_svd_features(self, features: np.ndarray, n_components: int = 100) -> np.ndarray:
        """
        Apply SVD for dimensionality reduction.
        
        Args:
            features: Feature matrix
            n_components: Number of components
            
        Returns:
            Reduced feature matrix
        """
        logger.info(f"Applying SVD with {n_components} components...")
        
        self.svd_model = TruncatedSVD(
            n_components=n_components,
            random_state=self.config.RANDOM_SEED
        )
        
        reduced_features = self.svd_model.fit_transform(features)
        logger.info(f"Reduced feature matrix shape: {reduced_features.shape}")
        
        return reduced_features
    
    def get_feature_names(self) -> List[str]:
        """
        Get feature names from the vectorizer.
        
        Returns:
            List of feature names
        """
        if self.vectorizer is None:
            return []
        return self.vectorizer.get_feature_names_out()
    
    def save_vectorizer(self, filepath: str):
        """
        Save vectorizer to disk.
        
        Args:
            filepath: Path to save the vectorizer
        """
        joblib.dump(self.vectorizer, filepath)
        logger.info(f"Vectorizer saved to {filepath}")
    
    def load_vectorizer(self, filepath: str):
        """
        Load vectorizer from disk.
        
        Args:
            filepath: Path to the vectorizer file
        """
        self.vectorizer = joblib.load(filepath)
        logger.info(f"Vectorizer loaded from {filepath}")