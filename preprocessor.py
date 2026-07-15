
"""
Text preprocessing module for cleaning and normalizing text data.
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from bs4 import BeautifulSoup
import unicodedata
from typing import List, Optional, Callable
import logging

from config import Config

# Download NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TextPreprocessor:
    """
    Class for preprocessing text data for NLP tasks.
    """
    
    def __init__(self, config: Config):
        """
        Initialize the text preprocessor.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        self.custom_stopwords = set()
        
        # Add configurable stopwords
        self._update_stopwords()
    
    def _update_stopwords(self):
        """Update stopwords based on configuration"""
        if self.config.REMOVE_STOPWORDS:
            # Add custom stopwords if needed
            self.stop_words.update([
                'would', 'could', 'should', 'might', 'must',
                'thing', 'things', 'something', 'nothing',
                'good', 'bad', 'great', 'better', 'best'
            ])
    
    def clean_text(self, text: str) -> str:
        """
        Clean text by removing HTML tags, special characters, and extra whitespace.
        
        Args:
            text: Raw text string
            
        Returns:
            Cleaned text string
        """
        if not isinstance(text, str):
            return ''
        
        # Remove HTML tags
        text = BeautifulSoup(text, 'html.parser').get_text()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+\.\S+', '', text)
        
        # Remove numbers
        text = re.sub(r'\d+', '', text)
        
        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def normalize_text(self, text: str) -> str:
        """
        Normalize text by converting to lowercase and handling unicode.
        
        Args:
            text: Text string
            
        Returns:
            Normalized text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Normalize unicode characters
        text = unicodedata.normalize('NFKD', text).encode('ASCII', 'ignore').decode('utf-8')
        
        return text
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list.
        
        Args:
            tokens: List of tokens
            
        Returns:
            List of tokens with stopwords removed
        """
        if self.config.REMOVE_STOPWORDS:
            return [token for token in tokens if token not in self.stop_words]
        return tokens
    
    def apply_stemming(self, tokens: List[str]) -> List[str]:
        """
        Apply stemming to tokens.
        
        Args:
            tokens: List of tokens
            
        Returns:
            Stemmed tokens
        """
        if self.config.USE_STEMMING:
            return [self.stemmer.stem(token) for token in tokens]
        return tokens
    
    def apply_lemmatization(self, tokens: List[str]) -> List[str]:
        """
        Apply lemmatization to tokens.
        
        Args:
            tokens: List of tokens
            
        Returns:
            Lemmatized tokens
        """
        if self.config.USE_LEMMATIZATION:
            return [self.lemmatizer.lemmatize(token) for token in tokens]
        return tokens
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.
        
        Args:
            text: Text string
            
        Returns:
            List of tokens
        """
        try:
            tokens = word_tokenize(text)
            return tokens
        except:
            # Fallback to simple tokenization
            return text.split()
    
    def preprocess(self, text: str, 
                  clean: bool = True,
                  normalize: bool = True,
                  tokenize: bool = True,
                  remove_stopwords: Optional[bool] = None,
                  stem: Optional[bool] = None,
                  lemmatize: Optional[bool] = None) -> str:
        """
        Complete preprocessing pipeline for a single text.
        
        Args:
            text: Raw text
            clean: Whether to clean text
            normalize: Whether to normalize text
            tokenize: Whether to tokenize
            remove_stopwords: Whether to remove stopwords (uses config if None)
            stem: Whether to stem (uses config if None)
            lemmatize: Whether to lemmatize (uses config if None)
            
        Returns:
            Preprocessed text
        """
        if not text:
            return ''
        
        # Step 1: Clean text
        if clean:
            text = self.clean_text(text)
        
        # Step 2: Normalize text
        if normalize:
            text = self.normalize_text(text)
        
        # Step 3: Tokenize
        if tokenize:
            tokens = self.tokenize(text)
        else:
            tokens = text.split()
        
        # Step 4: Remove stopwords
        if remove_stopwords is None:
            remove_stopwords = self.config.REMOVE_STOPWORDS
        
        if remove_stopwords:
            tokens = self.remove_stopwords(tokens)
        
        # Step 5: Apply stemming or lemmatization
        if stem is None:
            stem = self.config.USE_STEMMING
        if lemmatize is None:
            lemmatize = self.config.USE_LEMMATIZATION
        
        if stem:
            tokens = self.apply_stemming(tokens)
        elif lemmatize:
            tokens = self.apply_lemmatization(tokens)
        
        # Return as single string
        return ' '.join(tokens)
    
    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """
        Preprocess a batch of texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            List of preprocessed texts
        """
        logger.info(f"Preprocessing {len(texts)} documents...")
        
        processed_texts = []
        for i, text in enumerate(texts):
            processed_text = self.preprocess(text)
            processed_texts.append(processed_text)
            
            if (i + 1) % 1000 == 0:
                logger.info(f"Processed {i + 1} documents")
        
        logger.info("Preprocessing complete")
        return processed_texts
    
    def get_text_statistics(self, text: str) -> dict:
        """
        Get statistics about a text.
        
        Args:
            text: Text string
            
        Returns:
            Dictionary with text statistics
        """
        words = self.tokenize(text)
        return {
            'char_count': len(text),
            'word_count': len(words),
            'unique_words': len(set(words)),
            'avg_word_length': sum(len(word) for word in words) / len(words) if words else 0,
            'sentences': len(text.split('. '))
        }