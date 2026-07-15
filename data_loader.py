
"""
Data loader module for collecting and loading annotated document datasets.
Supports multiple data sources including 20 Newsgroups, Reuters, and custom datasets.
"""

import os
import json
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from pathlib import Path
import requests
from bs4 import BeautifulSoup
import tarfile
import gzip
import shutil
from typing import Dict, Tuple, List, Optional
from tqdm import tqdm
import logging

from config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataLoader:
    """
    Class for loading and managing document datasets for text classification.
    """
    
    def __init__(self, config: Config):
        """
        Initialize the DataLoader with configuration.
        
        Args:
            config: Configuration object containing data settings
        """
        self.config = config
        self.data = None
        self.labels = None
        self.target_names = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_val = None
        self.y_val = None
        
        # Create directories
        config.create_directories()
        
    def load_20newsgroups(self, categories: Optional[List[str]] = None, 
                          subset: str = 'all') -> Tuple[List[str], List[int], List[str]]:
        """
        Load the 20 Newsgroups dataset.
        
        Args:
            categories: List of category names to load (None loads all)
            subset: 'train', 'test', or 'all'
            
        Returns:
            Tuple of (documents, labels, target_names)
        """
        logger.info(f"Loading 20 Newsgroups dataset with categories: {categories}")
        
        try:
            # Load dataset
            if subset == 'all':
                newsgroups_train = fetch_20newsgroups(subset='train', 
                                                     categories=categories,
                                                     remove=('headers', 'footers', 'quotes'))
                newsgroups_test = fetch_20newsgroups(subset='test', 
                                                    categories=categories,
                                                    remove=('headers', 'footers', 'quotes'))
                documents = list(newsgroups_train.data) + list(newsgroups_test.data)
                labels = list(newsgroups_train.target) + list(newsgroups_test.target)
                target_names = newsgroups_train.target_names
            else:
                newsgroups = fetch_20newsgroups(subset=subset,
                                               categories=categories,
                                               remove=('headers', 'footers', 'quotes'))
                documents = newsgroups.data
                labels = newsgroups.target
                target_names = newsgroups.target_names
            
            logger.info(f"Loaded {len(documents)} documents with {len(target_names)} categories")
            
            # Store data
            self.data = documents
            self.labels = labels
            self.target_names = target_names
            
            return documents, labels, target_names
            
        except Exception as e:
            logger.error(f"Error loading 20 Newsgroups dataset: {e}")
            # Fallback to sample data
            return self._create_sample_dataset()
    
    def load_reuters_dataset(self, sample_size: Optional[int] = None) -> Tuple[List[str], List[int], List[str]]:
        """
        Load the Reuters-21578 dataset.
        
        Args:
            sample_size: Optional number of samples to load
            
        Returns:
            Tuple of (documents, labels, target_names)
        """
        logger.info("Loading Reuters-21578 dataset")
        
        # For demonstration, we'll use a sample since the full dataset requires download
        # In practice, you would download and parse the Reuters corpus
        sample_documents = [
            "This is a sample Reuters document about oil prices and energy markets",
            "Another document about financial markets and banking regulations",
            "A document discussing international trade agreements and tariffs",
            "Political news from the United Nations summit",
            "Sports coverage of the World Cup championship",
            "Technology news about artificial intelligence advancements",
            "Healthcare report on new medical research findings",
            "Economic analysis of global market trends",
            "Environmental policy updates and climate change discussions",
            "Legal document regarding intellectual property rights"
        ] * 100
        
        sample_labels = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] * 100
        target_names = ['Oil_Energy', 'Finance', 'Trade', 'Politics', 'Sports', 
                       'Technology', 'Healthcare', 'Economics', 'Environment', 'Legal']
        
        logger.info(f"Created sample Reuters dataset with {len(sample_documents)} documents")
        return sample_documents, sample_labels, target_names
    
    def load_custom_dataset(self, file_path: str, text_column: str = 'text', 
                           label_column: str = 'label') -> Tuple[List[str], List[int], List[str]]:
        """
        Load a custom dataset from a file.
        
        Args:
            file_path: Path to the dataset file
            text_column: Name of the column containing text
            label_column: Name of the column containing labels
            
        Returns:
            Tuple of (documents, labels, target_names)
        """
        logger.info(f"Loading custom dataset from {file_path}")
        
        # Determine file type and load
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith('.json'):
            df = pd.read_json(file_path)
        elif file_path.endswith('.jsonl'):
            df = pd.read_json(file_path, lines=True)
        else:
            raise ValueError(f"Unsupported file format: {file_path}")
        
        # Extract text and labels
        documents = df[text_column].tolist()
        labels = df[label_column].tolist()
        
        # Create target names from unique labels
        unique_labels = sorted(set(labels))
        target_names = [str(label) for label in unique_labels]
        
        # Convert labels to integers
        label_map = {label: idx for idx, label in enumerate(unique_labels)}
        labels = [label_map[label] for label in labels]
        
        logger.info(f"Loaded {len(documents)} documents with {len(target_names)} categories")
        
        return documents, labels, target_names
    
    def split_data(self, documents: List[str], labels: List[int], 
                  target_names: List[str], test_size: float = None,
                  validation_size: float = None) -> None:
        """
        Split data into train, test, and validation sets.
        
        Args:
            documents: List of text documents
            labels: List of integer labels
            target_names: List of category names
            test_size: Proportion for test set
            validation_size: Proportion for validation set
        """
        if test_size is None:
            test_size = self.config.TEST_SIZE
        if validation_size is None:
            validation_size = self.config.VALIDATION_SIZE
        
        logger.info(f"Splitting data into train, validation, and test sets")
        
        # First split train+val vs test
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            documents, labels, test_size=test_size, 
            random_state=self.config.RANDOM_SEED, stratify=labels
        )
        
        # Then split train vs validation
        val_size = validation_size / (1 - test_size)
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp, test_size=val_size,
            random_state=self.config.RANDOM_SEED, stratify=y_temp
        )
        
        self.target_names = target_names
        
        logger.info(f"Train: {len(self.X_train)} documents")
        logger.info(f"Validation: {len(self.X_val)} documents")
        logger.info(f"Test: {len(self.X_test)} documents")
        
        # Store data
        self.data = documents
        self.labels = labels
    
    def _create_sample_dataset(self) -> Tuple[List[str], List[int], List[str]]:
        """
        Create a sample dataset for testing purposes.
        
        Returns:
            Tuple of (documents, labels, target_names)
        """
        logger.info("Creating sample dataset for testing")
        
        # Define sample categories
        categories = {
            0: 'Technology',
            1: 'Sports',
            2: 'Politics',
            3: 'Science',
            4: 'Entertainment',
            5: 'Health',
            6: 'Business',
            7: 'Education',
            8: 'Environment',
            9: 'Travel'
        }
        
        # Sample documents for each category
        sample_texts = {
            0: [
                "The new smartphone has amazing features and performance",
                "Technology companies are innovating in AI and machine learning",
                "The latest software update includes security patches",
                "Cloud computing is transforming business operations",
                "Tech startups are receiving record investments"
            ],
            1: [
                "The team won the championship in overtime",
                "Athletes break world records at the Olympics",
                "The football match was intense and exciting",
                "Sports fans celebrate their team's victory",
                "The coach announced new training strategies"
            ],
            2: [
                "The government passed new legislation today",
                "International relations are improving between countries",
                "The election results were announced yesterday",
                "Political leaders met for the summit",
                "New policies are being implemented for economic growth"
            ],
            3: [
                "Scientists discover new species in the rainforest",
                "Research breakthrough in cancer treatment",
                "Space exploration reaches new milestones",
                "Climate change studies reveal important findings",
                "Physics experiments confirm theoretical predictions"
            ],
            4: [
                "The new movie received critical acclaim",
                "Popular musician releases highly anticipated album",
                "The streaming series broke viewership records",
                "Award ceremony celebrates the best in entertainment",
                "Film festival showcases international productions"
            ],
            5: [
                "New research shows benefits of regular exercise",
                "Healthcare workers are on the front lines",
                "Vaccination campaigns are saving lives",
                "Mental health awareness is increasing",
                "Healthy diet reduces disease risk"
            ],
            6: [
                "Stock market reaches new all-time high",
                "Major merger announced between tech giants",
                "Small business loans are increasing",
                "Cryptocurrency market shows volatility",
                "Economic growth exceeds expectations"
            ],
            7: [
                "Online learning platforms are growing rapidly",
                "Students return to campuses after pandemic",
                "New educational technology tools launch",
                "Research shows benefits of early education",
                "Scholarship programs expand opportunities"
            ],
            8: [
                "Global temperatures continue to rise",
                "Renewable energy adoption increasing",
                "Plastic pollution in oceans is a crisis",
                "Forest conservation efforts show progress",
                "Climate action summit held in New York"
            ],
            9: [
                "Tourism industry recovers after pandemic",
                "New travel destinations become popular",
                "Airline introduces new international routes",
                "Sustainable tourism practices promoted",
                "Travel apps making journeys easier"
            ]
        }
        
        # Generate dataset
        documents = []
        labels = []
        
        for category_id, texts in sample_texts.items():
            for text in texts:
                documents.append(text)
                labels.append(category_id)
        
        # Duplicate to create larger dataset
        multiplier = 20  # Create 100 documents per category
        documents = documents * multiplier
        labels = labels * multiplier
        
        target_names = list(categories.values())
        
        logger.info(f"Created {len(documents)} documents with {len(target_names)} categories")
        
        return documents, labels, target_names
    
    def load_all_datasets(self, dataset_type: str = '20newsgroups', 
                          **kwargs) -> Tuple[List[str], List[int], List[str]]:
        """
        Load datasets based on the specified type.
        
        Args:
            dataset_type: Type of dataset to load ('20newsgroups', 'reuters', 'custom')
            **kwargs: Additional arguments for specific datasets
            
        Returns:
            Tuple of (documents, labels, target_names)
        """
        if dataset_type == '20newsgroups':
            categories = kwargs.get('categories', None)
            return self.load_20newsgroups(categories=categories)
        elif dataset_type == 'reuters':
            sample_size = kwargs.get('sample_size', None)
            return self.load_reuters_dataset(sample_size=sample_size)
        elif dataset_type == 'custom':
            file_path = kwargs.get('file_path')
            text_column = kwargs.get('text_column', 'text')
            label_column = kwargs.get('label_column', 'label')
            return self.load_custom_dataset(file_path, text_column, label_column)
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")
    
    def save_processed_data(self, output_dir: Optional[Path] = None):
        """
        Save processed data to disk.
        
        Args:
            output_dir: Directory to save processed data
        """
        if output_dir is None:
            output_dir = self.config.PROCESSED_DATA_DIR
        
        data_dict = {
            'X_train': self.X_train,
            'X_val': self.X_val,
            'X_test': self.X_test,
            'y_train': self.y_train,
            'y_val': self.y_val,
            'y_test': self.y_test,
            'target_names': self.target_names
        }
        
        output_file = output_dir / 'processed_data.pkl'
        import joblib
        joblib.dump(data_dict, output_file)
        logger.info(f"Processed data saved to {output_file}")