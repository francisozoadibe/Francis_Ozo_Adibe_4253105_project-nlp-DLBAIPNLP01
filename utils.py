
"""
Utility functions for the text classification system.
"""

import json
import logging
import sys
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional

def setup_logging(log_level: str = 'INFO', 
                 log_file: Optional[Path] = None) -> None:
    """
    Setup logging configuration.
    
    Args:
        log_level: Logging level
        log_file: Path to log file
    """
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    handlers = [logging.StreamHandler(sys.stdout)]
    
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=handlers
    )

def save_results(results: Dict[str, Any], 
                filepath: Path) -> None:
    """
    Save results to a JSON file.
    
    Args:
        results: Results dictionary
        filepath: Path to save the file
    """
    # Convert numpy arrays to lists
    def convert_to_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, datetime):
            return obj.isoformat()
        if isinstance(obj, Path):
            return str(obj)
        return obj
    
    serializable_results = {}
    for key, value in results.items():
        serializable_results[key] = convert_to_serializable(value)
    
    with open(filepath, 'w') as f:
        json.dump(serializable_results, f, indent=2, default=str)
    
    logging.info(f"Results saved to {filepath}")

def load_results(filepath: Path) -> Dict[str, Any]:
    """
    Load results from a JSON file.
    
    Args:
        filepath: Path to the results file
        
    Returns:
        Results dictionary
    """
    with open(filepath, 'r') as f:
        results = json.load(f)
    
    logging.info(f"Results loaded from {filepath}")
    return results

def create_sample_data(n_samples: int = 1000,
                      n_classes: int = 5,
                      class_names: Optional[List[str]] = None,
                      seed: int = 42) -> pd.DataFrame:
    """
    Create sample data for testing.
    
    Args:
        n_samples: Number of samples to generate
        n_classes: Number of classes
        class_names: List of class names
        seed: Random seed
        
    Returns:
        DataFrame with text and labels
    """
    np.random.seed(seed)
    
    if class_names is None:
        class_names = [f'Class_{i}' for i in range(n_classes)]
    
    sample_texts = {
        0: [
            "This is a sample text about technology and innovation",
            "The new developments in AI are transforming industries",
            "Machine learning algorithms are improving rapidly"
        ],
        1: [
            "The sports team performed exceptionally well",
            "Athletes train hard to achieve their goals",
            "The championship game was exciting and competitive"
        ],
        2: [
            "Political leaders discussed international relations",
            "The government announced new policies today",
            "Elections are important for democracy"
        ],
        3: [
            "Scientific research is making remarkable progress",
            "The experiment confirmed the hypothesis",
            "Scientists discovered new evidence"
        ],
        4: [
            "The movie received excellent reviews",
            "Music festivals attract thousands of visitors",
            "The entertainment industry is growing rapidly"
        ]
    }
    
    texts = []
    labels = []
    
    for i in range(n_samples):
        class_id = np.random.randint(0, n_classes)
        text = np.random.choice(sample_texts.get(class_id, ["Sample text"]))
        # Add some variation
        variation = f" Example {i}: " + text
        texts.append(variation)
        labels.append(class_id)
    
    return pd.DataFrame({
        'text': texts,
        'label': labels,
        'class_name': [class_names[label] for label in labels]
    })

def get_class_distribution(y: np.ndarray) -> Dict[int, int]:
    """
    Get distribution of classes.
    
    Args:
        y: Array of labels
        
    Returns:
        Dictionary of class distributions
    """
    unique, counts = np.unique(y, return_counts=True)
    return dict(zip(unique, counts))

def print_class_distribution(y: np.ndarray, 
                           class_names: Optional[List[str]] = None) -> None:
    """
    Print distribution of classes.
    
    Args:
        y: Array of labels
        class_names: List of class names
    """
    distribution = get_class_distribution(y)
    
    logging.info("Class Distribution:")
    total = len(y)
    
    for class_id, count in distribution.items():
        percentage = (count / total) * 100
        name = class_names[class_id] if class_names and class_id < len(class_names) else str(class_id)
        logging.info(f"  {name}: {count} ({percentage:.2f}%)")

def get_timestamp() -> str:
    """
    Get current timestamp as string.
    
    Returns:
        Formatted timestamp string
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def ensure_directory(path: Path) -> None:
    """
    Ensure that a directory exists.
    
    Args:
        path: Path to the directory
    """
    path.mkdir(parents=True, exist_ok=True)

def chunk_list(lst: List[Any], n: int) -> List[List[Any]]:
    """
    Split a list into chunks of size n.
    
    Args:
        lst: List to split
        n: Chunk size
        
    Returns:
        List of chunks
    """
    return [lst[i:i + n] for i in range(0, len(lst), n)]

def progress_bar(iterable, desc: str = "", total: Optional[int] = None):
    """
    Create a progress bar for iterations.
    
    Args:
        iterable: Iterable to process
        desc: Description for the progress bar
        total: Total number of items
        
    Yields:
        Items from the iterable
    """
    from tqdm import tqdm
    
    if total is None:
        try:
            total = len(iterable)
        except TypeError:
            total = None
    
    with tqdm(iterable, desc=desc, total=total) as pbar:
        for item in pbar:
            yield item