"""
Log Embeddings Training Module

This module provides functionality for training embeddings on log data
and converting log messages to embedding vectors for anomaly detection.
Note: Using TF-IDF as a fallback for Word2Vec due to Python 3.13 compatibility issues.
"""

import logging
import numpy as np
from typing import List, Dict, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import defaultdict
import joblib
import pickle

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LogEmbeddingModel:
    """
    A class for training and using TF-IDF embeddings on log data.
    
    This class provides methods to:
    - Train TF-IDF embeddings on log messages
    - Convert log messages to embedding vectors
    - Save and load trained models
    """
    
    def __init__(self, 
                 max_features: int = 10000,
                 ngram_range: Tuple[int, int] = (1, 2)):
        """
        Initialize the LogEmbeddingModel.
        
        Args:
            max_features: Maximum number of features to extract
            ngram_range: Range of n-grams to extract (min_n, max_n)
        """
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer = None
        self.vocabulary = None
        
    def train_embeddings(self, 
                        log_messages: List[str], 
                        epochs: int = 10) -> None:
        """
        Train TF-IDF embeddings on log messages.
        
        Args:
            log_messages: List of log messages (strings)
            epochs: Not used in TF-IDF (kept for compatibility)
        """
        try:
            logger.info(f"Training TF-IDF model on {len(log_messages)} log messages")
            
            # Initialize TF-IDF vectorizer
            self.vectorizer = TfidfVectorizer(
                max_features=self.max_features,
                ngram_range=self.ngram_range,
                stop_words=None,  # Don't use stop words for log data
                lowercase=True,
                token_pattern=r'[a-zA-Z0-9_-]+',
                min_df=1,  # Accept terms that appear in at least 1 document
                max_df=0.95
            )
            
            # Fit the vectorizer on log messages
            self.vectorizer.fit(log_messages)
            
            # Build vocabulary info
            self.vocabulary = self.vectorizer.vocabulary_
            
            logger.info(f"Training completed. Vocabulary size: {len(self.vocabulary)}")
            
        except Exception as e:
            logger.error(f"Error training embeddings: {e}")
            raise
    
    def message_to_embedding(self, message: str) -> np.ndarray:
        """
        Convert log message to embedding vector.
        
        Args:
            message: Log message as a string
            
        Returns:
            TF-IDF embedding vector
        """
        if self.vectorizer is None:
            raise ValueError("Model not trained yet")
        
        try:
            # Transform the message to TF-IDF vector
            embedding = self.vectorizer.transform([message])
            return embedding.toarray()[0]
        except Exception as e:
            logger.error(f"Error converting message to embedding: {e}")
            # Return zero vector if conversion fails
            return np.zeros(len(self.vocabulary) if self.vocabulary else self.max_features)
    
    def save_model(self, model_path: str) -> None:
        """Save the trained model."""
        if self.vectorizer is None:
            raise ValueError("No model to save")
        
        try:
            with open(model_path, 'wb') as f:
                pickle.dump({
                    'vectorizer': self.vectorizer,
                    'vocabulary': self.vocabulary,
                    'max_features': self.max_features,
                    'ngram_range': self.ngram_range
                }, f)
            logger.info(f"Model saved to {model_path}")
        except Exception as e:
            logger.error(f"Error saving model: {e}")
            raise
    
    def load_model(self, model_path: str) -> None:
        """Load a pre-trained model."""
        try:
            with open(model_path, 'rb') as f:
                data = pickle.load(f)
                self.vectorizer = data['vectorizer']
                self.vocabulary = data['vocabulary']
                self.max_features = data.get('max_features', 10000)
                self.ngram_range = data.get('ngram_range', (1, 2))
            logger.info(f"Model loaded from {model_path}")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
            
    def save_embeddings_matrix(self, output_path: str) -> None:
        """
        Save embedding matrix for Android deployment.
        
        Args:
            output_path: Path to save the embedding matrix
        """
        if self.vectorizer is None:
            raise ValueError("Model not trained yet")
        
        try:
            # Create embedding matrix from TF-IDF vocabulary
            vocab_size = len(self.vocabulary)
            embedding_matrix = np.eye(vocab_size, dtype=np.float32)  # Identity matrix as placeholder
            
            # Save embedding matrix
            np.save(output_path, embedding_matrix)
            logger.info(f"Embedding matrix saved to {output_path}")
            
        except Exception as e:
            logger.error(f"Error saving embedding matrix: {e}")
            raise


def train_embeddings(log_messages: List[str], 
                    max_features: int = 10000,
                    ngram_range: Tuple[int, int] = (1, 2),
                    model_path: Optional[str] = None) -> LogEmbeddingModel:
    """
    Convenience function to train embeddings on log messages.
    
    Args:
        log_messages: List of log messages
        max_features: Maximum number of features to extract
        ngram_range: Range of n-grams to extract
        model_path: Optional path to save the trained model
        
    Returns:
        Trained LogEmbeddingModel
    """
    logger.info("Training embeddings on log messages")
    
    # Initialize and train model
    embedding_model = LogEmbeddingModel(
        max_features=max_features,
        ngram_range=ngram_range
    )
    
    embedding_model.train_embeddings(log_messages)
    
    # Save model if path provided
    if model_path:
        embedding_model.save_model(model_path)
    
    logger.info("Embedding training completed successfully")
    return embedding_model


def process_log_batch(log_messages: List[str], 
                     embedding_model: LogEmbeddingModel) -> np.ndarray:
    """
    Process a batch of log messages to embeddings.
    
    Args:
        log_messages: List of log messages
        embedding_model: Trained embedding model
        
    Returns:
        Array of embedding vectors
    """
    embeddings = []
    
    for message in log_messages:
        try:
            embedding = embedding_model.message_to_embedding(message)
            embeddings.append(embedding)
        except Exception as e:
            logger.warning(f"Failed to process message: {message[:100]}... Error: {e}")
            # Add zero vector for failed messages
            zero_vector = np.zeros(embedding_model.max_features)
            embeddings.append(zero_vector)
    
    return np.array(embeddings)


def load_embeddings_model(model_path: str) -> LogEmbeddingModel:
    """
    Load a pre-trained embeddings model.
    
    Args:
        model_path: Path to the saved model
        
    Returns:
        Loaded LogEmbeddingModel
    """
    model = LogEmbeddingModel()
    model.load_model(model_path)
    return model


def evaluate_embedding_quality(embedding_model: LogEmbeddingModel,
                             test_messages: List[str]) -> Dict[str, float]:
    """
    Evaluate the quality of embeddings on test messages.
    
    Args:
        embedding_model: Trained embedding model
        test_messages: List of test log messages
        
    Returns:
        Dictionary containing evaluation metrics
    """
    if not test_messages:
        return {"coverage": 0.0, "avg_norm": 0.0}
    
    embeddings = []
    successful_conversions = 0
    
    for message in test_messages:
        try:
            embedding = embedding_model.message_to_embedding(message)
            embeddings.append(embedding)
            
            # Check if embedding is non-zero (successful conversion)
            if np.any(embedding != 0):
                successful_conversions += 1
                
        except Exception:
            # Add zero vector for failed conversions
            embeddings.append(np.zeros(embedding_model.max_features))
    
    embeddings = np.array(embeddings)
    
    # Calculate metrics
    coverage = successful_conversions / len(test_messages)
    avg_norm = np.mean([np.linalg.norm(emb) for emb in embeddings])
    
    return {
        "coverage": coverage,
        "avg_norm": avg_norm,
        "vocabulary_size": len(embedding_model.vocabulary) if embedding_model.vocabulary else 0
    }
    """
    Load embedding matrix and vocabulary.
    
    Args:
        embeddings_path (str): Path to embeddings (without extension)
        
    Returns:
        Tuple[np.ndarray, dict]: Embedding matrix and vocabulary dictionary
    """
    embedding_matrix = np.load(f"{embeddings_path}_matrix.npy")
    vocab_dict = joblib.load(f"{embeddings_path}_vocab.pkl")
    
    logger.info(f"Loaded embedding matrix with shape {embedding_matrix.shape}")
    logger.info(f"Loaded vocabulary with {len(vocab_dict)} words")
    
    return embedding_matrix, vocab_dict