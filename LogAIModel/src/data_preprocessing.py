"""
Data Preprocessing Module

This module handles loading, cleaning, and tokenizing log data for training.
It provides functions to prepare log messages for Word2Vec training.
"""

import pandas as pd
import re
import logging
from typing import List, Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_log_data(file_path: str) -> pd.DataFrame:
    """
    Load log data from a CSV file.
    
    Args:
        file_path (str): Path to the CSV file containing log data
        
    Returns:
        pd.DataFrame: DataFrame with log messages
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the file format is invalid
    """
    try:
        df = pd.read_csv(file_path)
        if 'message' not in df.columns:
            raise ValueError("CSV file must contain a 'message' column")
        logger.info(f"Loaded {len(df)} log messages from {file_path}")
        return df
    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        raise
    except Exception as e:
        logger.error(f"Error loading file {file_path}: {str(e)}")
        raise


def clean_log_message(message: str) -> str:
    """
    Clean a single log message by removing timestamps, IPs, URLs, and special characters.
    
    Args:
        message (str): Raw log message
        
    Returns:
        str: Cleaned log message
    """
    if not isinstance(message, str):
        return ""
    
    # Convert to lowercase
    cleaned = message.lower()
    
    # Remove timestamps (various formats)
    cleaned = re.sub(r'\d{4}-\d{2}-\d{2}[\sT]\d{2}:\d{2}:\d{2}', '', cleaned)
    cleaned = re.sub(r'\d{2}/\d{2}/\d{4}\s\d{2}:\d{2}:\d{2}', '', cleaned)
    cleaned = re.sub(r'\[\d{2}:\d{2}:\d{2}\]', '', cleaned)
    
    # Remove IP addresses
    cleaned = re.sub(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', '', cleaned)
    
    # Remove URLs
    cleaned = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', cleaned)
    
    # Remove file paths
    cleaned = re.sub(r'[a-zA-Z]:\\(?:[^\\/:*?"<>|\r\n]+\\)*[^\\/:*?"<>|\r\n]*', '', cleaned)
    cleaned = re.sub(r'/(?:[^/\s]+/)*[^/\s]*', '', cleaned)
    
    # Remove numbers that appear to be IDs, ports, or memory addresses
    cleaned = re.sub(r'\b\d{4,}\b', '', cleaned)
    cleaned = re.sub(r'0x[0-9a-fA-F]+', '', cleaned)
    
    # Remove special characters but keep spaces and basic punctuation
    cleaned = re.sub(r'[^\w\s\.-]', ' ', cleaned)
    
    # Remove extra whitespace
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    
    return cleaned


def tokenize_log_message(message: str, min_word_length: int = 2) -> List[str]:
    """
    Tokenize a log message into words.
    
    Args:
        message (str): Cleaned log message
        min_word_length (int): Minimum word length to include
        
    Returns:
        List[str]: List of tokens
    """
    if not isinstance(message, str):
        return []
    
    # Split into words
    words = message.split()
    
    # Filter out short words and common log noise
    stop_words = {'the', 'and', 'or', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
    filtered_words = [
        word for word in words 
        if len(word) >= min_word_length and word not in stop_words
    ]
    
    return filtered_words


def preprocess_logs(df: pd.DataFrame, message_column: str = 'message') -> List[List[str]]:
    """
    Preprocess all log messages in a DataFrame.
    
    Args:
        df (pd.DataFrame): DataFrame containing log messages
        message_column (str): Name of the column containing log messages
        
    Returns:
        List[List[str]]: List of tokenized messages for Word2Vec training
    """
    logger.info("Starting log preprocessing...")
    
    # Clean messages
    df['cleaned_message'] = df[message_column].apply(clean_log_message)
    
    # Remove empty messages
    df = df[df['cleaned_message'].str.len() > 0]
    
    # Tokenize messages
    tokenized_messages = df['cleaned_message'].apply(tokenize_log_message).tolist()
    
    # Remove empty token lists
    tokenized_messages = [tokens for tokens in tokenized_messages if len(tokens) > 0]
    
    logger.info(f"Preprocessed {len(tokenized_messages)} log messages")
    return tokenized_messages


def save_preprocessed_data(tokenized_messages: List[List[str]], output_path: str) -> None:
    """
    Save preprocessed tokenized messages to a file.
    
    Args:
        tokenized_messages (List[List[str]]): Tokenized log messages
        output_path (str): Path to save the preprocessed data
    """
    import pickle
    
    with open(output_path, 'wb') as f:
        pickle.dump(tokenized_messages, f)
    
    logger.info(f"Saved preprocessed data to {output_path}")


def load_preprocessed_data(file_path: str) -> List[List[str]]:
    """
    Load preprocessed tokenized messages from a file.
    
    Args:
        file_path (str): Path to the preprocessed data file
        
    Returns:
        List[List[str]]: Tokenized log messages
    """
    import pickle
    
    with open(file_path, 'rb') as f:
        tokenized_messages = pickle.load(f)
    
    logger.info(f"Loaded {len(tokenized_messages)} preprocessed messages from {file_path}")
    return tokenized_messages