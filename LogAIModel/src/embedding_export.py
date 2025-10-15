"""
Embedding Export Module

This module handles exporting Word2Vec embeddings and lookup tables
in formats suitable for Android deployment.
"""

import numpy as np
import json
import logging
from typing import Dict, List, Tuple, Optional
import joblib
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmbeddingExporter:
    """
    A class to export Word2Vec embeddings in various formats for Android deployment.
    """
    
    def __init__(self):
        """Initialize the embedding exporter."""
        self.embedding_matrix = None
        self.vocabulary = None
        self.vocab_to_index = None
        
    def load_embeddings(self, embeddings_path: str, vocab_path: str) -> None:
        """
        Load embedding matrix and vocabulary.
        
        Args:
            embeddings_path (str): Path to the embedding matrix (.npy file)
            vocab_path (str): Path to the vocabulary dictionary (.pkl file)
        """
        # Load embedding matrix
        self.embedding_matrix = np.load(embeddings_path)
        
        # Load vocabulary
        self.vocab_to_index = joblib.load(vocab_path)
        self.vocabulary = list(self.vocab_to_index.keys())
        
        logger.info(f"Loaded embeddings: {self.embedding_matrix.shape}")
        logger.info(f"Vocabulary size: {len(self.vocabulary)}")
    
    def export_to_json(self, output_path: str, include_vectors: bool = True,
                      max_vocab_size: Optional[int] = None) -> None:
        """
        Export embeddings to JSON format for Android.
        
        Args:
            output_path (str): Path to save the JSON file
            include_vectors (bool): Whether to include full embedding vectors
            max_vocab_size (Optional[int]): Limit vocabulary size for smaller files
        """
        if self.embedding_matrix is None or self.vocabulary is None:
            raise ValueError("Embeddings not loaded. Call load_embeddings() first.")
        
        logger.info(f"Exporting embeddings to JSON: {output_path}")
        
        # Limit vocabulary size if specified
        vocab_indices = list(range(len(self.vocabulary)))
        if max_vocab_size and max_vocab_size < len(self.vocabulary):
            vocab_indices = vocab_indices[:max_vocab_size]
            logger.info(f"Limiting vocabulary to {max_vocab_size} most frequent words")
        
        # Create export data
        export_data = {
            'metadata': {
                'vocabulary_size': len(vocab_indices),
                'embedding_dimension': self.embedding_matrix.shape[1],
                'model_type': 'Word2Vec',
                'include_vectors': include_vectors
            },
            'vocabulary': {}
        }
        
        # Add vocabulary and embeddings
        for i, vocab_idx in enumerate(vocab_indices):
            word = self.vocabulary[vocab_idx]
            word_data = {'index': i}
            
            if include_vectors:
                # Convert numpy array to list for JSON serialization
                word_data['vector'] = self.embedding_matrix[vocab_idx].tolist()
            
            export_data['vocabulary'][word] = word_data
        
        # Save to JSON
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)
        
        # Log file size
        file_size = os.path.getsize(output_path)
        logger.info(f"JSON export completed. File size: {file_size / 1024:.2f} KB")
    
    def export_to_binary(self, output_dir: str, max_vocab_size: Optional[int] = None) -> None:
        """
        Export embeddings to binary format for efficient Android loading.
        
        Args:
            output_dir (str): Directory to save binary files
            max_vocab_size (Optional[int]): Limit vocabulary size
        """
        if self.embedding_matrix is None or self.vocabulary is None:
            raise ValueError("Embeddings not loaded. Call load_embeddings() first.")
        
        logger.info(f"Exporting embeddings to binary format in: {output_dir}")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Limit vocabulary size if specified
        vocab_indices = list(range(len(self.vocabulary)))
        if max_vocab_size and max_vocab_size < len(self.vocabulary):
            vocab_indices = vocab_indices[:max_vocab_size]
        
        # Export embedding matrix as binary
        selected_embeddings = self.embedding_matrix[vocab_indices]
        embedding_path = os.path.join(output_dir, 'embeddings.bin')
        selected_embeddings.astype(np.float32).tofile(embedding_path)
        
        # Export vocabulary as text file
        vocab_path = os.path.join(output_dir, 'vocabulary.txt')
        with open(vocab_path, 'w', encoding='utf-8') as f:
            for vocab_idx in vocab_indices:
                f.write(f"{self.vocabulary[vocab_idx]}\n")
        
        # Export metadata
        metadata = {
            'vocabulary_size': len(vocab_indices),
            'embedding_dimension': self.embedding_matrix.shape[1],
            'data_type': 'float32',
            'format': 'binary',
            'files': {
                'embeddings': 'embeddings.bin',
                'vocabulary': 'vocabulary.txt'
            }
        }
        
        metadata_path = os.path.join(output_dir, 'metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Log file sizes
        emb_size = os.path.getsize(embedding_path)
        vocab_size = os.path.getsize(vocab_path)
        logger.info(f"Binary export completed:")
        logger.info(f"  Embeddings: {emb_size / 1024:.2f} KB")
        logger.info(f"  Vocabulary: {vocab_size / 1024:.2f} KB")
    
    def create_lookup_table(self, common_words: List[str], 
                           output_path: str) -> None:
        """
        Create a lookup table for most common words for fast Android access.
        
        Args:
            common_words (List[str]): List of most common words to include
            output_path (str): Path to save the lookup table
        """
        if self.embedding_matrix is None or self.vocab_to_index is None:
            raise ValueError("Embeddings not loaded. Call load_embeddings() first.")
        
        logger.info(f"Creating lookup table for {len(common_words)} words")
        
        lookup_table = {}
        found_words = 0
        
        for word in common_words:
            if word in self.vocab_to_index:
                index = self.vocab_to_index[word]
                vector = self.embedding_matrix[index].tolist()
                lookup_table[word] = vector
                found_words += 1
        
        # Add metadata
        export_data = {
            'metadata': {
                'total_words': len(common_words),
                'found_words': found_words,
                'embedding_dimension': self.embedding_matrix.shape[1],
                'type': 'lookup_table'
            },
            'lookup_table': lookup_table
        }
        
        # Save lookup table
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Lookup table created with {found_words}/{len(common_words)} words")
        logger.info(f"Saved to: {output_path}")
    
    def export_android_assets(self, output_dir: str, 
                             include_full_embeddings: bool = True,
                             include_lookup_table: bool = True,
                             max_vocab_size: Optional[int] = 10000,
                             top_words_count: int = 1000) -> Dict[str, str]:
        """
        Export all necessary files for Android deployment.
        
        Args:
            output_dir (str): Directory to save all Android asset files
            include_full_embeddings (bool): Whether to include full embedding matrix
            include_lookup_table (bool): Whether to create a lookup table
            max_vocab_size (Optional[int]): Maximum vocabulary size for full embeddings
            top_words_count (int): Number of top words for lookup table
            
        Returns:
            Dict[str, str]: Dictionary of created file paths
        """
        if self.embedding_matrix is None or self.vocabulary is None:
            raise ValueError("Embeddings not loaded. Call load_embeddings() first.")
        
        logger.info(f"Exporting Android assets to: {output_dir}")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        created_files = {}
        
        # Export full embeddings in binary format
        if include_full_embeddings:
            binary_dir = os.path.join(output_dir, 'embeddings')
            self.export_to_binary(binary_dir, max_vocab_size)
            created_files['embeddings_binary'] = binary_dir
        
        # Create lookup table for common words
        if include_lookup_table:
            # Get most frequent words (assuming they are first in vocabulary)
            top_words = self.vocabulary[:min(top_words_count, len(self.vocabulary))]
            lookup_path = os.path.join(output_dir, 'word_lookup.json')
            self.create_lookup_table(top_words, lookup_path)
            created_files['lookup_table'] = lookup_path
        
        # Create a configuration file for Android
        config = {
            'embedding_dimension': self.embedding_matrix.shape[1],
            'vocabulary_size': len(self.vocabulary),
            'files': {
                'embeddings_binary': 'embeddings/' if include_full_embeddings else None,
                'lookup_table': 'word_lookup.json' if include_lookup_table else None
            },
            'usage_instructions': {
                'preprocessing': 'Tokenize and clean log messages as in training',
                'embedding_lookup': 'Use lookup table for common words, binary for others',
                'averaging': 'Average word embeddings for message-level embedding',
                'normalization': 'Apply same scaler used during training'
            }
        }
        
        config_path = os.path.join(output_dir, 'embedding_config.json')
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        created_files['config'] = config_path
        
        logger.info("Android asset export completed!")
        return created_files


def export_embeddings_for_android(embeddings_matrix_path: str,
                                 vocabulary_path: str,
                                 output_dir: str,
                                 format_type: str = 'all') -> Dict[str, str]:
    """
    Convenience function to export embeddings for Android deployment.
    
    Args:
        embeddings_matrix_path (str): Path to embedding matrix (.npy)
        vocabulary_path (str): Path to vocabulary (.pkl)
        output_dir (str): Output directory for Android assets
        format_type (str): Export format ('json', 'binary', 'all')
        
    Returns:
        Dict[str, str]: Dictionary of created file paths
    """
    exporter = EmbeddingExporter()
    exporter.load_embeddings(embeddings_matrix_path, vocabulary_path)
    
    if format_type == 'all':
        return exporter.export_android_assets(output_dir)
    elif format_type == 'json':
        json_path = os.path.join(output_dir, 'embeddings.json')
        exporter.export_to_json(json_path)
        return {'json': json_path}
    elif format_type == 'binary':
        exporter.export_to_binary(output_dir)
        return {'binary': output_dir}
    else:
        raise ValueError(f"Unknown format_type: {format_type}")


def create_embedding_usage_guide(output_path: str) -> None:
    """
    Create a usage guide for the exported embeddings.
    
    Args:
        output_path (str): Path to save the usage guide
    """
    guide = {
        'title': 'Log Anomaly Detection Embeddings - Usage Guide',
        'overview': 'This package contains pre-trained Word2Vec embeddings for log anomaly detection.',
        'files': {
            'embeddings/': 'Binary embedding matrix and vocabulary files',
            'word_lookup.json': 'Fast lookup table for common words',
            'embedding_config.json': 'Configuration and metadata'
        },
        'usage_steps': [
            '1. Load the embedding configuration from embedding_config.json',
            '2. For common words: use word_lookup.json for fast access',
            '3. For rare words: load from binary files in embeddings/ directory',
            '4. Process log messages: tokenize, clean, and convert to embeddings',
            '5. Average word embeddings to get message-level embedding',
            '6. Apply the same scaler used during training',
            '7. Feed to TFLite anomaly detection model'
        ],
        'android_implementation': {
            'load_lookup_table': 'Parse word_lookup.json to HashMap<String, float[]>',
            'load_binary_embeddings': 'Read embeddings.bin as float32 array',
            'message_processing': 'Tokenize -> lookup embeddings -> average -> scale',
            'memory_optimization': 'Use lookup table for frequent words only'
        },
        'performance_tips': [
            'Cache frequently used embeddings in memory',
            'Use lookup table for 80% of common words',
            'Fallback to binary search for rare words',
            'Consider quantization for memory-constrained devices'
        ]
    }
    
    with open(output_path, 'w') as f:
        json.dump(guide, f, indent=2)
    
    logger.info(f"Usage guide created: {output_path}")