"""
Anomaly Detection Module

This module implements anomaly detection using Isolation Forest to generate pseudo-labels,
then trains a neural network classifier that can be converted to TFLite format.
"""

import numpy as np
import tensorflow as tf
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import logging
import joblib
from typing import Tuple, Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)


class AnomalyDetectionModel:
    """
    A class that combines Isolation Forest for pseudo-labeling and neural network
    for final anomaly detection that can be converted to TFLite.
    """
    
    def __init__(self, contamination: float = 0.1, random_state: int = 42):
        """
        Initialize the anomaly detection model.
        
        Args:
            contamination (float): Expected proportion of anomalies in the data
            random_state (int): Random state for reproducibility
        """
        self.contamination = contamination
        self.random_state = random_state
        self.isolation_forest = None
        self.neural_network = None
        self.scaler = None
        self.input_dim = None
        
    def generate_pseudo_labels(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Generate pseudo-labels using Isolation Forest.
        
        Args:
            embeddings (np.ndarray): Embedding vectors from Word2Vec
            
        Returns:
            np.ndarray: Binary labels (0 = normal, 1 = anomaly)
        """
        logger.info(f"Generating pseudo-labels for {len(embeddings)} samples...")
        
        # Initialize and train Isolation Forest
        self.isolation_forest = IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1
        )
        
        # Fit and predict (-1 for anomalies, 1 for normal)
        predictions = self.isolation_forest.fit_predict(embeddings)
        
        # Convert to binary labels (0 = normal, 1 = anomaly)
        binary_labels = np.where(predictions == -1, 1, 0)
        
        anomaly_count = np.sum(binary_labels)
        logger.info(f"Generated {anomaly_count} anomaly labels ({anomaly_count/len(binary_labels)*100:.2f}%)")
        
        return binary_labels
    
    def create_neural_network(self, input_dim: int) -> tf.keras.Model:
        """
        Create a neural network classifier for anomaly detection.
        
        Args:
            input_dim (int): Input dimension (embedding size)
            
        Returns:
            tf.keras.Model: Neural network model
        """
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(64, activation='relu', name='dense_1'),
            tf.keras.layers.Dropout(0.3, name='dropout_1'),
            tf.keras.layers.Dense(32, activation='relu', name='dense_2'),
            tf.keras.layers.Dropout(0.2, name='dropout_2'),
            tf.keras.layers.Dense(16, activation='relu', name='dense_3'),
            tf.keras.layers.Dense(1, activation='sigmoid', name='output')
        ])
        
        # Compile model
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        return model
    
    def train_neural_network(self, embeddings: np.ndarray, labels: np.ndarray,
                           validation_split: float = 0.2, epochs: int = 50,
                           batch_size: int = 32, verbose: int = 1) -> dict:
        """
        Train the neural network on embeddings with pseudo-labels.
        
        Args:
            embeddings (np.ndarray): Input embedding vectors
            labels (np.ndarray): Binary labels from Isolation Forest
            validation_split (float): Fraction of data to use for validation
            epochs (int): Number of training epochs
            batch_size (int): Training batch size
            verbose (int): Verbosity level
            
        Returns:
            dict: Training history
        """
        logger.info("Training neural network classifier...")
        
        self.input_dim = embeddings.shape[1]
        
        # Normalize features
        self.scaler = StandardScaler()
        embeddings_scaled = self.scaler.fit_transform(embeddings)
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            embeddings_scaled, labels, 
            test_size=validation_split, 
            random_state=self.random_state,
            stratify=labels
        )
        
        # Create model
        self.neural_network = self.create_neural_network(self.input_dim)
        
        # Define callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss', 
                patience=10, 
                restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', 
                factor=0.5, 
                patience=5, 
                min_lr=1e-6
            )
        ]
        
        # Train model
        history = self.neural_network.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )
        
        # Evaluate model
        val_predictions = (self.neural_network.predict(X_val) > 0.5).astype(int)
        
        logger.info("Validation Results:")
        logger.info(f"Classification Report:\n{classification_report(y_val, val_predictions)}")
        
        return history.history
    
    def predict(self, embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict anomalies using the trained neural network.
        
        Args:
            embeddings (np.ndarray): Input embedding vectors
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Predictions and probabilities
        """
        if self.neural_network is None or self.scaler is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        # Scale features
        embeddings_scaled = self.scaler.transform(embeddings)
        
        # Get probabilities
        probabilities = self.neural_network.predict(embeddings_scaled)
        
        # Get binary predictions
        predictions = (probabilities > 0.5).astype(int)
        
        return predictions.flatten(), probabilities.flatten()
    
    def save_model(self, model_path: str, scaler_path: str) -> None:
        """
        Save the trained neural network and scaler.
        
        Args:
            model_path (str): Path to save the neural network
            scaler_path (str): Path to save the scaler
        """
        if self.neural_network is None or self.scaler is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        # Save neural network
        self.neural_network.save(model_path)
        
        # Save scaler
        joblib.dump(self.scaler, scaler_path)
        
        logger.info(f"Neural network saved to {model_path}")
        logger.info(f"Scaler saved to {scaler_path}")
    
    def load_model(self, model_path: str, scaler_path: str) -> None:
        """
        Load the trained neural network and scaler.
        
        Args:
            model_path (str): Path to the saved neural network
            scaler_path (str): Path to the saved scaler
        """
        # Load neural network
        self.neural_network = tf.keras.models.load_model(model_path)
        
        # Load scaler
        self.scaler = joblib.load(scaler_path)
        
        # Get input dimension
        self.input_dim = self.neural_network.layers[0].input_shape[1]
        
        logger.info(f"Neural network loaded from {model_path}")
        logger.info(f"Scaler loaded from {scaler_path}")


def train_anomaly_detector(embeddings: np.ndarray, 
                          contamination: float = 0.1,
                          epochs: int = 50,
                          validation_split: float = 0.2) -> AnomalyDetectionModel:
    """
    Train complete anomaly detection pipeline.
    
    Args:
        embeddings (np.ndarray): Input embedding vectors
        contamination (float): Expected proportion of anomalies
        epochs (int): Number of training epochs
        validation_split (float): Validation data fraction
        
    Returns:
        AnomalyDetectionModel: Trained anomaly detection model
    """
    logger.info("Starting anomaly detection training pipeline...")
    
    # Create model
    model = AnomalyDetectionModel(contamination=contamination)
    
    # Generate pseudo-labels using Isolation Forest
    labels = model.generate_pseudo_labels(embeddings)
    
    # Train neural network
    history = model.train_neural_network(
        embeddings, labels, 
        validation_split=validation_split,
        epochs=epochs
    )
    
    logger.info("Anomaly detection training completed!")
    
    return model


def evaluate_model(model: AnomalyDetectionModel, 
                  test_embeddings: np.ndarray,
                  true_labels: Optional[np.ndarray] = None) -> dict:
    """
    Evaluate the anomaly detection model.
    
    Args:
        model (AnomalyDetectionModel): Trained model
        test_embeddings (np.ndarray): Test embedding vectors
        true_labels (Optional[np.ndarray]): True labels if available
        
    Returns:
        dict: Evaluation results
    """
    predictions, probabilities = model.predict(test_embeddings)
    
    results = {
        'predictions': predictions,
        'probabilities': probabilities,
        'anomaly_rate': np.mean(predictions)
    }
    
    if true_labels is not None:
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        results.update({
            'accuracy': accuracy_score(true_labels, predictions),
            'precision': precision_score(true_labels, predictions, zero_division=0),
            'recall': recall_score(true_labels, predictions, zero_division=0),
            'f1_score': f1_score(true_labels, predictions, zero_division=0)
        })
        
        logger.info(f"Accuracy: {results['accuracy']:.4f}")
        logger.info(f"Precision: {results['precision']:.4f}")
        logger.info(f"Recall: {results['recall']:.4f}")
        logger.info(f"F1-Score: {results['f1_score']:.4f}")
    
    return results