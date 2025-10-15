"""
Model Conversion Module

This module handles converting TensorFlow models to TensorFlow Lite format
with post-training quantization for mobile deployment.
"""

import tensorflow as tf
import numpy as np
import logging
import os
from typing import Optional, List

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TFLiteConverter:
    """
    A class to handle TensorFlow to TensorFlow Lite model conversion
    with various optimization options.
    """
    
    def __init__(self):
        """Initialize the TFLite converter."""
        self.converter = None
        self.tflite_model = None
        
    def convert_keras_model(self, model: tf.keras.Model, 
                           quantization: str = 'dynamic',
                           representative_data: Optional[np.ndarray] = None) -> bytes:
        """
        Convert a Keras model to TensorFlow Lite format.
        
        Args:
            model (tf.keras.Model): Trained Keras model
            quantization (str): Type of quantization ('none', 'dynamic', 'int8', 'float16')
            representative_data (Optional[np.ndarray]): Representative dataset for int8 quantization
            
        Returns:
            bytes: TensorFlow Lite model as bytes
        """
        logger.info(f"Converting Keras model to TFLite with {quantization} quantization...")
        
        # Create converter from Keras model
        self.converter = tf.lite.TFLiteConverter.from_keras_model(model)
        
        # Set optimization flags based on quantization type
        if quantization == 'none':
            logger.info("Converting without quantization")
            pass  # No optimization flags
            
        elif quantization == 'dynamic':
            logger.info("Applying dynamic range quantization")
            self.converter.optimizations = [tf.lite.Optimize.DEFAULT]
            
        elif quantization == 'float16':
            logger.info("Applying float16 quantization")
            self.converter.optimizations = [tf.lite.Optimize.DEFAULT]
            self.converter.target_spec.supported_types = [tf.float16]
            
        elif quantization == 'int8':
            if representative_data is None:
                raise ValueError("Representative data required for int8 quantization")
            
            logger.info("Applying int8 quantization")
            self.converter.optimizations = [tf.lite.Optimize.DEFAULT]
            
            # Set representative dataset
            def representative_dataset():
                for i in range(min(100, len(representative_data))):
                    # Yield data in the correct format
                    yield [representative_data[i:i+1].astype(np.float32)]
            
            self.converter.representative_dataset = representative_dataset
            self.converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            self.converter.inference_input_type = tf.int8
            self.converter.inference_output_type = tf.int8
        
        else:
            raise ValueError(f"Unknown quantization type: {quantization}")
        
        # Convert the model
        try:
            self.tflite_model = self.converter.convert()
            logger.info("Model conversion successful")
            return self.tflite_model
        except Exception as e:
            logger.error(f"Model conversion failed: {str(e)}")
            raise
    
    def save_tflite_model(self, tflite_model: bytes, output_path: str) -> None:
        """
        Save TensorFlow Lite model to file.
        
        Args:
            tflite_model (bytes): TensorFlow Lite model as bytes
            output_path (str): Path to save the .tflite file
        """
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        
        # Get file size for logging
        file_size = os.path.getsize(output_path)
        logger.info(f"TFLite model saved to {output_path}")
        logger.info(f"Model size: {file_size / 1024:.2f} KB")
    
    def get_model_info(self, tflite_model: bytes) -> dict:
        """
        Get information about the TensorFlow Lite model.
        
        Args:
            tflite_model (bytes): TensorFlow Lite model as bytes
            
        Returns:
            dict: Model information including input/output details
        """
        # Load interpreter
        interpreter = tf.lite.Interpreter(model_content=tflite_model)
        interpreter.allocate_tensors()
        
        # Get input and output details
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        info = {
            'model_size_bytes': len(tflite_model),
            'input_details': input_details,
            'output_details': output_details,
            'num_inputs': len(input_details),
            'num_outputs': len(output_details)
        }
        
        # Log basic information
        logger.info(f"Model size: {info['model_size_bytes'] / 1024:.2f} KB")
        logger.info(f"Number of inputs: {info['num_inputs']}")
        logger.info(f"Number of outputs: {info['num_outputs']}")
        
        for i, input_detail in enumerate(input_details):
            logger.info(f"Input {i}: shape={input_detail['shape']}, dtype={input_detail['dtype']}")
        
        for i, output_detail in enumerate(output_details):
            logger.info(f"Output {i}: shape={output_detail['shape']}, dtype={output_detail['dtype']}")
        
        return info


class TFLiteModelTester:
    """
    A class to test TensorFlow Lite models with sample data.
    """
    
    def __init__(self, tflite_model_path: str):
        """
        Initialize the TFLite model tester.
        
        Args:
            tflite_model_path (str): Path to the .tflite model file
        """
        self.interpreter = tf.lite.Interpreter(model_path=tflite_model_path)
        self.interpreter.allocate_tensors()
        
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
    def predict(self, input_data: np.ndarray) -> np.ndarray:
        """
        Make predictions using the TFLite model.
        
        Args:
            input_data (np.ndarray): Input data for prediction
            
        Returns:
            np.ndarray: Model predictions
        """
        # Ensure input data has correct shape and dtype
        input_data = input_data.astype(self.input_details[0]['dtype'])
        
        # Set input tensor
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        
        # Run inference
        self.interpreter.invoke()
        
        # Get output
        output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
        
        return output_data
    
    def test_model_accuracy(self, test_data: np.ndarray, 
                          original_model: tf.keras.Model,
                          tolerance: float = 1e-3) -> dict:
        """
        Test TFLite model accuracy against original Keras model.
        
        Args:
            test_data (np.ndarray): Test input data
            original_model (tf.keras.Model): Original Keras model
            tolerance (float): Acceptable difference between predictions
            
        Returns:
            dict: Accuracy test results
        """
        logger.info("Testing TFLite model accuracy...")
        
        # Get predictions from both models
        keras_predictions = original_model.predict(test_data)
        tflite_predictions = []
        
        for i in range(len(test_data)):
            pred = self.predict(test_data[i:i+1])
            tflite_predictions.append(pred[0])
        
        tflite_predictions = np.array(tflite_predictions)
        
        # Calculate differences
        abs_diff = np.abs(keras_predictions.flatten() - tflite_predictions.flatten())
        max_diff = np.max(abs_diff)
        mean_diff = np.mean(abs_diff)
        
        # Check if within tolerance
        within_tolerance = np.all(abs_diff <= tolerance)
        
        results = {
            'max_difference': max_diff,
            'mean_difference': mean_diff,
            'within_tolerance': within_tolerance,
            'tolerance': tolerance,
            'num_samples_tested': len(test_data)
        }
        
        logger.info(f"Max difference: {max_diff:.6f}")
        logger.info(f"Mean difference: {mean_diff:.6f}")
        logger.info(f"Within tolerance ({tolerance}): {within_tolerance}")
        
        return results


def convert_anomaly_model_to_tflite(model_path: str, 
                                   scaler_data: np.ndarray,
                                   output_path: str,
                                   quantization: str = 'dynamic') -> str:
    """
    Convert an anomaly detection model to TensorFlow Lite format.
    
    Args:
        model_path (str): Path to the saved Keras model
        scaler_data (np.ndarray): Representative data for quantization
        output_path (str): Path to save the .tflite model
        quantization (str): Type of quantization to apply
        
    Returns:
        str: Path to the saved TFLite model
    """
    logger.info(f"Converting model from {model_path} to TFLite...")
    
    # Load the Keras model
    model = tf.keras.models.load_model(model_path)
    
    # Create converter
    converter = TFLiteConverter()
    
    # Convert model
    tflite_model = converter.convert_keras_model(
        model, 
        quantization=quantization,
        representative_data=scaler_data if quantization == 'int8' else None
    )
    
    # Save TFLite model
    converter.save_tflite_model(tflite_model, output_path)
    
    # Get model information
    model_info = converter.get_model_info(tflite_model)
    
    return output_path


def batch_convert_models(model_configs: List[dict]) -> List[str]:
    """
    Convert multiple models to TFLite format.
    
    Args:
        model_configs (List[dict]): List of model configuration dictionaries
            Each dict should contain: model_path, output_path, quantization, scaler_data
            
    Returns:
        List[str]: List of output paths for converted models
    """
    converted_models = []
    
    for config in model_configs:
        try:
            output_path = convert_anomaly_model_to_tflite(
                model_path=config['model_path'],
                scaler_data=config.get('scaler_data'),
                output_path=config['output_path'],
                quantization=config.get('quantization', 'dynamic')
            )
            converted_models.append(output_path)
            
        except Exception as e:
            logger.error(f"Failed to convert model {config['model_path']}: {str(e)}")
            
    return converted_models


def create_model_metadata(tflite_model_path: str, 
                         input_description: str = "Log embedding vector",
                         output_description: str = "Anomaly probability") -> dict:
    """
    Create metadata for the TFLite model for documentation.
    
    Args:
        tflite_model_path (str): Path to the TFLite model
        input_description (str): Description of model input
        output_description (str): Description of model output
        
    Returns:
        dict: Model metadata
    """
    # Get model info
    with open(tflite_model_path, 'rb') as f:
        tflite_model = f.read()
    
    converter = TFLiteConverter()
    model_info = converter.get_model_info(tflite_model)
    
    metadata = {
        'model_file': os.path.basename(tflite_model_path),
        'model_size_kb': model_info['model_size_bytes'] / 1024,
        'input_shape': model_info['input_details'][0]['shape'].tolist(),
        'input_dtype': str(model_info['input_details'][0]['dtype']),
        'input_description': input_description,
        'output_shape': model_info['output_details'][0]['shape'].tolist(),
        'output_dtype': str(model_info['output_details'][0]['dtype']),
        'output_description': output_description,
        'usage': {
            'preprocessing': "Scale input using the provided scaler",
            'postprocessing': "Threshold output at 0.5 for binary classification",
            'interpretation': "Output > 0.5 indicates anomaly"
        }
    }
    
    return metadata