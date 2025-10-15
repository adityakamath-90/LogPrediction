#!/usr/bin/env python3
"""
Demo Script - Log Anomaly Detection Pipeline

This script demonstrates the complete pipeline for training Word2Vec embeddings,
anomaly detection models, and exporting to TensorFlow Lite format for Android deployment.
"""

import os
import sys
import logging
from pathlib import Path

# Add src directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.sample_data import generate_sample_data
from src.data_preprocessing import load_log_data, preprocess_logs, save_preprocessed_data
from src.embeddings_training import train_embeddings
from src.anomaly_detection import train_anomaly_detector, evaluate_model
from src.model_conversion import convert_anomaly_model_to_tflite, create_model_metadata
from src.embedding_export import export_embeddings_for_android, create_embedding_usage_guide
from src.remediation_prediction import RemediationPredictor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class LogAnomalyDetectionPipeline:
    """
    Complete pipeline for log anomaly detection model training and export.
    """
    
    def __init__(self, project_root: str):
        """
        Initialize the pipeline with project paths.
        
        Args:
            project_root (str): Root directory of the project
        """
        self.project_root = Path(project_root)
        self.data_dir = self.project_root / 'data'
        self.export_dir = self.project_root / 'export'
        self.models_dir = self.export_dir / 'models'
        self.embeddings_dir = self.export_dir / 'embeddings'
        self.android_dir = self.export_dir / 'android_assets'
        
        # Create directories
        for dir_path in [self.data_dir, self.export_dir, self.models_dir, 
                        self.embeddings_dir, self.android_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def step1_generate_data(self, num_samples: int = 5000):
        """
        Step 1: Generate synthetic log data for training and testing.
        
        Args:
            num_samples (int): Number of training samples to generate
        """
        logger.info("=== Step 1: Generating Synthetic Log Data ===")
        
        generated_files = generate_sample_data(
            output_dir=str(self.data_dir),
            num_samples=num_samples
        )
        
        logger.info("Generated data files:")
        for key, path in generated_files.items():
            logger.info(f"  {key}: {path}")
        
        return generated_files
    
    def step2_preprocess_data(self):
        """
        Step 2: Preprocess log data for training.
        """
        logger.info("=== Step 2: Preprocessing Log Data ===")
        
        # Load training data
        train_path = self.data_dir / 'train_logs.csv'
        df_train = load_log_data(str(train_path))
        
        # Preprocess training data
        tokenized_train = preprocess_logs(df_train, message_column='message')
        
        # Save preprocessed data
        preprocessed_path = self.data_dir / 'preprocessed_train.pkl'
        save_preprocessed_data(tokenized_train, str(preprocessed_path))
        
        # Load and preprocess test data
        test_path = self.data_dir / 'test_logs.csv'
        df_test = load_log_data(str(test_path))
        tokenized_test = preprocess_logs(df_test, message_column='message')
        
        # Save preprocessed test data
        test_preprocessed_path = self.data_dir / 'preprocessed_test.pkl'
        save_preprocessed_data(tokenized_test, str(test_preprocessed_path))
        
        logger.info(f"Training messages: {len(tokenized_train)}")
        logger.info(f"Test messages: {len(tokenized_test)}")
        
        return {
            'train': tokenized_train,
            'test': tokenized_test,
            'train_labels': df_train['label'].values,
            'test_labels': df_test['label'].values
        }
    
    def step3_train_embeddings(self, tokenized_messages):
        """
        Step 3: Train Word2Vec embeddings on preprocessed log data.
        
        Args:
            tokenized_messages: Tokenized log messages for training
        """
        logger.info("=== Step 3: Training TF-IDF Embeddings ===")
        
        # Convert tokenized messages back to strings for TF-IDF
        string_messages = [' '.join(tokens) for tokens in tokenized_messages]
        
        # Train embeddings with TF-IDF parameters
        embedding_model = train_embeddings(
            string_messages, 
            max_features=1000,  # Reduced for faster training
            ngram_range=(1, 2)
        )
        
        # Save embedding model
        model_path = self.embeddings_dir / 'tfidf_model.pkl'
        embedding_model.save_model(str(model_path))
        
        # Save embedding matrix and vocabulary
        embeddings_path = self.embeddings_dir / 'embeddings.npy'
        embedding_model.save_embeddings_matrix(str(embeddings_path))
        
        logger.info(f"Embedding model trained with {len(embedding_model.vocabulary)} vocabulary terms")
        
        return embedding_model
    
    def step4_train_anomaly_detector(self, embedding_model, train_data, test_data):
        """
        Step 4: Train anomaly detection model using embeddings.
        
        Args:
            embedding_model: Trained Word2Vec model
            train_data: Training data dictionary
            test_data: Test data dictionary
        """
        logger.info("=== Step 4: Training Anomaly Detection Model ===")
        
        # Convert training messages to embeddings
        from src.embeddings_training import process_log_batch
        
        # Convert tokenized messages back to strings
        train_strings = [' '.join(tokens) for tokens in train_data['train']]
        test_strings = [' '.join(tokens) for tokens in train_data['test']]
        
        train_embeddings = process_log_batch(train_strings, embedding_model)
        test_embeddings = process_log_batch(test_strings, embedding_model)
        
        # Train anomaly detection model
        anomaly_model = train_anomaly_detector(
            embeddings=train_embeddings,
            contamination=0.1,
            epochs=100,
            validation_split=0.2
        )
        
        # Save anomaly model
        model_path = self.models_dir / 'anomaly_model.h5'
        scaler_path = self.models_dir / 'anomaly_scaler.pkl'
        anomaly_model.save_model(str(model_path), str(scaler_path))
        
        # Evaluate on test data
        test_results = evaluate_model(
            anomaly_model, 
            test_embeddings,
            test_data['test_labels']
        )
        
        logger.info("Test Results:")
        for metric, value in test_results.items():
            if isinstance(value, (int, float)):
                logger.info(f"  {metric}: {value:.4f}")
        
        # Demo remediation prediction for test logs
        self._demo_remediation(test_strings, test_embeddings, anomaly_model)
        
        return anomaly_model, train_embeddings
    
    def _demo_remediation(self, test_logs, test_embeddings, anomaly_model):
        """
        Demonstrate remediation prediction for test logs.
        
        Args:
            test_logs: List of test log messages
            test_embeddings: Test log embeddings
            anomaly_model: Trained anomaly detection model
        """
        logger.info("=== Demonstrating Remediation Prediction ===")
        
        # Initialize remediation predictor
        predictor = RemediationPredictor()
        
        # Get anomaly predictions
        predictions = anomaly_model.predict(test_embeddings)
        anomaly_flags = predictions['predictions']
        anomaly_scores = predictions['scores']
        
        # Sample first 10 logs for demo
        sample_size = min(10, len(test_logs))
        sample_logs = test_logs[:sample_size]
        sample_flags = anomaly_flags[:sample_size]
        sample_scores = anomaly_scores[:sample_size]
        
        # Predict remediation
        remediations = predictor.predict_batch(sample_logs, sample_flags, sample_scores)
        
        logger.info(f"\nShowing remediation for {sample_size} test logs:\n")
        for i, (log, is_anomaly, score, rem) in enumerate(zip(sample_logs, sample_flags, sample_scores, remediations)):
            if is_anomaly:
                logger.info(f"Log #{i+1}: {log[:60]}...")
                logger.info(f"  ⚠️  Anomaly Score: {score:.3f}")
                logger.info(f"  📋 Category: {rem['category']}")
                logger.info(f"  🔴 Severity: {rem['severity']}")
                logger.info(f"  💡 Remediation: {rem['remediation']}")
                logger.info(f"  ✓  Confidence: {rem['confidence']:.2f}")
                logger.info("")
        
        # Get statistics
        stats = predictor.get_statistics(remediations)
        logger.info("="*60)
        logger.info("Remediation Statistics:")
        logger.info(f"  Total Logs: {stats['total_predictions']}")
        logger.info(f"  Severity Distribution: {stats['severity_distribution']}")
        logger.info(f"  Category Distribution: {stats['category_distribution']}")
        logger.info(f"  Average Confidence: {stats['average_confidence']:.2f}")
        logger.info("="*60)

    
    def step5_convert_to_tflite(self, train_embeddings):
        """
        Step 5: Convert neural network model to TensorFlow Lite format.
        
        Args:
            train_embeddings: Training embeddings for quantization
        """
        logger.info("=== Step 5: Converting Model to TensorFlow Lite ===")
        
        model_path = self.models_dir / 'anomaly_model.h5'
        
        # Convert with different quantization options
        quantization_options = ['dynamic', 'float16']
        converted_models = {}
        
        for quant_type in quantization_options:
            output_path = self.models_dir / f'anomaly_model_{quant_type}.tflite'
            
            try:
                convert_anomaly_model_to_tflite(
                    model_path=str(model_path),
                    scaler_data=train_embeddings,
                    output_path=str(output_path),
                    quantization=quant_type
                )
                converted_models[quant_type] = str(output_path)
                
                # Create metadata
                metadata = create_model_metadata(str(output_path))
                metadata_path = self.models_dir / f'model_metadata_{quant_type}.json'
                
                import json
                with open(metadata_path, 'w') as f:
                    json.dump(metadata, f, indent=2)
                
            except Exception as e:
                logger.error(f"Failed to convert with {quant_type} quantization: {e}")
        
        return converted_models
    
    def step6_export_for_android(self):
        """
        Step 6: Export embeddings and models for Android deployment.
        """
        logger.info("=== Step 6: Exporting for Android Deployment ===")
        
        # Export embeddings
        embeddings_matrix_path = str(self.embeddings_dir / 'embeddings_matrix.npy')
        embeddings_vocab_path = str(self.embeddings_dir / 'embeddings_vocab.pkl')
        
        android_files = export_embeddings_for_android(
            embeddings_matrix_path=embeddings_matrix_path,
            vocabulary_path=embeddings_vocab_path,
            output_dir=str(self.android_dir),
            format_type='all'
        )
        
        # Copy TFLite models to Android assets
        import shutil
        tflite_models = []
        for model_file in self.models_dir.glob('*.tflite'):
            dest_path = self.android_dir / model_file.name
            shutil.copy2(model_file, dest_path)
            tflite_models.append(str(dest_path))
        
        # Copy scaler
        scaler_src = self.models_dir / 'anomaly_scaler.pkl'
        scaler_dest = self.android_dir / 'anomaly_scaler.pkl'
        if scaler_src.exists():
            shutil.copy2(scaler_src, scaler_dest)
        
        # Create usage guide
        guide_path = self.android_dir / 'usage_guide.json'
        create_embedding_usage_guide(str(guide_path))
        
        logger.info("Android deployment files:")
        for key, path in android_files.items():
            logger.info(f"  {key}: {path}")
        
        logger.info("TFLite models:")
        for model_path in tflite_models:
            logger.info(f"  {model_path}")
        
        return android_files, tflite_models
    
    def run_complete_pipeline(self, num_samples: int = 5000):
        """
        Run the complete pipeline from data generation to Android export.
        
        Args:
            num_samples (int): Number of training samples to generate
        """
        logger.info("🚀 Starting Log Anomaly Detection Pipeline")
        logger.info(f"Project root: {self.project_root}")
        
        try:
            # Step 1: Generate synthetic data
            data_files = self.step1_generate_data(num_samples)
            
            # Step 2: Preprocess data
            processed_data = self.step2_preprocess_data()
            
            # Step 3: Train embeddings
            embedding_model = self.step3_train_embeddings(processed_data['train'])
            
            # Step 4: Train anomaly detector
            anomaly_model, train_embeddings = self.step4_train_anomaly_detector(
                embedding_model, processed_data, processed_data
            )
            
            # Step 5: Convert to TFLite
            tflite_models = self.step5_convert_to_tflite(train_embeddings)
            
            # Step 6: Export for Android
            android_files, android_models = self.step6_export_for_android()
            
            # Summary
            logger.info("✅ Pipeline completed successfully!")
            logger.info(f"📁 Export directory: {self.export_dir}")
            logger.info(f"📱 Android assets: {self.android_dir}")
            logger.info(f"🤖 TFLite models: {len(tflite_models)}")
            
            return {
                'data_files': data_files,
                'tflite_models': tflite_models,
                'android_files': android_files,
                'export_dir': str(self.export_dir)
            }
            
        except Exception as e:
            logger.error(f"❌ Pipeline failed: {str(e)}")
            raise


def main():
    """
    Main function to run the demo pipeline.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Log Anomaly Detection Demo Pipeline')
    parser.add_argument('--samples', type=int, default=5000, 
                       help='Number of training samples to generate')
    parser.add_argument('--project-root', type=str, default='.', 
                       help='Project root directory')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = LogAnomalyDetectionPipeline(args.project_root)
    
    # Run complete pipeline
    results = pipeline.run_complete_pipeline(args.samples)
    
    print("\n" + "="*60)
    print("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"📊 Generated {args.samples} training samples")
    print(f"📁 Export directory: {results['export_dir']}")
    print(f"🤖 TFLite models: {len(results['tflite_models'])}")
    print(f"📱 Android assets ready for deployment")
    print("="*60)


if __name__ == '__main__':
    main()