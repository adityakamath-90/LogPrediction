"""
Sample Data Generator

This module generates synthetic log data for demonstration purposes.
It creates realistic-looking log messages for training and testing the anomaly detection pipeline.
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
from typing import List, Dict, Tuple
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set random seeds for reproducibility
random.seed(42)
np.random.seed(42)


class LogDataGenerator:
    """
    A class to generate synthetic log data with normal and anomalous patterns.
    """
    
    def __init__(self):
        """Initialize the log data generator with predefined templates and components."""
        
        # Normal log message templates
        self.normal_templates = [
            "User {user_id} successfully logged in from {ip_address}",
            "Database connection established for user {user_id}",
            "File {filename} uploaded successfully by user {user_id}",
            "HTTP GET request to {endpoint} returned status 200",
            "HTTP POST request to {endpoint} completed successfully", 
            "Cache hit for key {cache_key}",
            "Background task {task_name} completed successfully",
            "User {user_id} accessed resource {resource}",
            "Email sent to {email} successfully",
            "Configuration loaded from {config_file}",
            "Service {service_name} started on port {port}",
            "Backup completed for database {db_name}",
            "User {user_id} logged out successfully",
            "Health check passed for service {service_name}",
            "API rate limit check passed for user {user_id}",
        ]
        
        # Anomalous log message templates
        self.anomaly_templates = [
            "CRITICAL: Database connection failed after {retry_count} retries",
            "ERROR: Unauthorized access attempt from {ip_address}",
            "ALERT: Multiple failed login attempts for user {user_id}",
            "ERROR: File {filename} not found during upload",
            "CRITICAL: Service {service_name} crashed with exit code {error_code}",
            "ERROR: Memory usage exceeded threshold: {memory_usage}MB",
            "ALERT: Suspicious activity detected from {ip_address}",
            "ERROR: API rate limit exceeded for user {user_id}",
            "CRITICAL: Disk space critically low: {disk_usage}%",
            "ERROR: Invalid authentication token for user {user_id}",
            "ALERT: Unusual data access pattern detected",
            "ERROR: Network timeout connecting to {service_name}",
            "CRITICAL: Data corruption detected in {db_name}",
            "ERROR: SSL certificate expired for {domain}",
            "ALERT: Potential SQL injection attempt from {ip_address}",
        ]
        
        # Data components for realistic log generation
        self.components = {
            'user_ids': [f'user_{i:04d}' for i in range(1000, 9999)],
            'ip_addresses': [
                f'{random.randint(1, 255)}.{random.randint(1, 255)}.{random.randint(1, 255)}.{random.randint(1, 255)}'
                for _ in range(100)
            ],
            'filenames': ['document.pdf', 'image.jpg', 'data.csv', 'config.json', 'log.txt', 'report.xlsx'],
            'endpoints': ['/api/users', '/api/data', '/dashboard', '/login', '/upload', '/download'],
            'cache_keys': ['user_session_123', 'product_data_456', 'config_cache_789'],
            'task_names': ['backup_task', 'cleanup_task', 'sync_task', 'report_generation'],
            'emails': ['user@example.com', 'admin@company.com', 'support@service.com'],
            'config_files': ['app.config', 'database.config', 'logging.config'],
            'service_names': ['auth_service', 'data_service', 'notification_service', 'payment_service'],
            'ports': ['8080', '3000', '5432', '6379', '27017'],
            'db_names': ['users_db', 'products_db', 'analytics_db', 'logs_db'],
            'resources': ['/profile', '/settings', '/reports', '/analytics'],
            'retry_count': ['3', '5', '10'],
            'error_codes': ['1', '2', '137', '255'],
            'memory_usage': [str(random.randint(500, 2000)) for _ in range(20)],
            'disk_usage': [str(random.randint(85, 99)) for _ in range(20)],
            'domains': ['api.example.com', 'secure.company.com', 'auth.service.com']
        }
    
    def generate_log_message(self, is_anomaly: bool = False) -> str:
        """
        Generate a single log message.
        
        Args:
            is_anomaly (bool): Whether to generate an anomalous message
            
        Returns:
            str: Generated log message
        """
        # Choose template based on type
        templates = self.anomaly_templates if is_anomaly else self.normal_templates
        template = random.choice(templates)
        
        # Fill template with random components
        message = template
        for key, values in self.components.items():
            if f'{{{key}}}' in message:
                message = message.replace(f'{{{key}}}', random.choice(values))
        
        return message
    
    def add_timestamp(self, message: str, base_time: datetime = None) -> str:
        """
        Add timestamp to a log message.
        
        Args:
            message (str): Log message without timestamp
            base_time (datetime): Base time for timestamp generation
            
        Returns:
            str: Log message with timestamp
        """
        if base_time is None:
            base_time = datetime.now()
        
        # Add random seconds offset
        offset = timedelta(seconds=random.randint(0, 86400))  # Within a day
        timestamp = base_time + offset
        
        # Format timestamp
        timestamp_str = timestamp.strftime("%Y-%m-%d %H:%M:%S")
        
        return f"[{timestamp_str}] {message}"
    
    def generate_dataset(self, total_samples: int, anomaly_ratio: float = 0.1,
                        include_timestamps: bool = True) -> pd.DataFrame:
        """
        Generate a complete dataset of log messages.
        
        Args:
            total_samples (int): Total number of log messages to generate
            anomaly_ratio (float): Proportion of anomalous messages
            include_timestamps (bool): Whether to include timestamps
            
        Returns:
            pd.DataFrame: Generated dataset with columns ['message', 'label']
        """
        logger.info(f"Generating {total_samples} log messages with {anomaly_ratio*100:.1f}% anomalies")
        
        messages = []
        labels = []
        
        # Calculate number of anomalies
        num_anomalies = int(total_samples * anomaly_ratio)
        num_normal = total_samples - num_anomalies
        
        base_time = datetime.now() - timedelta(days=30)  # Start from 30 days ago
        
        # Generate normal messages
        for _ in range(num_normal):
            message = self.generate_log_message(is_anomaly=False)
            if include_timestamps:
                message = self.add_timestamp(message, base_time)
            messages.append(message)
            labels.append(0)  # 0 = normal
        
        # Generate anomalous messages
        for _ in range(num_anomalies):
            message = self.generate_log_message(is_anomaly=True)
            if include_timestamps:
                message = self.add_timestamp(message, base_time)
            messages.append(message)
            labels.append(1)  # 1 = anomaly
        
        # Create DataFrame
        df = pd.DataFrame({
            'message': messages,
            'label': labels
        })
        
        # Shuffle the dataset
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        logger.info(f"Generated dataset: {len(df)} samples")
        logger.info(f"Normal messages: {sum(df['label'] == 0)}")
        logger.info(f"Anomalous messages: {sum(df['label'] == 1)}")
        
        return df
    
    def generate_streaming_data(self, duration_hours: int = 24, 
                              messages_per_hour: int = 100,
                              anomaly_rate_per_hour: float = 0.1) -> pd.DataFrame:
        """
        Generate streaming log data with temporal patterns.
        
        Args:
            duration_hours (int): Duration of log generation in hours
            messages_per_hour (int): Average messages per hour
            anomaly_rate_per_hour (float): Anomaly rate per hour
            
        Returns:
            pd.DataFrame: Time-series log dataset
        """
        logger.info(f"Generating {duration_hours} hours of streaming log data")
        
        all_messages = []
        all_labels = []
        all_timestamps = []
        
        base_time = datetime.now() - timedelta(hours=duration_hours)
        
        for hour in range(duration_hours):
            # Add some randomness to messages per hour
            num_messages = max(1, int(np.random.poisson(messages_per_hour)))
            num_anomalies = int(num_messages * anomaly_rate_per_hour)
            num_normal = num_messages - num_anomalies
            
            hour_start = base_time + timedelta(hours=hour)
            
            # Generate messages for this hour
            hour_messages = []
            hour_labels = []
            hour_timestamps = []
            
            # Normal messages
            for _ in range(num_normal):
                message = self.generate_log_message(is_anomaly=False)
                # Random time within the hour
                minute = random.randint(0, 59)
                second = random.randint(0, 59)
                timestamp = hour_start + timedelta(minutes=minute, seconds=second)
                
                hour_messages.append(message)
                hour_labels.append(0)
                hour_timestamps.append(timestamp)
            
            # Anomalous messages
            for _ in range(num_anomalies):
                message = self.generate_log_message(is_anomaly=True)
                # Random time within the hour
                minute = random.randint(0, 59)
                second = random.randint(0, 59)
                timestamp = hour_start + timedelta(minutes=minute, seconds=second)
                
                hour_messages.append(message)
                hour_labels.append(1)
                hour_timestamps.append(timestamp)
            
            all_messages.extend(hour_messages)
            all_labels.extend(hour_labels)
            all_timestamps.extend(hour_timestamps)
        
        # Create DataFrame
        df = pd.DataFrame({
            'timestamp': all_timestamps,
            'message': all_messages,
            'label': all_labels
        })
        
        # Sort by timestamp
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        logger.info(f"Generated streaming dataset: {len(df)} samples over {duration_hours} hours")
        
        return df


def generate_sample_data(output_dir: str, num_samples: int = 10000) -> Dict[str, str]:
    """
    Generate sample datasets and save them to files.
    
    Args:
        output_dir (str): Directory to save the generated data files
        num_samples (int): Number of samples to generate
        
    Returns:
        Dict[str, str]: Dictionary of generated file paths
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    generator = LogDataGenerator()
    generated_files = {}
    
    # Generate training dataset
    logger.info("Generating training dataset...")
    train_df = generator.generate_dataset(
        total_samples=num_samples, 
        anomaly_ratio=0.1,
        include_timestamps=True
    )
    train_path = os.path.join(output_dir, 'train_logs.csv')
    train_df.to_csv(train_path, index=False)
    generated_files['train'] = train_path
    
    # Generate test dataset
    logger.info("Generating test dataset...")
    test_df = generator.generate_dataset(
        total_samples=int(num_samples * 0.2), 
        anomaly_ratio=0.15,  # Slightly higher anomaly rate for testing
        include_timestamps=True
    )
    test_path = os.path.join(output_dir, 'test_logs.csv')
    test_df.to_csv(test_path, index=False)
    generated_files['test'] = test_path
    
    # Generate streaming dataset
    logger.info("Generating streaming dataset...")
    streaming_df = generator.generate_streaming_data(
        duration_hours=48,
        messages_per_hour=200,
        anomaly_rate_per_hour=0.08
    )
    streaming_path = os.path.join(output_dir, 'streaming_logs.csv')
    streaming_df.to_csv(streaming_path, index=False)
    generated_files['streaming'] = streaming_path
    
    # Generate demo dataset (smaller for quick testing)
    logger.info("Generating demo dataset...")
    demo_df = generator.generate_dataset(
        total_samples=1000, 
        anomaly_ratio=0.2,
        include_timestamps=False
    )
    demo_path = os.path.join(output_dir, 'demo_logs.csv')
    demo_df.to_csv(demo_path, index=False)
    generated_files['demo'] = demo_path
    
    # Create data description
    description = {
        'datasets': {
            'train_logs.csv': {
                'samples': len(train_df),
                'anomaly_rate': 0.1,
                'description': 'Main training dataset with timestamps'
            },
            'test_logs.csv': {
                'samples': len(test_df),
                'anomaly_rate': 0.15,
                'description': 'Test dataset for model evaluation'
            },
            'streaming_logs.csv': {
                'samples': len(streaming_df),
                'duration_hours': 48,
                'description': 'Time-series streaming data simulation'
            },
            'demo_logs.csv': {
                'samples': len(demo_df),
                'anomaly_rate': 0.2,
                'description': 'Small dataset for quick demos'
            }
        },
        'columns': {
            'message': 'Raw log message text',
            'label': 'Binary label (0=normal, 1=anomaly)',
            'timestamp': 'Message timestamp (where applicable)'
        }
    }
    
    # Save data description
    import json
    desc_path = os.path.join(output_dir, 'data_description.json')
    with open(desc_path, 'w') as f:
        json.dump(description, f, indent=2, default=str)
    generated_files['description'] = desc_path
    
    logger.info(f"Sample data generation completed!")
    logger.info(f"Files saved to: {output_dir}")
    
    return generated_files


if __name__ == "__main__":
    # Generate sample data when run directly
    output_directory = "../data"
    files = generate_sample_data(output_directory, num_samples=5000)
    
    print("Generated files:")
    for key, path in files.items():
        print(f"  {key}: {path}")