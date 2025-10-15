"""
Remediation Prediction Module

This module implements rule-based remediation suggestion for detected anomalies.
Since labeled data is not available, it uses keyword matching and pattern recognition
to suggest appropriate remediation steps.
"""
import json
import logging
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RemediationPredictor:
    """
    A class that suggests remediation steps for log messages based on pattern matching.
    This is a rule-based approach suitable for scenarios without labeled training data.
    """
    
    def __init__(self, remediation_guide_path: str = None):
        """
        Initialize the remediation predictor.
        
        Args:
            remediation_guide_path: Path to the remediation guide JSON file
        """
        if remediation_guide_path is None:
            # Default path
            remediation_guide_path = Path(__file__).parent.parent / 'data' / 'remediation_guide.json'
        
        self.remediation_guide_path = Path(remediation_guide_path)
        self.remediations = {}
        self.default_remediation = {}
        self.load_remediation_guide()
        
    def load_remediation_guide(self) -> None:
        """Load the remediation guide from JSON file."""
        try:
            with open(self.remediation_guide_path, 'r') as f:
                data = json.load(f)
                self.remediations = data.get('remediations', {})
                self.default_remediation = data.get('default_remediation', {
                    'remediation': 'Review logs for details. Contact support if issue persists.',
                    'severity': 'low'
                })
            logger.info(f"Loaded {len(self.remediations)} remediation patterns")
        except Exception as e:
            logger.error(f"Error loading remediation guide: {e}")
            self.remediations = {}
            
    def predict_remediation(self, log_message: str, is_anomaly: bool = False, 
                          anomaly_score: float = 0.0) -> Dict:
        """
        Predict remediation for a given log message.
        
        Args:
            log_message: The log message to analyze
            is_anomaly: Whether the log was detected as an anomaly
            anomaly_score: The anomaly score (0-1, higher = more anomalous)
            
        Returns:
            Dictionary containing remediation info
        """
        if not is_anomaly:
            return {
                'remediation': 'No action needed - log appears normal',
                'severity': 'none',
                'category': 'normal',
                'confidence': 1.0,
                'matched_patterns': []
            }
        
        # Convert to lowercase for case-insensitive matching
        log_lower = log_message.lower()
        
        # Find matching patterns
        matches = []
        for category, info in self.remediations.items():
            patterns = info.get('patterns', [])
            matched_patterns = [p for p in patterns if p.lower() in log_lower]
            
            if matched_patterns:
                matches.append({
                    'category': category,
                    'remediation': info.get('remediation'),
                    'severity': info.get('severity'),
                    'matched_patterns': matched_patterns,
                    'match_count': len(matched_patterns)
                })
        
        # Sort by number of matched patterns
        matches.sort(key=lambda x: x['match_count'], reverse=True)
        
        if matches:
            # Use the best match
            best_match = matches[0]
            confidence = min(0.5 + (best_match['match_count'] * 0.1) + (anomaly_score * 0.4), 1.0)
            
            return {
                'remediation': best_match['remediation'],
                'severity': best_match['severity'],
                'category': best_match['category'],
                'confidence': confidence,
                'matched_patterns': best_match['matched_patterns'],
                'all_matches': [{'category': m['category'], 'match_count': m['match_count']} 
                               for m in matches]
            }
        else:
            # No patterns matched, use default
            return {
                'remediation': self.default_remediation.get('remediation'),
                'severity': 'unknown',
                'category': 'unknown',
                'confidence': anomaly_score,
                'matched_patterns': [],
                'all_matches': []
            }
    
    def predict_batch(self, log_messages: List[str], 
                     anomaly_flags: List[bool],
                     anomaly_scores: Optional[List[float]] = None) -> List[Dict]:
        """
        Predict remediation for a batch of log messages.
        
        Args:
            log_messages: List of log messages
            anomaly_flags: List of boolean flags indicating anomalies
            anomaly_scores: Optional list of anomaly scores
            
        Returns:
            List of remediation dictionaries
        """
        if anomaly_scores is None:
            anomaly_scores = [1.0 if flag else 0.0 for flag in anomaly_flags]
        
        results = []
        for log, is_anomaly, score in zip(log_messages, anomaly_flags, anomaly_scores):
            result = self.predict_remediation(log, is_anomaly, score)
            results.append(result)
        
        return results
    
    def get_statistics(self, predictions: List[Dict]) -> Dict:
        """
        Get statistics about remediation predictions.
        
        Args:
            predictions: List of prediction results
            
        Returns:
            Dictionary with statistics
        """
        total = len(predictions)
        if total == 0:
            return {}
        
        # Count by severity
        severity_counts = {}
        category_counts = {}
        
        for pred in predictions:
            severity = pred.get('severity', 'unknown')
            category = pred.get('category', 'unknown')
            
            severity_counts[severity] = severity_counts.get(severity, 0) + 1
            category_counts[category] = category_counts.get(category, 0) + 1
        
        return {
            'total_predictions': total,
            'severity_distribution': severity_counts,
            'category_distribution': category_counts,
            'average_confidence': np.mean([p.get('confidence', 0) for p in predictions])
        }
    
    def add_custom_pattern(self, category: str, patterns: List[str], 
                          remediation: str, severity: str = 'medium') -> None:
        """
        Add a custom remediation pattern at runtime.
        
        Args:
            category: Category name for the pattern
            patterns: List of keywords/patterns to match
            remediation: Remediation text
            severity: Severity level
        """
        self.remediations[category] = {
            'patterns': patterns,
            'remediation': remediation,
            'severity': severity
        }
        logger.info(f"Added custom pattern for category: {category}")
    
    def save_remediation_guide(self, output_path: Optional[str] = None) -> None:
        """
        Save the current remediation guide to JSON file.
        
        Args:
            output_path: Optional path to save to (defaults to original path)
        """
        if output_path is None:
            output_path = self.remediation_guide_path
        
        data = {
            'remediations': self.remediations,
            'default_remediation': self.default_remediation
        }
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        logger.info(f"Saved remediation guide to {output_path}")


def demo_remediation_prediction():
    """Demonstrate remediation prediction functionality."""
    print("="*80)
    print("Remediation Prediction Demo")
    print("="*80)
    
    # Initialize predictor
    predictor = RemediationPredictor()
    
    # Test cases
    test_logs = [
        ("API call succeeded", False, 0.0),
        ("Database connection timeout after 30 seconds", True, 0.95),
        ("OutOfMemoryError: Java heap space exceeded", True, 0.98),
        ("User authentication failed - invalid token", True, 0.87),
        ("Network connection refused on port 8080", True, 0.92),
        ("NullPointerException in UserService.java:45", True, 0.85),
        ("Unknown error occurred during processing", True, 0.75)
    ]
    
    print("\nPredicting remediation for test logs:\n")
    
    predictions = []
    for log, is_anomaly, score in test_logs:
        result = predictor.predict_remediation(log, is_anomaly, score)
        predictions.append(result)
        
        print(f"Log: {log[:60]}...")
        print(f"  Anomaly: {is_anomaly} (score: {score:.2f})")
        print(f"  Category: {result['category']}")
        print(f"  Severity: {result['severity']}")
        print(f"  Confidence: {result['confidence']:.2f}")
        print(f"  Remediation: {result['remediation']}")
        if result['matched_patterns']:
            print(f"  Matched Patterns: {', '.join(result['matched_patterns'])}")
        print()
    
    # Show statistics
    stats = predictor.get_statistics(predictions)
    print("="*80)
    print("Statistics:")
    print(f"  Total Predictions: {stats['total_predictions']}")
    print(f"  Average Confidence: {stats['average_confidence']:.2f}")
    print(f"  Severity Distribution: {stats['severity_distribution']}")
    print(f"  Category Distribution: {stats['category_distribution']}")
    print("="*80)


if __name__ == "__main__":
    demo_remediation_prediction()
