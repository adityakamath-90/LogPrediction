# Log Anomaly Detection with TensorFlow Lite Export

A complete Python pipeline for training Word2Vec embeddings and anomaly detection models on log data, with export capabilities for Android deployment via TensorFlow Lite.

## 🎯 Project Overview

This project implements a complete machine learning pipeline for log anomaly detection:

1. **Data Preprocessing**: Clean and tokenize log messages
2. **Word2Vec Training**: Create embeddings for log tokens using Gensim
3. **Anomaly Detection**: Use Isolation Forest for pseudo-labeling and train a neural network
4. **Model Conversion**: Convert to TensorFlow Lite format with quantization
5. **Android Export**: Export embeddings and models for mobile deployment

## 📁 Project Structure

```
LogAIModel/
├── README.md                   # This file
├── requirements.txt            # Python dependencies
├── demo.py                    # Main demo script
├── Instructions.md            # Original project instructions
├── Rules.md                   # Development rules and guidelines
├── src/                       # Source code modules
│   ├── data_preprocessing.py   # Log data cleaning and tokenization
│   ├── embeddings_training.py  # Word2Vec model training
│   ├── anomaly_detection.py    # Isolation Forest + Neural Network
│   ├── model_conversion.py     # TensorFlow to TFLite conversion
│   ├── embedding_export.py     # Android-compatible export formats
│   └── sample_data.py         # Synthetic log data generation
├── data/                      # Generated datasets (created during run)
├── export/                    # Exported models and assets
│   ├── models/               # TensorFlow and TFLite models
│   ├── embeddings/           # Word2Vec models and matrices
│   └── android_assets/       # Ready-to-use Android assets
└── .venv/                    # Python virtual environment
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Installation

1. **Clone or navigate to the project directory**:
   ```bash
   cd LogAIModel
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   
   The project will automatically create a virtual environment and install:
   - numpy, pandas (data manipulation)
   - gensim (Word2Vec embeddings)
   - scikit-learn (machine learning)
   - tensorflow (neural networks and TFLite)
   - joblib, scipy, matplotlib (utilities)

### Running the Demo

**Run the complete pipeline**:
```bash
python demo.py
```

**Options**:
```bash
# Generate more training samples
python demo.py --samples 10000

# Specify project directory
python demo.py --project-root /path/to/project
```

The demo will:
1. Generate synthetic log data (5000 samples by default)
2. Preprocess and tokenize the logs
3. Train Word2Vec embeddings
4. Train an anomaly detection neural network
5. Convert models to TensorFlow Lite format
6. Export everything for Android deployment

## 📊 Pipeline Details

### Step 1: Data Generation
- Creates realistic synthetic log messages
- Includes both normal and anomalous patterns
- Generates training, test, and streaming datasets
- Configurable anomaly ratios and sample sizes

### Step 2: Data Preprocessing
- Removes timestamps, IP addresses, URLs, file paths
- Normalizes text and filters noise
- Tokenizes messages into words
- Removes stop words and short tokens

### Step 3: Word2Vec Training
- Trains embeddings on tokenized log messages
- Default: 100-dimensional vectors, window size 5
- Uses skip-gram model with 20 epochs
- Saves model and embedding matrix

### Step 4: Anomaly Detection
- Uses Isolation Forest to generate pseudo-labels
- Trains a neural network classifier on embeddings
- Architecture: Dense layers with dropout
- Applies feature scaling for better performance

### Step 5: TFLite Conversion
- Converts neural network to TensorFlow Lite
- Applies quantization (dynamic, float16, int8)
- Optimizes for mobile deployment
- Validates conversion accuracy

### Step 6: Android Export
- Exports embeddings in JSON and binary formats
- Creates lookup tables for common words
- Includes usage guides and metadata
- Ready-to-integrate Android assets

## 🔧 Module Usage

### Individual Module Examples

**Data Preprocessing**:
```python
from src.data_preprocessing import load_log_data, preprocess_logs

df = load_log_data('logs.csv')
tokenized = preprocess_logs(df)
```

**Word2Vec Training**:
```python
from src.embeddings_training import train_embeddings

model = train_embeddings(tokenized_messages)
embeddings = model.messages_to_embeddings(new_messages)
```

**Anomaly Detection**:
```python
from src.anomaly_detection import train_anomaly_detector

detector = train_anomaly_detector(embeddings)
predictions, probabilities = detector.predict(test_embeddings)
```

**TFLite Conversion**:
```python
from src.model_conversion import convert_anomaly_model_to_tflite

convert_anomaly_model_to_tflite(
    model_path='model.h5',
    output_path='model.tflite',
    quantization='dynamic'
)
```

## 📱 Android Integration

After running the pipeline, you'll find Android-ready assets in `export/android_assets/`:

### Files for Android:
- `embeddings/embeddings.bin` - Binary embedding matrix
- `embeddings/vocabulary.txt` - Word vocabulary
- `word_lookup.json` - Fast lookup for common words
- `anomaly_model_*.tflite` - TensorFlow Lite models
- `anomaly_scaler.pkl` - Feature scaler (convert to compatible format)
- `usage_guide.json` - Integration instructions

### Android Implementation Steps:
1. Copy assets to your Android app's assets folder
2. Load the embedding configuration
3. Implement log message preprocessing (tokenization)
4. Convert messages to embeddings using lookup table or binary files
5. Apply feature scaling
6. Run inference with TFLite model

### Sample Android Usage:
```java
// Load TFLite model
Interpreter tflite = new Interpreter(loadModelFile("anomaly_model_dynamic.tflite"));

// Load word embeddings
Map<String, float[]> wordLookup = loadWordLookup("word_lookup.json");

// Process log message
String[] tokens = preprocessLogMessage(logMessage);
float[] embedding = messageToEmbedding(tokens, wordLookup);
float[] scaledEmbedding = applyScaler(embedding);

// Run inference
float[][] input = {scaledEmbedding};
float[][] output = new float[1][1];
tflite.run(input, output);

boolean isAnomaly = output[0][0] > 0.5;
```

## ⚙️ Configuration

### Model Parameters

**Word2Vec Configuration**:
```python
embedding_params = {
    'vector_size': 100,    # Embedding dimension
    'window': 5,           # Context window
    'min_count': 2,        # Minimum word frequency
    'epochs': 20,          # Training epochs
    'seed': 42            # Random seed
}
```

**Anomaly Detection Configuration**:
```python
anomaly_params = {
    'contamination': 0.1,  # Expected anomaly rate
    'epochs': 100,         # Neural network epochs
    'validation_split': 0.2 # Validation data fraction
}
```

### Quantization Options

- `'none'` - No quantization (largest file)
- `'dynamic'` - Dynamic range quantization (recommended)
- `'float16'` - 16-bit floating point
- `'int8'` - 8-bit integer (smallest file, requires calibration data)

## 📈 Performance Metrics

The pipeline provides comprehensive evaluation metrics:

- **Accuracy**: Overall classification accuracy
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall

### Expected Performance:
- Training accuracy: ~95%+
- Validation accuracy: ~90%+
- TFLite model size: 10-50 KB (depending on quantization)
- Inference time: <1ms on mobile devices

## 🛠️ Troubleshooting

### Common Issues:

**Import Errors**:
- Ensure virtual environment is activated
- Check that all dependencies are installed: `pip install -r requirements.txt`

**Memory Issues with Large Datasets**:
- Reduce `--samples` parameter
- Use smaller vocabulary size in Word2Vec training

**TFLite Conversion Failures**:
- Try different quantization options
- Check TensorFlow version compatibility

**Android Integration Issues**:
- Ensure TFLite model is compatible with your Android API level
- Check asset file paths and formats

### Performance Optimization:

**For Training**:
- Use GPU acceleration if available
- Increase `workers` parameter for Word2Vec
- Use larger batch sizes for neural network training

**For Deployment**:
- Use `int8` quantization for smallest models
- Implement word embedding caching in Android
- Use lookup tables for frequent words only

## 🔬 Extending the Project

### Adding New Log Types:
1. Modify `sample_data.py` templates
2. Update preprocessing rules in `data_preprocessing.py`
3. Retrain embeddings on new data

### Custom Neural Network Architectures:
1. Edit `create_neural_network()` in `anomaly_detection.py`
2. Experiment with different layer sizes and activations
3. Add regularization techniques

### Additional Export Formats:
1. Extend `embedding_export.py` for new formats
2. Add platform-specific optimizations
3. Implement custom serialization methods

## 📄 License

This project is provided as-is for educational and research purposes.

## 🤝 Contributing

To contribute to this project:
1. Follow the coding standards in `Rules.md`
2. Add comprehensive docstrings to all functions
3. Include unit tests for new functionality
4. Update this README for any new features

## 📧 Support

For questions or issues:
1. Check the troubleshooting section above
2. Review the generated log files in the project directory
3. Examine the usage guides in `export/android_assets/`

---

**Happy Logging! 🚀📊🤖**