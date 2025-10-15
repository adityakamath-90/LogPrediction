# Android Log Anomaly Detection Edge App

A native Android application written in Kotlin that performs real-time log anomaly detection using Word2Vec embeddings and Isolation Forest machine learning model. The app runs entirely on-device (edge computing) with no cloud dependencies.

## 🎯 Features

- **Real-time Log Analysis**: Process log messages instantly on your device
- **Word2Vec Embeddings**: Convert log text into numerical vectors for ML analysis
- **Isolation Forest Detection**: Identify anomalous patterns using unsupervised learning
- **Remediation Suggestions**: Get contextual recommendations for detected anomalies
- **Local Notifications**: Receive alerts when anomalies are detected
- **Offline Processing**: All inference happens locally - no internet required
- **Edge Computing**: Optimized for minimal resource usage on mobile devices

## 📋 Requirements

- **Android Studio**: Electric Eel (2022.1.1) or later
- **Minimum SDK**: Android 10 (API Level 29)
- **Target SDK**: Android 14 (API Level 34)
- **Kotlin**: 1.9.10 or later
- **Gradle**: 8.1.2 or later

## 🏗️ Architecture

The app follows a modular architecture with clear separation of concerns:

```
app/
├── embedding/          # Word2Vec embedding module
│   └── Word2VecEmbedder.kt
├── ml/                 # Machine learning module
│   └── IsolationForestDetector.kt
├── processor/          # Log processing pipeline
│   └── LogProcessor.kt
└── MainActivity.kt     # UI and app entry point
```

### Component Overview

1. **Word2VecEmbedder**: Converts raw log text into fixed-length embedding vectors
2. **IsolationForestDetector**: Detects anomalies using the Isolation Forest algorithm
3. **LogProcessor**: Orchestrates the pipeline and provides remediation suggestions
4. **MainActivity**: Handles UI, user input, and notifications

## 🚀 Getting Started

### 1. Clone the Repository

```bash
cd /Users/adityadevdaskamath/Log
```

### 2. Open in Android Studio

1. Launch Android Studio
2. Select **File > Open**
3. Navigate to the project directory
4. Click **OK**

### 3. Sync Gradle

Android Studio will automatically sync Gradle dependencies. If not:
- Click **File > Sync Project with Gradle Files**

### 4. Build the Project

```bash
./gradlew build
```

Or use Android Studio:
- **Build > Make Project** (Ctrl+F9 / Cmd+F9)

### 5. Run the App

**Option A: Using Android Studio**
1. Connect an Android device or start an emulator
2. Click the **Run** button (green triangle) or press Shift+F10

**Option B: Using Command Line**
```bash
./gradlew installDebug
```

## 📱 Usage

### Manual Log Analysis

1. Launch the app
2. Wait for models to load (indicated in status text)
3. Enter a log message in the text field
4. Click **Analyze Log**
5. View results including:
   - Status (NORMAL/ANOMALY)
   - Anomaly score
   - Remediation suggestions (if anomaly detected)

### Sample Logs

Click **Load Sample** to populate the input field with example log messages:
- Normal operations logs
- Error logs
- Warning logs
- Critical failure logs

### Example Log Formats

```
2024-10-13 10:23:45 INFO: User login successful
2024-10-13 10:24:12 ERROR: Database connection timeout
2024-10-13 10:25:00 WARNING: High memory usage detected
2024-10-13 10:26:33 CRITICAL: Service crashed unexpectedly
```

## 🧪 Running Tests

### Unit Tests

```bash
./gradlew test
```

### Instrumented Tests (Requires Device/Emulator)

```bash
./gradlew connectedAndroidTest
```

### Test Coverage

Tests are provided for:
- ✅ Word2Vec embedding generation
- ✅ Isolation Forest anomaly detection
- ✅ Log processing pipeline
- ✅ Edge cases and error handling

## 🔧 Remediation System

- Uses `remediation_guide.json` for pattern-based remediation mapping
- Implemented in `RemediationEngine.kt`
- Integrated into `MainActivity.kt` for UI and notifications
- No labeled data required; easy to extend with new patterns

## 📦 Integration with LogAIModel

- Copy assets from `LogAIModel/export/android_assets/` to `Log/app/src/main/assets/`
- Build and run the app to get real-time anomaly detection and remediation suggestions

## 📚 Documentation
- See `LogAIModel/docs/REMEDIATION_GUIDE.md` for remediation logic details
- C4 diagrams: `LogAIModel/docs/c4_system.puml`, `LogAIModel/docs/c4_container.puml`, `LogAIModel/docs/c4_component_ml_pipeline.puml`

## 🛣️ Roadmap
- Collect labeled data for ML-based remediation
- Integrate LLMs for advanced suggestions
- Continuous improvement via user feedback

## 🛠️ Configuration

### Anomaly Detection Threshold

Adjust the threshold in `IsolationForestDetector.kt`:

```kotlin
companion object {
    private const val ANOMALY_THRESHOLD = 0.6 // Adjust between 0 and 1
}
```

### Embedding Dimensions

Modify in `Word2VecEmbedder.kt`:

```kotlin
companion object {
    private const val EMBEDDING_DIM = 50 // Must match model dimensions
}
```

## 📦 Adding Pre-trained Models

### Word2Vec Model

1. Train a Word2Vec model on your log data offline
2. Export as JSON format:
```json
{
  "error": [0.1, 0.2, ..., 0.5],
  "warning": [0.3, 0.4, ..., 0.6],
  "database": [0.2, 0.1, ..., 0.3]
}
```
3. Place in `app/src/main/assets/word2vec_model.json`

### Isolation Forest Model

Currently uses a runtime-initialized forest. To use a pre-trained model:

1. Train Isolation Forest offline (e.g., using scikit-learn)
2. Serialize tree structures to JSON
3. Load in `IsolationForestDetector` initialization

## 🔔 Notifications

The app requires notification permission (Android 13+):
- Permission is requested on first launch
- Notifications are sent when anomalies are detected
- Can be disabled in Android settings

## 🐛 Troubleshooting

### Models Not Loading

**Issue**: "Error loading models" message

**Solutions**:
- Check that assets directory exists
- Verify JSON format in model files
- Check logcat for specific errors

### Build Errors

**Issue**: Gradle sync fails

**Solutions**:
```bash
./gradlew clean
./gradlew build --refresh-dependencies
```

### Tests Failing

**Issue**: Unit tests fail

**Solutions**:
- Ensure emulator/device is running for instrumented tests
- Check test dependencies are installed
- Verify test resources are in correct directories

## 📊 Performance

- **Embedding Time**: ~50-100ms per log message
- **Detection Time**: ~10-30ms per embedding
- **Memory Usage**: ~50-100MB (depending on model size)
- **Battery Impact**: Minimal (on-demand processing only)

## 🔐 Privacy & Security

- ✅ All processing happens on-device
- ✅ No data sent to external servers
- ✅ No internet permission required
- ✅ Logs are not stored persistently

## 📚 Technical Details

### Word2Vec Embedding

- **Algorithm**: Skip-gram or CBOW (model-dependent)
- **Dimension**: 50 (configurable)
- **Normalization**: L2 normalization applied
- **Tokenization**: Whitespace-based with cleanup

### Isolation Forest

- **Trees**: 100 (configurable)
- **Sample Size**: 256 per tree
- **Max Depth**: 8 levels
- **Score Range**: 0.0 (normal) to 1.0 (anomaly)

### Remediation Logic

Keyword-based pattern matching for common issues:
- Memory issues → Restart service, check for leaks
- Connection timeouts → Verify network, increase timeouts
- Database errors → Check connection pool, query performance
- Critical failures → Immediate investigation required

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes with tests
4. Submit a pull request

## 📄 License

This project is provided as-is for educational and development purposes.

## 🙏 Acknowledgments

- **Word2Vec**: Mikolov et al. (2013)
- **Isolation Forest**: Liu et al. (2008)
- **Android Material Design**: Google

## 📞 Support

For issues or questions:
1. Check the troubleshooting section
2. Review test cases for usage examples
3. Examine KDoc comments in source code

## 🔄 Future Enhancements

- [ ] Support for custom model uploads
- [ ] Log history and trends visualization
- [ ] Batch processing from files
- [ ] Export analysis reports
- [ ] Advanced filtering options
- [ ] Real-time log monitoring service
- [ ] Integration with system logs

## 📝 Version History

### v1.0.0 (Current)
- Initial release
- Word2Vec embedding support
- Isolation Forest detection
- Basic UI with notifications
- Unit and instrumented tests
- Comprehensive documentation

---

**Built with ❤️ for Edge AI on Android**
