# Quick Reference - Log Anomaly Detection App

## 🚀 Quick Start Commands

### Build & Run
```bash
# Build project
./gradlew build

# Install on device
./gradlew installDebug

# Run tests
./gradlew test
./gradlew connectedAndroidTest

# Clean build
./gradlew clean build
```

## 📁 Key Files Location

### Core Modules
```
app/src/main/java/com/anomalydetection/loganalyzer/
├── MainActivity.kt                    # UI & App Entry
├── embedding/Word2VecEmbedder.kt      # Text → Vectors
├── ml/IsolationForestDetector.kt      # Anomaly Detection
└── processor/LogProcessor.kt          # Processing Pipeline
```

### Resources
```
app/src/main/
├── assets/word2vec_model.json         # Pre-trained model
├── res/layout/activity_main.xml       # UI Layout
└── AndroidManifest.xml                # App config
```

### Tests
```
app/src/
├── test/                              # Unit tests
└── androidTest/                       # Instrumented tests
```

## 🔧 Configuration Quick Access

### Anomaly Threshold
**File:** `IsolationForestDetector.kt:21`
```kotlin
private const val ANOMALY_THRESHOLD = 0.6
```

### Embedding Dimension
**File:** `Word2VecEmbedder.kt:37`
```kotlin
private const val EMBEDDING_DIM = 50
```

### Sample Size & Trees
**File:** `IsolationForestDetector.kt:19-20`
```kotlin
private const val NUM_TREES = 100
private const val SAMPLE_SIZE = 256
```

## 📱 App Usage Flow

1. **Launch App** → Models load automatically
2. **Enter/Load Log** → Input field or sample button
3. **Click "Analyze"** → Processing starts
4. **View Results** → Status, score, remediation
5. **Notification** → Sent if anomaly detected

## 🎯 Sample Log Messages

```text
# Normal
INFO: User login successful
INFO: Request processed successfully

# Anomalies (likely)
ERROR: Database connection timeout
CRITICAL: Service crashed unexpectedly
WARNING: High memory usage detected
```

## 🧪 Testing Quick Reference

### Run Specific Test Class
```bash
# Embedder tests
./gradlew test --tests "*Word2VecEmbedderTest"

# Detector tests
./gradlew test --tests "*IsolationForestDetectorTest"

# Processor tests
./gradlew connectedAndroidTest --tests "*LogProcessorTest"
```

### Test Coverage
- **Embedding:** 11 tests ✅
- **Detection:** 10 tests ✅
- **Processing:** 10 tests ✅

## 🔍 Troubleshooting Commands

```bash
# Clean everything
./gradlew clean

# Refresh dependencies
./gradlew build --refresh-dependencies

# Check for errors
./gradlew check

# List all tasks
./gradlew tasks

# Check device connection
adb devices
```

## 📊 Key Metrics

| Metric | Value |
|--------|-------|
| Embedding Time | ~50-100ms |
| Detection Time | ~10-30ms |
| Memory Usage | ~50-100MB |
| Min Android | API 29 (Android 10) |
| Target Android | API 34 (Android 14) |

## 🎨 UI Components

### Main Activity
- **Text Input** → Log message entry
- **Load Sample** → Pre-filled examples
- **Analyze Log** → Trigger processing
- **Results Card** → Display analysis
- **Status Bar** → Model loading state

### Notification
- **Channel:** "anomaly_detection_channel"
- **Trigger:** When anomaly detected
- **Priority:** High
- **Persistent:** No (auto-cancel)

## 📦 Dependencies

```kotlin
// Core
androidx.core:core-ktx:1.12.0
androidx.appcompat:appcompat:1.6.1
material:1.11.0

// Coroutines
kotlinx-coroutines-android:1.7.3

// JSON
gson:2.10.1

// Testing
junit:4.13.2
espresso-core:3.5.1
```

## 🔐 Permissions Required

```xml
<uses-permission android:name="android.permission.POST_NOTIFICATIONS" />
```

## 💡 Tips & Tricks

### Enable Debug Logging
Check Logcat with filter: `tag:LogAnomaly`

### Customize Remediation
Edit `LogProcessor.kt:getRemediationSuggestion()`

### Add New Vocabulary
Edit `app/src/main/assets/word2vec_model.json`

### Adjust UI Theme
Edit `app/src/main/res/values/themes.xml`

## 📞 Common Issues

| Issue | Solution |
|-------|----------|
| Gradle sync fails | Run `./gradlew clean` |
| Models not loading | Check assets folder exists |
| Tests fail | Ensure device connected |
| Build errors | Refresh dependencies |

## 🎯 Next Steps

1. ✅ Build project
2. ✅ Run tests
3. ✅ Launch on device/emulator
4. ✅ Test with sample logs
5. ✅ Customize thresholds
6. ✅ Add custom vocabulary
7. ✅ Deploy to production

---

**Quick Help:** Check `README.md` for detailed documentation
