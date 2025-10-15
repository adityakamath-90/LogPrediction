# Project Structure

```
Log/
├── .github/
│   └── copilot-instructions.md
├── app/
│   ├── build.gradle.kts
│   ├── proguard-rules.pro
│   └── src/
│       ├── main/
│       │   ├── AndroidManifest.xml
│       │   ├── assets/
│       │   │   └── word2vec_model.json
│       │   ├── java/com/anomalydetection/loganalyzer/
│       │   │   ├── MainActivity.kt
│       │   │   ├── embedding/
│       │   │   │   └── Word2VecEmbedder.kt
│       │   │   ├── ml/
│       │   │   │   └── IsolationForestDetector.kt
│       │   │   └── processor/
│       │   │       └── LogProcessor.kt
│       │   └── res/
│       │       ├── drawable/
│       │       │   └── edittext_background.xml
│       │       ├── layout/
│       │       │   └── activity_main.xml
│       │       ├── values/
│       │       │   ├── colors.xml
│       │       │   ├── strings.xml
│       │       │   └── themes.xml
│       │       └── mipmap/
│       ├── androidTest/
│       │   └── java/com/anomalydetection/loganalyzer/
│       │       ├── embedding/
│       │       │   └── Word2VecEmbedderTest.kt
│       │       └── processor/
│       │           └── LogProcessorTest.kt
│       └── test/
│           └── java/com/anomalydetection/loganalyzer/
│               └── ml/
│                   └── IsolationForestDetectorTest.kt
├── gradle/
│   └── wrapper/
│       └── gradle-wrapper.properties
├── .gitignore
├── build.gradle.kts
├── gradle.properties
├── settings.gradle.kts
├── README.md
└── Rules.md

# Key Files Created

## Core Application
- MainActivity.kt - Main UI and app orchestration
- Word2VecEmbedder.kt - Text to embedding conversion
- IsolationForestDetector.kt - Anomaly detection ML model
- LogProcessor.kt - Processing pipeline with remediation

## Resources
- activity_main.xml - Modern Material Design UI layout
- word2vec_model.json - Pre-trained Word2Vec vocabulary
- colors.xml, themes.xml, strings.xml - App styling

## Tests
- Word2VecEmbedderTest.kt - Embedding tests
- IsolationForestDetectorTest.kt - ML model tests
- LogProcessorTest.kt - Integration tests

## Build Configuration
- build.gradle.kts (root & app) - Gradle build configuration
- settings.gradle.kts - Project settings
- AndroidManifest.xml - App manifest with permissions

## Documentation
- README.md - Comprehensive project documentation
- copilot-instructions.md - Workspace guidelines
