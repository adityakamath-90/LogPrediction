# LogAIModel Documentation

## Overview
LogAIModel is a Python-based machine learning pipeline for log anomaly detection and remediation suggestion. It exports models and assets for integration with the companion Android app (Log).

## Features
- Log data preprocessing
- Word2Vec embedding training
- Anomaly detection using Isolation Forest and neural networks
- Rule-based remediation suggestion (no labeled data required)
- Export to TensorFlow Lite for mobile inference
- Integration-ready assets for Android

## Remediation System
- Uses `remediation_guide.json` for pattern-based remediation mapping
- Python: `src/remediation_prediction.py` for remediation logic
- Android: `RemediationEngine.kt` for real-time suggestions
- No labeled data required; easy to extend with new patterns

## How to Run
### Python Demo
```bash
cd LogAIModel
python src/remediation_prediction.py
```

### Full Pipeline
```bash
cd LogAIModel
python demo.py --samples 5000
```

### Android Integration
- Copy exported assets from `LogAIModel/export/android_assets/` to Android app assets
- Build and run the app to get real-time anomaly detection and remediation suggestions

## Documentation
- See `docs/REMEDIATION_GUIDE.md` for remediation logic details
- C4 diagrams: `docs/c4_system.puml`, `docs/c4_container.puml`, `docs/c4_component_ml_pipeline.puml`

## Roadmap
- Collect labeled data for ML-based remediation
- Integrate LLMs for advanced suggestions
- Continuous improvement via user feedback
