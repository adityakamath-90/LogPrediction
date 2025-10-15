# Remediation System Implementation Guide

## Overview
This document describes the remediation system that predicts failure categories and suggests remediation steps for detected log anomalies.

## Architecture

### Components

1. **Python ML Pipeline** (`LogAIModel/`)
   - `src/remediation_prediction.py` - Rule-based remediation predictor
   - `data/remediation_guide.json` - Pattern matching rules
   - Integrated into `demo.py` for testing

2. **Android App** (`Log/`)
   - `RemediationEngine.kt` - Kotlin implementation of remediation logic
   - Integrated into `MainActivity.kt` for real-time suggestions
   - Loads `remediation_guide.json` from assets

## Strategy: Rule-Based Pattern Matching

Since labeled data is not available, we use a **rule-based approach** with keyword pattern matching:

### How It Works

1. **Pattern Matching**: Each failure category has a list of keywords (patterns)
2. **Keyword Detection**: When a log is flagged as anomalous, the system searches for matching keywords
3. **Best Match Selection**: The category with the most matched patterns is selected
4. **Confidence Scoring**: Confidence is calculated based on:
   - Number of matched patterns
   - Anomaly score from ML model
   - Formula: `0.5 + (match_count * 0.1) + (anomaly_score * 0.4)`

### Remediation Categories

Currently supports 10 failure categories:

| Category | Example Patterns | Severity |
|----------|-----------------|----------|
| Database | database, connection, sql, timeout | High |
| Memory | memory, outofmemory, heap, oom | Critical |
| Network | network, http, connection refused | High |
| Permission | permission, denied, unauthorized, 403 | Medium |
| API Error | api, 500, 502, 503, 504 | High |
| Authentication | authentication, login, token, 401 | High |
| Timeout | timeout, timed out | Medium |
| Null Pointer | null, nullpointer, npe | Medium |
| File Not Found | file not found, filenotfound | Medium |
| Configuration | config, missing property | Medium |

## Usage

### Python Pipeline

```python
from src.remediation_prediction import RemediationPredictor

# Initialize predictor
predictor = RemediationPredictor()

# Predict for a single log
result = predictor.predict_remediation(
    log_message="Database connection timeout",
    is_anomaly=True,
    anomaly_score=0.95
)

print(f"Category: {result['category']}")
print(f"Severity: {result['severity']}")
print(f"Remediation: {result['remediation']}")
print(f"Confidence: {result['confidence']:.2f}")
```

### Android App

The remediation system is automatically integrated into the app:

1. User enters a log message
2. Anomaly detection runs
3. If anomaly detected:
   - Remediation engine analyzes the log
   - Suggests appropriate remediation action
   - Displays category, severity, and confidence
   - Shows notification with remediation

## Extending the System

### Adding New Patterns

**Python:**
```python
predictor.add_custom_pattern(
    category="custom_error",
    patterns=["keyword1", "keyword2"],
    remediation="Take these steps to fix...",
    severity="high"
)
```

**JSON (Manual Edit):**
```json
{
  "remediations": {
    "custom_error": {
      "patterns": ["keyword1", "keyword2"],
      "remediation": "Take these steps to fix...",
      "severity": "high"
    }
  }
}
```

### Future Improvements (Post-Hackathon)

1. **Collect Labeled Data**
   - As users process logs, manually label failures and remediation steps
   - Build a dataset for supervised learning

2. **Train ML-Based Remediation Model**
   - Use collected labeled data to train a classifier
   - Replace or augment rule-based system with ML predictions
   - Example approach:
     ```python
     # Train on labeled data
     model.train(embeddings, remediation_labels)
     
     # Predict remediation
     predicted_remediation = model.predict(log_embedding)
     ```

3. **LLM Integration**
   - Use fine-tuned LLM for domain-specific remediation suggestions
   - Hybrid approach: rule-based for known patterns, LLM for novel issues

4. **Active Learning**
   - Flag uncertain predictions for manual review
   - Continuously improve the system with user feedback

## Testing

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

### Android App
1. Build and run the app
2. Enter test logs:
   - "Database connection timeout"
   - "OutOfMemoryError in application"
   - "API call returned 500 error"
3. View remediation suggestions

## Advantages of This Approach

✅ **No Labeled Data Required** - Works with rule-based patterns
✅ **Fast Implementation** - Suitable for 3-week hackathon
✅ **Interpretable** - Clear why a remediation was suggested
✅ **Extensible** - Easy to add new patterns
✅ **Domain-Specific** - Tailored to your application logs

## Limitations

⚠️ **Limited to Known Patterns** - Cannot suggest remediation for truly novel failures
⚠️ **Manual Maintenance** - Requires updating patterns manually
⚠️ **No Learning** - Does not improve automatically over time

## Next Steps (Roadmap)

**Week 1-3 (Hackathon):**
- ✅ Rule-based remediation system
- ✅ Integration with anomaly detection
- ✅ Android app with real-time suggestions

**Post-Hackathon:**
- Collect labeled data from production use
- Train supervised ML model for remediation
- Implement feedback loop for continuous improvement
- Consider LLM integration for complex scenarios

## Files Changed/Added

### Python (`LogAIModel/`)
- ✅ `src/remediation_prediction.py` (NEW)
- ✅ `data/remediation_guide.json` (NEW)
- ✅ `export/android_assets/remediation_guide.json` (COPIED)
- ✅ `demo.py` (UPDATED - added remediation demo)

### Android (`Log/`)
- ✅ `app/src/main/java/.../remediation/RemediationEngine.kt` (NEW)
- ✅ `app/src/main/java/.../MainActivity.kt` (UPDATED - integrated remediation)

### Documentation
- ✅ `LogAIModel/docs/REMEDIATION_GUIDE.md` (THIS FILE)

## Contact & Support

For questions or issues, refer to the main README files in each project directory.
