# Instructions to Build Android Log Anomaly Detection Edge App

## Project Setup
- Create a new Android Studio project using Kotlin.
- Setup Gradle with dependencies for machine learning and word embedding. 
  (Note: If a Kotlin/Java Isolation Forest library is unavailable, implement minimal Isolation Forest logic or port python model.)
- Add pre-trained Word2Vec model files to the assets folder.

## Embedding Module
- Load the Word2Vec model from assets at app start.
- Implement a function that:
  - Tokenizes raw log messages by whitespace.
  - Converts tokens to vectors using Word2Vec.
  - Averages token vectors to create a fixed-length embedding vector.

## Anomaly Detection Module
- Load a serialized isolation forest model or implement it in Kotlin.
- The model must:
  - Accept embedding vectors.
  - Output prediction: normal or anomaly.
- Pre-train the Isolation Forest model offline on normal logs.
- Bundle the serialized model with the app assets or resources.

## Log Processing Module
- Accept log messages from the UI or background service simulating logs.
- Pass each log through embedding and anomaly detection.
- Display anomaly status and remediation suggestion in UI.

## UI Requirements
- Main screen:
  - Text input for log messages.
  - "Check Log" button to trigger anomaly detection.
  - Display area for detection results (Normal/Anomaly).
  - Display remediation message (e.g., "Restart service" for anomaly).
- Notification on anomaly detected.

## Additional Requirements
- Write unit tests for embedding and anomaly detection functions.
- Document all classes and key methods using Kotlin KDoc style.
- Provide README with build and usage instructions.

