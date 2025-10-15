# Project Rules for Android Log Anomaly Detection App

1. The project must be a native Android app written in Kotlin.
2. Use Android Studio project structure and Gradle build system.
3. The app runs locally on device (edge) and processes logs in real-time.
4. No external cloud dependency for inference; offline model inference only.
5. Use a pre-trained Word2Vec embedding model (trained offline) loaded from app assets.
6. Implement or port Isolation Forest model for anomaly detection in Kotlin/Java or use a lightweight ML library compatible with Android.
7. The app must parse incoming logs (plain text), convert them into embedding vectors, and classify as normal or anomalous.
8. Maintain minimal resource usage due to edge constraints.
9. Provide a simple UI to show current log input, anomaly detection result, and possible remediation messages.
10. Support adding logs manually via UI or simulating real-time logs for testing.
11. Alerts on anomalies must update the UI and trigger a local notification.
12. Code must be modular: separate UI, log processing, embedding, and anomaly detection components.
13. Include error handling and logging for debugging.
14. Ensure compatibility with Android 10 and higher.
15. Use comments extensively to explain key logic for maintainability.

