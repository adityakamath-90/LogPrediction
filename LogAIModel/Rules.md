# Rules for Python Model Training and TFLite Conversion Project

1. Use Python 3.8+ and standard data science libraries (gensim, scikit-learn, tensorflow).
2. The project trains Word2Vec embeddings on raw log message text data.
3. The project trains an anomaly detection model (Isolation Forest) on embedding vectors.
4. Since Isolation Forest is not directly convertible to TFLite, train a small neural network classifier on Isolation Forest labels to be converted.
5. Export the embedding vectors or a lookup table for use on Android.
6. Convert the neural network classifier into TensorFlow Lite format.
7. Optimize TFLite model with quantization for mobile deployment.
8. Organize code into modules: data preprocessing, embeddings training, model training, model conversion.
9. Include scripts to save models and embeddings into files compatible with Android assets folder.
10. Write clear docstrings and comments for all key functions.
11. Provide a README with instructions on how to run training and export models.
12. Use reproducible random seeds for consistency.
13. Provide sample synthetic data generation for demo purposes.
