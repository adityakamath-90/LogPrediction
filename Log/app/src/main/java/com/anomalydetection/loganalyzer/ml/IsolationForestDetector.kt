package com.anomalydetection.loganalyzer.ml

import android.content.Context
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.abs

/**
 * AnomalyDetector using TensorFlow Lite model
 * 
 * This implementation loads a pre-trained TFLite model from assets
 * and uses it for real-time anomaly detection on log embeddings.
 * 
 * The model expects embedding vectors as input and outputs anomaly scores.
 */
class IsolationForestDetector(private val context: Context) {

    companion object {
        private const val ANOMALY_THRESHOLD = 0.5f // Threshold for anomaly classification
        private const val MODEL_FILE = "anomaly_model_dynamic.tflite"
    }

    private var tflite: Interpreter? = null
    private var isModelLoaded = false

    init {
        loadModel()
    }

    /**
     * Load TFLite model from assets
     */
    private fun loadModel() {
        try {
            val modelBuffer = loadModelFile()
            tflite = Interpreter(modelBuffer)
            isModelLoaded = true
        } catch (e: Exception) {
            e.printStackTrace()
            isModelLoaded = false
        }
    }

    /**
     * Load model file from assets
     */
    private fun loadModelFile(): MappedByteBuffer {
        val assetFileDescriptor = context.assets.openFd(MODEL_FILE)
        val inputStream = FileInputStream(assetFileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        val startOffset = assetFileDescriptor.startOffset
        val declaredLength = assetFileDescriptor.declaredLength
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
    }

    /**
     * Detect if an embedding vector represents an anomaly
     * 
     * @param embedding The embedding vector to analyze (must be normalized)
     * @return AnomalyResult containing detection outcome and score
     */
    fun detectAnomaly(embedding: FloatArray): AnomalyResult {
        if (!isModelLoaded || tflite == null) {
            return AnomalyResult(
                isAnomaly = false,
                anomalyScore = 0.5,
                confidence = 0.0
            )
        }

        try {
            // Prepare input tensor (batch size = 1)
            val input = Array(1) { embedding }
            
            // Prepare output tensor
            val output = Array(1) { FloatArray(1) }
            
            // Run inference
            tflite?.run(input, output)
            
            val anomalyScore = output[0][0]
            val isAnomaly = anomalyScore > ANOMALY_THRESHOLD
            val confidence = calculateConfidence(anomalyScore)
            
            return AnomalyResult(
                isAnomaly = isAnomaly,
                anomalyScore = anomalyScore.toDouble(),
                confidence = confidence
            )
        } catch (e: Exception) {
            e.printStackTrace()
            return AnomalyResult(
                isAnomaly = false,
                anomalyScore = 0.5,
                confidence = 0.0
            )
        }
    }

    /**
     * Calculate confidence based on how far the score is from the threshold
     */
    private fun calculateConfidence(anomalyScore: Float): Double {
        val distance = abs(anomalyScore - ANOMALY_THRESHOLD)
        return (distance * 2).coerceIn(0.0f, 1.0f).toDouble()
    }

    /**
     * Check if the model is loaded and ready for inference
     */
    fun isReady(): Boolean = isModelLoaded

    /**
     * Clean up resources
     */
    fun close() {
        tflite?.close()
        tflite = null
        isModelLoaded = false
    }
}

/**
 * AnomalyResult - Result of anomaly detection
 * 
 * @property isAnomaly Whether the input is classified as an anomaly
 * @property anomalyScore Anomaly score (0 to 1, higher = more anomalous)
 * @property confidence Confidence level of the prediction (0 to 1)
 */
data class AnomalyResult(
    val isAnomaly: Boolean,
    val anomalyScore: Double,
    val confidence: Double
)
