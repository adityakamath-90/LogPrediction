package com.anomalydetection.loganalyzer

import android.Manifest
import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat
import androidx.lifecycle.lifecycleScope
import com.anomalydetection.loganalyzer.databinding.ActivityMainBinding
import com.anomalydetection.loganalyzer.embedding.Word2VecEmbedder
import com.anomalydetection.loganalyzer.ml.IsolationForestDetector
import com.anomalydetection.loganalyzer.processor.LogProcessor
import com.anomalydetection.loganalyzer.remediation.RemediationEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * MainActivity - Main entry point for the Log Anomaly Detection App
 * 
 * This activity provides the UI for inputting log messages and displays
 * the anomaly detection results. It integrates the Word2Vec embedder,
 * Isolation Forest detector, and log processor components.
 * 
 * Features:
 * - Manual log input
 * - Real-time anomaly detection
 * - Results display with remediation suggestions
 * - Notification alerts for detected anomalies
 */
class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var logProcessor: LogProcessor
    private lateinit var remediationEngine: RemediationEngine
    private val CHANNEL_ID = "anomaly_detection_channel"
    private val NOTIFICATION_ID = 1
    private val NOTIFICATION_PERMISSION_CODE = 100

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        // Create notification channel for anomaly alerts
        createNotificationChannel()

        // Request notification permission for Android 13+
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            if (ActivityCompat.checkSelfPermission(
                    this,
                    Manifest.permission.POST_NOTIFICATIONS
                ) != PackageManager.PERMISSION_GRANTED
            ) {
                ActivityCompat.requestPermissions(
                    this,
                    arrayOf(Manifest.permission.POST_NOTIFICATIONS),
                    NOTIFICATION_PERMISSION_CODE
                )
            }
        }

        // Initialize the log processor with embedder and detector
        initializeProcessor()

        // Set up button click listener
        binding.btnCheckLog.setOnClickListener {
            val logMessage = binding.etLogInput.text.toString()
            if (logMessage.isNotBlank()) {
                processLog(logMessage)
            } else {
                Toast.makeText(this, "Please enter a log message", Toast.LENGTH_SHORT).show()
            }
        }

        // Add sample logs button
        binding.btnLoadSample.setOnClickListener {
            loadSampleLog()
        }
    }

    /**
     * Initialize the log processor with Word2Vec embedder and Isolation Forest detector
     * This loads the models from assets and prepares them for inference
     */
    private fun initializeProcessor() {
        lifecycleScope.launch {
            try {
                binding.tvStatus.text = "Loading models..."
                
                withContext(Dispatchers.IO) {
                    val embedder = Word2VecEmbedder(this@MainActivity)
                    val detector = IsolationForestDetector(this@MainActivity)
                    logProcessor = LogProcessor(embedder, detector)
                    remediationEngine = RemediationEngine(this@MainActivity)
                }
                
                binding.tvStatus.text = "Models loaded. Ready to analyze logs."
                binding.btnCheckLog.isEnabled = true
                binding.btnLoadSample.isEnabled = true
            } catch (e: Exception) {
                binding.tvStatus.text = "Error loading models: ${e.message}"
                e.printStackTrace()
            }
        }
    }

    /**
     * Process a log message through the anomaly detection pipeline
     * 
     * @param logMessage The raw log message to analyze
     */
    private fun processLog(logMessage: String) {
        lifecycleScope.launch {
            try {
                binding.tvStatus.text = "Analyzing log..."
                
                val result = withContext(Dispatchers.IO) {
                    logProcessor.processLog(logMessage)
                }
                
                // Get remediation suggestion
                val remediation = remediationEngine.predictRemediation(
                    logMessage,
                    result.isAnomaly,
                    result.anomalyScore
                )
                
                // Display results
                val resultText = buildString {
                    append("Status: ${result.status}\n\n")
                    append("Log: ${result.logMessage}\n\n")
                    append("Anomaly Score: ${"%.4f".format(result.anomalyScore)}\n\n")
                    if (result.isAnomaly) {
                        append("⚠️ ANOMALY DETECTED\n\n")
                        append("Category: ${remediation.category}\n")
                        append("Severity: ${remediation.severity.uppercase()}\n")
                        append("Confidence: ${"%.2f".format(remediation.confidence)}\n\n")
                        append("💡 Remediation:\n${remediation.remediation}\n\n")
                        if (remediation.matchedPatterns.isNotEmpty()) {
                            append("Matched Patterns: ${remediation.matchedPatterns.joinToString(", ")}")
                        }
                    } else {
                        append("✓ Normal Log\n")
                        append("${remediation.remediation}")
                    }
                }
                
                binding.tvResults.text = resultText
                binding.tvStatus.text = "Analysis complete"
                
                // Send notification if anomaly detected
                if (result.isAnomaly) {
                    sendAnomalyNotification(logMessage, remediation.remediation)
                }
                
            } catch (e: Exception) {
                binding.tvResults.text = "Error: ${e.message}"
                binding.tvStatus.text = "Analysis failed"
                e.printStackTrace()
            }
        }
    }

    /**
     * Load a sample log message for testing
     */
    private fun loadSampleLog() {
        val sampleLogs = listOf(
            "2024-10-13 10:23:45 INFO: User login successful",
            "2024-10-13 10:24:12 ERROR: Database connection timeout",
            "2024-10-13 10:25:00 WARNING: High memory usage detected",
            "2024-10-13 10:26:33 CRITICAL: Service crashed unexpectedly",
            "2024-10-13 10:27:15 INFO: Request processed successfully"
        )
        
        val randomLog = sampleLogs.random()
        binding.etLogInput.setText(randomLog)
    }

    /**
     * Create notification channel for anomaly alerts (required for Android 8.0+)
     */
    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val name = "Anomaly Detection Alerts"
            val descriptionText = "Notifications for detected log anomalies"
            val importance = NotificationManager.IMPORTANCE_HIGH
            val channel = NotificationChannel(CHANNEL_ID, name, importance).apply {
                description = descriptionText
            }
            
            val notificationManager: NotificationManager =
                getSystemService(NOTIFICATION_SERVICE) as NotificationManager
            notificationManager.createNotificationChannel(channel)
        }
    }

    /**
     * Send a notification when an anomaly is detected
     * 
     * @param logMessage The log message that triggered the anomaly
     * @param remediation The suggested remediation action
     */
    private fun sendAnomalyNotification(logMessage: String, remediation: String) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            if (ActivityCompat.checkSelfPermission(
                    this,
                    Manifest.permission.POST_NOTIFICATIONS
                ) != PackageManager.PERMISSION_GRANTED
            ) {
                return
            }
        }

        val builder = NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_dialog_alert)
            .setContentTitle("⚠️ Anomaly Detected")
            .setContentText("Unusual log pattern detected")
            .setStyle(
                NotificationCompat.BigTextStyle()
                    .bigText("Anomaly detected in log:\n${logMessage.take(80)}...\n\nRemediation: $remediation")
            )
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setAutoCancel(true)

        with(NotificationManagerCompat.from(this)) {
            notify(NOTIFICATION_ID, builder.build())
        }
    }
}
