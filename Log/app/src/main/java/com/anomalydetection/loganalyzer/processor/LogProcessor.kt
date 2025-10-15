package com.anomalydetection.loganalyzer.processor

import com.anomalydetection.loganalyzer.embedding.Word2VecEmbedder
import com.anomalydetection.loganalyzer.ml.IsolationForestDetector

/**
 * LogProcessor - Orchestrates the log analysis pipeline
 * 
 * This class integrates the embedding and anomaly detection modules to provide
 * end-to-end log analysis functionality. It:
 * 1. Receives raw log messages
 * 2. Converts them to embeddings using Word2Vec
 * 3. Detects anomalies using Isolation Forest
 * 4. Provides remediation suggestions for detected anomalies
 * 
 * @param embedder Word2Vec embedder for converting logs to vectors
 * @param detector Isolation Forest detector for anomaly classification
 */
class LogProcessor(
    private val embedder: Word2VecEmbedder,
    private val detector: IsolationForestDetector
) {

    /**
     * Process a log message through the complete analysis pipeline
     * 
     * @param logMessage Raw log message text
     * @return ProcessedLog containing analysis results
     */
    fun processLog(logMessage: String): ProcessedLog {
        // Step 1: Create embedding from log message
        val embedding = embedder.embedLogMessage(logMessage)
        
        // Step 2: Detect anomaly
        val anomalyResult = detector.detectAnomaly(embedding)
        
        // Step 3: Determine status and remediation
        val status = if (anomalyResult.isAnomaly) "ANOMALY" else "NORMAL"
        val remediation = if (anomalyResult.isAnomaly) {
            getRemediationSuggestion(logMessage)
        } else {
            "No action required"
        }
        
        return ProcessedLog(
            logMessage = logMessage,
            embedding = embedding,
            isAnomaly = anomalyResult.isAnomaly,
            anomalyScore = anomalyResult.anomalyScore,
            confidence = anomalyResult.confidence,
            status = status,
            remediationSuggestion = remediation
        )
    }

    /**
     * Generate remediation suggestions based on log content
     * 
     * This uses keyword matching to provide contextual remediation advice.
     * In a production system, this could use an LLM or rule-based expert system.
     * 
     * @param logMessage The anomalous log message
     * @return Suggested remediation action
     */
    private fun getRemediationSuggestion(logMessage: String): String {
        val lowerLog = logMessage.lowercase()
        
        return when {
            lowerLog.contains("memory") || lowerLog.contains("oom") -> 
                "High memory usage detected. Suggestion: Restart service, check for memory leaks, or increase allocated memory."
            
            lowerLog.contains("timeout") || lowerLog.contains("connection") -> 
                "Connection timeout detected. Suggestion: Check network connectivity, verify service endpoints, or increase timeout values."
            
            lowerLog.contains("database") || lowerLog.contains("db") || lowerLog.contains("sql") -> 
                "Database issue detected. Suggestion: Check database connection pool, verify query performance, or restart database service."
            
            lowerLog.contains("crash") || lowerLog.contains("fatal") || lowerLog.contains("critical") -> 
                "Critical failure detected. Suggestion: Immediate investigation required. Check logs for stack trace, restart affected services."
            
            lowerLog.contains("disk") || lowerLog.contains("storage") || lowerLog.contains("space") -> 
                "Storage issue detected. Suggestion: Clean up old files, expand storage capacity, or check disk quotas."
            
            lowerLog.contains("cpu") || lowerLog.contains("high load") -> 
                "High CPU usage detected. Suggestion: Identify resource-intensive processes, optimize code, or scale resources."
            
            lowerLog.contains("authentication") || lowerLog.contains("login") || lowerLog.contains("unauthorized") -> 
                "Authentication issue detected. Suggestion: Verify credentials, check authentication service, or review access policies."
            
            lowerLog.contains("permission") || lowerLog.contains("denied") || lowerLog.contains("forbidden") -> 
                "Permission error detected. Suggestion: Review user permissions, check file/directory access rights, or update security policies."
            
            else -> 
                "Unusual pattern detected. Suggestion: Review full context of log, check related services, and monitor for recurring patterns."
        }
    }

    /**
     * Batch process multiple log messages
     * 
     * @param logMessages List of log messages to process
     * @return List of processed log results
     */
    fun processBatch(logMessages: List<String>): List<ProcessedLog> {
        return logMessages.map { processLog(it) }
    }

    /**
     * Get statistics about processed logs
     * 
     * @param processedLogs List of processed logs
     * @return LogStatistics summary
     */
    fun getStatistics(processedLogs: List<ProcessedLog>): LogStatistics {
        val totalLogs = processedLogs.size
        val anomalyCount = processedLogs.count { it.isAnomaly }
        val normalCount = totalLogs - anomalyCount
        val avgAnomalyScore = if (totalLogs > 0) {
            processedLogs.sumOf { it.anomalyScore } / totalLogs
        } else {
            0.0
        }
        
        return LogStatistics(
            totalLogs = totalLogs,
            normalCount = normalCount,
            anomalyCount = anomalyCount,
            anomalyRate = if (totalLogs > 0) anomalyCount.toDouble() / totalLogs else 0.0,
            averageAnomalyScore = avgAnomalyScore
        )
    }
}

/**
 * ProcessedLog - Result of log processing
 * 
 * @property logMessage Original log message
 * @property embedding Vector representation of the log
 * @property isAnomaly Whether log is classified as anomaly
 * @property anomalyScore Anomaly score (0 to 1)
 * @property confidence Confidence of prediction (0 to 1)
 * @property status Human-readable status
 * @property remediationSuggestion Suggested action for remediation
 */
data class ProcessedLog(
    val logMessage: String,
    val embedding: FloatArray,
    val isAnomaly: Boolean,
    val anomalyScore: Double,
    val confidence: Double,
    val status: String,
    val remediationSuggestion: String
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (javaClass != other?.javaClass) return false

        other as ProcessedLog

        if (logMessage != other.logMessage) return false
        if (!embedding.contentEquals(other.embedding)) return false
        if (isAnomaly != other.isAnomaly) return false
        if (anomalyScore != other.anomalyScore) return false

        return true
    }

    override fun hashCode(): Int {
        var result = logMessage.hashCode()
        result = 31 * result + embedding.contentHashCode()
        result = 31 * result + isAnomaly.hashCode()
        result = 31 * result + anomalyScore.hashCode()
        return result
    }
}

/**
 * LogStatistics - Statistical summary of processed logs
 * 
 * @property totalLogs Total number of logs processed
 * @property normalCount Number of normal logs
 * @property anomalyCount Number of anomalous logs
 * @property anomalyRate Percentage of anomalous logs
 * @property averageAnomalyScore Average anomaly score across all logs
 */
data class LogStatistics(
    val totalLogs: Int,
    val normalCount: Int,
    val anomalyCount: Int,
    val anomalyRate: Double,
    val averageAnomalyScore: Double
)
