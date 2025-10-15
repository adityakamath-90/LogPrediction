package com.anomalydetection.loganalyzer.remediation

import android.content.Context
import android.util.Log
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader

/**
 * Data class to hold remediation information
 */
data class RemediationResult(
    val remediation: String,
    val severity: String,
    val category: String,
    val confidence: Double,
    val matchedPatterns: List<String>
)

/**
 * RemediationEngine loads remediation guide from assets and predicts
 * appropriate remediation steps for detected anomalies in log messages.
 * 
 * This is a rule-based approach using keyword pattern matching.
 */
class RemediationEngine(private val context: Context) {
    
    companion object {
        private const val TAG = "RemediationEngine"
        private const val REMEDIATION_GUIDE_FILE = "remediation_guide.json"
    }
    
    private var remediations: MutableMap<String, RemediationInfo> = mutableMapOf()
    private var defaultRemediation: RemediationInfo? = null
    
    data class RemediationInfo(
        val patterns: List<String>,
        val remediation: String,
        val severity: String
    )
    
    init {
        loadRemediationGuide()
    }
    
    /**
     * Load remediation guide from assets
     */
    private fun loadRemediationGuide() {
        try {
            val jsonString = context.assets.open(REMEDIATION_GUIDE_FILE).bufferedReader().use { it.readText() }
            val jsonObject = JSONObject(jsonString)
            
            // Load remediations
            val remediationsJson = jsonObject.getJSONObject("remediations")
            val keys = remediationsJson.keys()
            
            while (keys.hasNext()) {
                val category = keys.next()
                val info = remediationsJson.getJSONObject(category)
                
                val patterns = mutableListOf<String>()
                val patternsArray = info.getJSONArray("patterns")
                for (i in 0 until patternsArray.length()) {
                    patterns.add(patternsArray.getString(i))
                }
                
                remediations[category] = RemediationInfo(
                    patterns = patterns,
                    remediation = info.getString("remediation"),
                    severity = info.getString("severity")
                )
            }
            
            // Load default remediation
            val defaultJson = jsonObject.getJSONObject("default_remediation")
            defaultRemediation = RemediationInfo(
                patterns = emptyList(),
                remediation = defaultJson.getString("remediation"),
                severity = defaultJson.getString("severity")
            )
            
            Log.i(TAG, "Loaded ${remediations.size} remediation patterns")
            
        } catch (e: Exception) {
            Log.e(TAG, "Error loading remediation guide: ${e.message}", e)
        }
    }
    
    /**
     * Predict remediation for a log message
     * 
     * @param logMessage The log message to analyze
     * @param isAnomaly Whether the log was detected as an anomaly
     * @param anomalyScore The anomaly score (0-1, higher = more anomalous)
     * @return RemediationResult with suggested remediation
     */
    fun predictRemediation(
        logMessage: String,
        isAnomaly: Boolean = false,
        anomalyScore: Double = 0.0
    ): RemediationResult {
        
        if (!isAnomaly) {
            return RemediationResult(
                remediation = "No action needed - log appears normal",
                severity = "none",
                category = "normal",
                confidence = 1.0,
                matchedPatterns = emptyList()
            )
        }
        
        val logLower = logMessage.lowercase()
        
        // Find matching patterns
        val matches = mutableListOf<MatchInfo>()
        
        for ((category, info) in remediations) {
            val matchedPatterns = info.patterns.filter { pattern ->
                logLower.contains(pattern.lowercase())
            }
            
            if (matchedPatterns.isNotEmpty()) {
                matches.add(
                    MatchInfo(
                        category = category,
                        remediation = info.remediation,
                        severity = info.severity,
                        matchedPatterns = matchedPatterns,
                        matchCount = matchedPatterns.size
                    )
                )
            }
        }
        
        // Sort by match count (descending)
        matches.sortByDescending { it.matchCount }
        
        return if (matches.isNotEmpty()) {
            val bestMatch = matches[0]
            val confidence = minOf(
                0.5 + (bestMatch.matchCount * 0.1) + (anomalyScore * 0.4),
                1.0
            )
            
            RemediationResult(
                remediation = bestMatch.remediation,
                severity = bestMatch.severity,
                category = bestMatch.category,
                confidence = confidence,
                matchedPatterns = bestMatch.matchedPatterns
            )
        } else {
            // Use default remediation
            RemediationResult(
                remediation = defaultRemediation?.remediation 
                    ?: "Review logs for details. Contact support if issue persists.",
                severity = "unknown",
                category = "unknown",
                confidence = anomalyScore,
                matchedPatterns = emptyList()
            )
        }
    }
    
    /**
     * Predict remediation for multiple log messages
     */
    fun predictBatch(
        logMessages: List<String>,
        anomalyFlags: List<Boolean>,
        anomalyScores: List<Double>
    ): List<RemediationResult> {
        require(logMessages.size == anomalyFlags.size && logMessages.size == anomalyScores.size) {
            "All input lists must have the same size"
        }
        
        return logMessages.mapIndexed { index, log ->
            predictRemediation(log, anomalyFlags[index], anomalyScores[index])
        }
    }
    
    /**
     * Get statistics about remediation predictions
     */
    fun getStatistics(predictions: List<RemediationResult>): Map<String, Any> {
        if (predictions.isEmpty()) return emptyMap()
        
        val severityCounts = predictions.groupingBy { it.severity }.eachCount()
        val categoryCounts = predictions.groupingBy { it.category }.eachCount()
        val avgConfidence = predictions.map { it.confidence }.average()
        
        return mapOf(
            "total_predictions" to predictions.size,
            "severity_distribution" to severityCounts,
            "category_distribution" to categoryCounts,
            "average_confidence" to avgConfidence
        )
    }
    
    private data class MatchInfo(
        val category: String,
        val remediation: String,
        val severity: String,
        val matchedPatterns: List<String>,
        val matchCount: Int
    )
}
