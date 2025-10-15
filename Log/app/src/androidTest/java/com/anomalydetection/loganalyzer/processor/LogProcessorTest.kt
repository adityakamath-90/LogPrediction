package com.anomalydetection.loganalyzer.processor

import android.content.Context
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import com.anomalydetection.loganalyzer.embedding.Word2VecEmbedder
import com.anomalydetection.loganalyzer.ml.IsolationForestDetector
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Unit tests for LogProcessor
 * 
 * Tests the complete log processing pipeline including:
 * - Log processing workflow
 * - Remediation suggestions
 * - Batch processing
 * - Statistics calculation
 */
@RunWith(AndroidJUnit4::class)
class LogProcessorTest {

    private lateinit var logProcessor: LogProcessor
    private lateinit var context: Context

    @Before
    fun setup() {
        context = ApplicationProvider.getApplicationContext()
        val embedder = Word2VecEmbedder(context)
        val detector = IsolationForestDetector()
        logProcessor = LogProcessor(embedder, detector)
    }

    @Test
    fun testProcessLogReturnsValidResult() {
        val logMessage = "2024-10-13 ERROR: Database connection timeout"
        val result = logProcessor.processLog(logMessage)
        
        assertNotNull(result)
        assertEquals(logMessage, result.logMessage)
        assertNotNull(result.embedding)
        assertEquals(50, result.embedding.size)
        assertTrue(result.anomalyScore >= 0.0 && result.anomalyScore <= 1.0)
    }

    @Test
    fun testProcessLogStatusCorrect() {
        val logMessage = "INFO: User login successful"
        val result = logProcessor.processLog(logMessage)
        
        assertTrue(result.status == "NORMAL" || result.status == "ANOMALY")
    }

    @Test
    fun testRemediationSuggestionForMemoryIssue() {
        val logMessage = "ERROR: Out of memory exception"
        val result = logProcessor.processLog(logMessage)
        
        if (result.isAnomaly) {
            assertTrue(result.remediationSuggestion.contains("memory", ignoreCase = true))
        }
    }

    @Test
    fun testRemediationSuggestionForConnectionIssue() {
        val logMessage = "ERROR: Connection timeout to database"
        val result = logProcessor.processLog(logMessage)
        
        if (result.isAnomaly) {
            assertTrue(
                result.remediationSuggestion.contains("timeout", ignoreCase = true) ||
                result.remediationSuggestion.contains("connection", ignoreCase = true)
            )
        }
    }

    @Test
    fun testBatchProcessing() {
        val logMessages = listOf(
            "INFO: User login successful",
            "ERROR: Database connection failed",
            "WARNING: High CPU usage detected",
            "INFO: Request processed successfully"
        )
        
        val results = logProcessor.processBatch(logMessages)
        
        assertEquals(logMessages.size, results.size)
        results.forEach { result ->
            assertNotNull(result)
            assertTrue(result.anomalyScore >= 0.0 && result.anomalyScore <= 1.0)
        }
    }

    @Test
    fun testStatisticsCalculation() {
        val logMessages = listOf(
            "INFO: Normal operation",
            "INFO: All systems running",
            "ERROR: Critical failure"
        )
        
        val processedLogs = logProcessor.processBatch(logMessages)
        val statistics = logProcessor.getStatistics(processedLogs)
        
        assertEquals(3, statistics.totalLogs)
        assertTrue(statistics.normalCount >= 0)
        assertTrue(statistics.anomalyCount >= 0)
        assertEquals(3, statistics.normalCount + statistics.anomalyCount)
        assertTrue(statistics.anomalyRate >= 0.0 && statistics.anomalyRate <= 1.0)
    }

    @Test
    fun testEmptyBatchProcessing() {
        val results = logProcessor.processBatch(emptyList())
        
        assertTrue(results.isEmpty())
    }

    @Test
    fun testStatisticsForEmptyList() {
        val statistics = logProcessor.getStatistics(emptyList())
        
        assertEquals(0, statistics.totalLogs)
        assertEquals(0, statistics.normalCount)
        assertEquals(0, statistics.anomalyCount)
        assertEquals(0.0, statistics.anomalyRate, 0.0001)
    }

    @Test
    fun testProcessedLogEquality() {
        val logMessage = "TEST: Sample log message"
        val result1 = logProcessor.processLog(logMessage)
        val result2 = logProcessor.processLog(logMessage)
        
        // Same log should produce same results
        assertEquals(result1.logMessage, result2.logMessage)
        assertArrayEquals(result1.embedding, result2.embedding, 0.0001f)
    }

    @Test
    fun testLongLogMessage() {
        val longLog = "ERROR: " + "This is a very long log message with many words. ".repeat(20)
        val result = logProcessor.processLog(longLog)
        
        assertNotNull(result)
        assertEquals(50, result.embedding.size)
    }

    @Test
    fun testSpecialCharactersInLog() {
        val logWithSpecial = "2024-10-13 [ERROR] @#$%^&*() Database failed!"
        val result = logProcessor.processLog(logWithSpecial)
        
        assertNotNull(result)
        assertEquals(50, result.embedding.size)
    }
}
