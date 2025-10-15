package com.anomalydetection.loganalyzer.embedding

import android.content.Context
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Unit tests for Word2VecEmbedder
 * 
 * Tests the embedding generation functionality including:
 * - Tokenization
 * - Vector generation
 * - Vector normalization
 * - Edge cases (empty strings, unknown words)
 */
@RunWith(AndroidJUnit4::class)
class Word2VecEmbedderTest {

    private lateinit var embedder: Word2VecEmbedder
    private lateinit var context: Context

    @Before
    fun setup() {
        context = ApplicationProvider.getApplicationContext()
        embedder = Word2VecEmbedder(context)
    }

    @Test
    fun testEmbeddingDimensionIsCorrect() {
        val embedding = embedder.embedLogMessage("test log message")
        assertEquals(50, embedding.size)
    }

    @Test
    fun testEmbeddingIsNotEmpty() {
        val embedding = embedder.embedLogMessage("error database connection failed")
        assertNotNull(embedding)
        assertTrue(embedding.isNotEmpty())
    }

    @Test
    fun testEmbeddingIsNormalized() {
        val embedding = embedder.embedLogMessage("error timeout connection")
        
        // Calculate magnitude
        val magnitude = kotlin.math.sqrt(embedding.sumOf { (it * it).toDouble() }.toFloat())
        
        // Normalized vector should have magnitude close to 1
        assertTrue(magnitude >= 0.99f && magnitude <= 1.01f)
    }

    @Test
    fun testEmptyStringReturnsZeroVector() {
        val embedding = embedder.embedLogMessage("")
        
        // Empty string should return zero vector
        val isZeroVector = embedding.all { it == 0f }
        assertTrue(isZeroVector)
    }

    @Test
    fun testSimilarLogsHaveSimilarEmbeddings() {
        val embedding1 = embedder.embedLogMessage("error database connection failed")
        val embedding2 = embedder.embedLogMessage("error database connection timeout")
        
        // Calculate cosine similarity
        val dotProduct = embedding1.zip(embedding2).sumOf { (a, b) -> (a * b).toDouble() }
        
        // Similar logs should have positive cosine similarity
        assertTrue(dotProduct > 0.5)
    }

    @Test
    fun testDifferentLogsHaveDifferentEmbeddings() {
        val embedding1 = embedder.embedLogMessage("error database connection")
        val embedding2 = embedder.embedLogMessage("success user login")
        
        // Different embeddings should not be identical
        assertFalse(embedding1.contentEquals(embedding2))
    }

    @Test
    fun testVocabularySize() {
        val vocabSize = embedder.getVocabularySize()
        assertTrue(vocabSize > 0)
    }

    @Test
    fun testGetEmbeddingDimension() {
        assertEquals(50, embedder.getEmbeddingDimension())
    }

    @Test
    fun testLongLogMessage() {
        val longLog = "error ".repeat(100) + "database connection failed"
        val embedding = embedder.embedLogMessage(longLog)
        
        assertEquals(50, embedding.size)
        assertFalse(embedding.all { it == 0f })
    }

    @Test
    fun testLogWithSpecialCharacters() {
        val logWithSpecial = "2024-10-13 10:23:45 [ERROR] Database connection failed @ server:5432"
        val embedding = embedder.embedLogMessage(logWithSpecial)
        
        assertEquals(50, embedding.size)
    }

    @Test
    fun testCaseInsensitivity() {
        val embedding1 = embedder.embedLogMessage("ERROR DATABASE CONNECTION")
        val embedding2 = embedder.embedLogMessage("error database connection")
        
        // Should produce same embeddings (case-insensitive)
        assertArrayEquals(embedding1, embedding2, 0.0001f)
    }
}
