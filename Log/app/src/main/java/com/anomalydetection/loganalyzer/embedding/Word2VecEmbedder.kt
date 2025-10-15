package com.anomalydetection.loganalyzer.embedding

import android.content.Context
import com.google.gson.Gson
import com.google.gson.reflect.TypeToken
import java.io.InputStreamReader
import kotlin.math.sqrt

/**
 * Word2VecEmbedder - Converts log messages into embedding vectors using Word2Vec
 * 
 * This class loads a pre-trained Word2Vec model from the app's assets and provides
 * functionality to convert raw log text into fixed-length numerical vectors suitable
 * for machine learning analysis.
 * 
 * The embedding process:
 * 1. Tokenizes the log message by whitespace
 * 2. Looks up each token in the Word2Vec vocabulary
 * 3. Averages all token vectors to create a fixed-length embedding
 * 4. Normalizes the resulting vector
 * 
 * @param context Android context for accessing assets
 */
class Word2VecEmbedder(private val context: Context) {

    companion object {
        private const val EMBEDDING_DIM = 258 // Updated to match LogAIModel exported config
        private const val WORD_LOOKUP_FILE = "word_lookup.json"
        private const val OLD_MODEL_FILE = "word2vec_model.json" // Fallback
    }

    // Word2Vec vocabulary: maps words to their embedding vectors
    private val wordLookup: Map<String, FloatArray>
    
    // Default vector for unknown words (zero vector)
    private val unknownVector = FloatArray(EMBEDDING_DIM) { 0f }

    init {
        // Load the word lookup model from assets (try new format first, then fallback)
        wordLookup = loadWordLookup()
    }

    /**
     * Load word lookup from JSON file in assets
     * 
     * Tries new format first (word_lookup.json from LogAIModel),
     * falls back to old format (word2vec_model.json)
     * 
     * @return Map of words to their embedding vectors
     */
    private fun loadWordLookup(): Map<String, FloatArray> {
        return try {
            // Try to load new format from LogAIModel first
            val inputStream = try {
                context.assets.open(WORD_LOOKUP_FILE)
            } catch (e: Exception) {
                // Fallback to old format
                context.assets.open(OLD_MODEL_FILE)
            }
            
            val reader = InputStreamReader(inputStream)
            val type = object : TypeToken<Map<String, List<Float>>>() {}.type
            val modelData: Map<String, List<Float>> = Gson().fromJson(reader, type)
            reader.close()
            
            // Convert List<Float> to FloatArray for efficiency
            modelData.mapValues { entry -> 
                entry.value.toFloatArray() 
            }
        } catch (e: Exception) {
            e.printStackTrace()
            // If no model file exists, create a simple mock model
            createMockModel()
        }
    }

    /**
     * Create a mock Word2Vec model for testing when no real model is available
     * This generates random vectors for common log-related terms
     * 
     * @return Mock model with common log vocabulary
     */
    private fun createMockModel(): Map<String, FloatArray> {
        val commonWords = listOf(
            "error", "warning", "info", "debug", "critical", "fatal",
            "success", "failed", "timeout", "connection", "database",
            "server", "client", "request", "response", "login", "logout",
            "user", "system", "service", "crashed", "started", "stopped",
            "high", "low", "memory", "cpu", "disk", "network"
        )
        
        return commonWords.associateWith { word ->
            // Generate deterministic "random" vectors based on word hash
            FloatArray(EMBEDDING_DIM) { i ->
                val seed = word.hashCode() + i
                ((seed % 200) - 100) / 100f // Values between -1 and 1
            }
        }
    }

    /**
     * Convert a log message into an embedding vector
     * 
     * Process:
     * 1. Tokenize the message by whitespace and clean
     * 2. Look up each token in the Word2Vec model
     * 3. Average all found vectors
     * 4. Normalize the result
     * 
     * @param logMessage The raw log message to embed
     * @return Fixed-length embedding vector of size EMBEDDING_DIM
     */
    fun embedLogMessage(logMessage: String): FloatArray {
        // Tokenize: split by whitespace, convert to lowercase, filter empty
        val tokens = tokenize(logMessage)
        
        if (tokens.isEmpty()) {
            return unknownVector.clone()
        }
        
        // Accumulator for averaging vectors
        val embeddingSum = FloatArray(EMBEDDING_DIM) { 0f }
        var validTokenCount = 0
        
        // Look up each token and sum their vectors
        for (token in tokens) {
            val vector = wordLookup[token]
            if (vector != null) {
                for (i in vector.indices) {
                    embeddingSum[i] += vector[i]
                }
                validTokenCount++
            }
        }
        
        // If no valid tokens found, return unknown vector
        if (validTokenCount == 0) {
            return unknownVector.clone()
        }
        
        // Average the vectors
        val averagedEmbedding = FloatArray(EMBEDDING_DIM) { i ->
            embeddingSum[i] / validTokenCount
        }
        
        // Normalize the vector for better ML model performance
        return normalizeVector(averagedEmbedding)
    }

    /**
     * Tokenize a log message into individual words
     * 
     * @param logMessage Raw log text
     * @return List of cleaned, lowercase tokens
     */
    private fun tokenize(logMessage: String): List<String> {
        return logMessage
            .lowercase()
            .split(Regex("\\s+")) // Split by whitespace
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .map { cleanToken(it) }
            .filter { it.isNotEmpty() }
    }

    /**
     * Clean a token by removing punctuation and special characters
     * 
     * @param token Raw token
     * @return Cleaned token
     */
    private fun cleanToken(token: String): String {
        return token.replace(Regex("[^a-z0-9]"), "")
    }

    /**
     * Normalize a vector to unit length (L2 normalization)
     * This helps with ML model stability and performance
     * 
     * @param vector Input vector
     * @return Normalized vector
     */
    private fun normalizeVector(vector: FloatArray): FloatArray {
        val magnitude = sqrt(vector.sumOf { (it * it).toDouble() }.toFloat())
        
        return if (magnitude > 0f) {
            FloatArray(vector.size) { i -> vector[i] / magnitude }
        } else {
            vector
        }
    }

    /**
     * Get the dimension of the embedding vectors
     * 
     * @return Embedding dimension
     */
    fun getEmbeddingDimension(): Int = EMBEDDING_DIM

    /**
     * Check if a word exists in the vocabulary
     * 
     * @param word Word to check
     * @return true if word exists in model
     */
    fun hasWord(word: String): Boolean {
        return wordLookup.containsKey(word.lowercase())
    }

    /**
     * Get vocabulary size
     * 
     * @return Number of words in the model
     */
    fun getVocabularySize(): Int = wordLookup.size
}
