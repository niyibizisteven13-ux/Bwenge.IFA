package com.esoko.mobile.ai

import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import java.io.Closeable
import java.io.File

/**
 * Android on-device AI bridge for Esoko.
 *
 * Replace the LlamaRuntime adapter with the exact llama.cpp wrapper used by the
 * native app. Keeping that wrapper behind an interface lets the chat app switch
 * libraries without rewriting conversation memory, prompt building, or UI code.
 */
class OnDeviceAiEngine(
    private val runtime: LlamaRuntime,
    private val config: EngineConfig = EngineConfig()
) : Closeable {
    private var loadedModelPath: String? = null

    data class EngineConfig(
        val contextSize: Int = 2048,
        val threads: Int = 4,
        val temperature: Float = 0.7f,
        val topP: Float = 0.9f,
        val maxTokens: Int = 768
    )

    data class ChatTurn(
        val role: String,
        val content: String
    )

    interface LlamaRuntime : Closeable {
        suspend fun load(
            modelPath: String,
            contextSize: Int,
            threads: Int,
            temperature: Float,
            topP: Float
        )

        fun stream(prompt: String, maxTokens: Int): Flow<String>
    }

    suspend fun loadModel(modelFile: File): Boolean {
        return try {
            require(modelFile.exists()) { "Model does not exist: ${modelFile.absolutePath}" }
            require(modelFile.extension.equals("gguf", ignoreCase = true)) { "Model must be a .gguf file" }

            runtime.load(
                modelPath = modelFile.absolutePath,
                contextSize = config.contextSize,
                threads = config.threads,
                temperature = config.temperature,
                topP = config.topP
            )
            loadedModelPath = modelFile.absolutePath
            true
        } catch (error: Throwable) {
            Log.e("EsokoAI", "Failed to load local model", error)
            false
        }
    }

    fun streamChat(
        userMessage: String,
        conversation: List<ChatTurn> = emptyList(),
        memory: String = ""
    ): Flow<String> {
        val modelPath = loadedModelPath
        if (modelPath == null) {
            return flow { emit("Local model is not loaded yet.") }
        }

        val prompt = buildPrompt(userMessage, conversation.takeLast(16), memory)
        return runtime.stream(prompt, config.maxTokens).flowOn(Dispatchers.Default)
    }

    private fun buildPrompt(
        userMessage: String,
        conversation: List<ChatTurn>,
        memory: String
    ): String {
        val compactMemory = memory.trim().take(1200)
        return buildString {
            append("<|im_start|>system\n")
            append("You are Esoko AI running privately on this phone. ")
            append("Answer clearly, keep conversation context, use markdown when useful, ")
            append("and say when current online facts cannot be verified offline.\n")
            if (compactMemory.isNotBlank()) {
                append("\nLocal memory:\n")
                append(compactMemory)
                append("\n")
            }
            append("<|im_end|>\n")

            conversation.forEach { turn ->
                val role = if (turn.role == "assistant") "assistant" else "user"
                append("<|im_start|>")
                append(role)
                append("\n")
                append(turn.content.trim())
                append("<|im_end|>\n")
            }

            append("<|im_start|>user\n")
            append(userMessage.trim())
            append("<|im_end|>\n")
            append("<|im_start|>assistant\n")
        }
    }

    override fun close() {
        runtime.close()
        loadedModelPath = null
    }
}
