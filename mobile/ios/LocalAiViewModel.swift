import Foundation
import Combine

/// SwiftUI-facing local AI view model for Esoko.
///
/// This class intentionally hides the llama.cpp binding behind `LocalLlamaRuntime`
/// so the app can use llama.cpp directly, a Swift package wrapper, or a Metal
/// accelerated runtime later without changing the chat UI.
@MainActor
final class LocalAiViewModel: ObservableObject {
    @Published var chatLog: String = ""
    @Published var isModelReady: Bool = false
    @Published var isGenerating: Bool = false
    @Published var statusText: String = "Model not loaded"

    private let runtime: LocalLlamaRuntime
    private var turns: [ChatTurn] = []
    private var localMemory: String = ""

    init(runtime: LocalLlamaRuntime) {
        self.runtime = runtime
    }

    struct ChatTurn {
        let role: String
        let content: String
    }

    struct EngineConfig {
        var contextSize: Int32 = 2048
        var threads: Int32 = 4
        var temperature: Float = 0.7
        var topP: Float = 0.9
        var maxTokens: Int32 = 768
    }

    protocol LocalLlamaRuntime {
        func loadModel(path: String, config: EngineConfig) async throws
        func generate(prompt: String, maxTokens: Int32) async throws -> AsyncThrowingStream<String, Error>
        func close()
    }

    func loadModel(fileURL: URL, config: EngineConfig = EngineConfig()) async {
        statusText = "Loading local model..."
        do {
            try await runtime.loadModel(path: fileURL.path, config: config)
            isModelReady = true
            statusText = "Offline local model ready"
        } catch {
            isModelReady = false
            statusText = "Model load failed: \(error.localizedDescription)"
        }
    }

    func setLocalMemory(_ memory: String) {
        localMemory = String(memory.prefix(1200))
    }

    func send(_ userInput: String) async {
        guard isModelReady else {
            chatLog += "\nSystem: Load a local model first."
            return
        }

        let cleanInput = userInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanInput.isEmpty else { return }

        turns.append(ChatTurn(role: "user", content: cleanInput))
        chatLog += "\n\nU\n\(cleanInput)\n\nE\n"
        isGenerating = true

        let prompt = buildPrompt(userInput: cleanInput)
        var assistantText = ""

        do {
            let stream = try await runtime.generate(prompt: prompt, maxTokens: 768)
            for try await chunk in stream {
                assistantText += chunk
                chatLog += chunk
            }
            turns.append(ChatTurn(role: "assistant", content: assistantText))
            turns = Array(turns.suffix(32))
        } catch {
            chatLog += "\nGeneration failed: \(error.localizedDescription)"
        }

        isGenerating = false
    }

    private func buildPrompt(userInput: String) -> String {
        var prompt = """
        <|im_start|>system
        You are Esoko AI running privately on this phone. Answer clearly, keep conversation context, use markdown when useful, and say when current online facts cannot be verified offline.
        """

        if !localMemory.isEmpty {
            prompt += "\n\nLocal memory:\n\(localMemory)"
        }

        prompt += "\n<|im_end|>\n"

        for turn in turns.suffix(16) {
            let role = turn.role == "assistant" ? "assistant" : "user"
            prompt += "<|im_start|>\(role)\n\(turn.content)<|im_end|>\n"
        }

        prompt += "<|im_start|>assistant\n"
        return prompt
    }

    deinit {
        runtime.close()
    }
}
