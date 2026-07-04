/**
 * Gemini AI Client — Secondary LLM fallback for IFA/Esoko.
 * Uses the Gemini REST API directly. No SDK dependency required.
 * Set GEMINI_API_KEY in .env to enable.
 */

export type GeminiMessage = {
  role: "user" | "model";
  parts: Array<{ text: string }>;
};

export type GeminiResult = {
  answer: string;
  raw: unknown;
  model: string;
};

const DEFAULT_GEMINI_MODEL = "gemini-2.0-flash";
const GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models";

export function isGeminiEnabled(): boolean {
  const key = String(process.env.GEMINI_API_KEY || "").trim();
  return key.length > 0 && !key.startsWith("PASTE_") && key !== "your_key_here";
}

function nimRoleToGemini(role: string): "user" | "model" {
  return role === "assistant" ? "model" : "user";
}

/**
 * Convert NIM/OpenAI-style messages to Gemini content array.
 * Skips system messages (they go into systemInstruction instead).
 */
function toGeminiContents(
  messages: Array<{ role: string; content: string }>
): GeminiMessage[] {
  const result: GeminiMessage[] = [];
  for (const msg of messages) {
    if (msg.role === "system") continue;
    const geminiRole = nimRoleToGemini(msg.role);
    // Merge consecutive messages with the same role (Gemini requires alternating)
    const last = result[result.length - 1];
    if (last && last.role === geminiRole) {
      last.parts[0].text += "\n" + msg.content;
    } else {
      result.push({ role: geminiRole, parts: [{ text: msg.content }] });
    }
  }
  return result;
}

/**
 * Send a chat query to Gemini and return the response.
 *
 * @param userInput       The current user message.
 * @param conversationMessages  Previous turns in NIM/OpenAI format.
 * @param systemPrompt    System-level instructions.
 * @param retrievalContext  RAG / local knowledge context.
 * @param timeoutMs       Request timeout.
 */
export async function askGemini(
  userInput: string,
  conversationMessages: Array<{ role: string; content: string }> = [],
  systemPrompt = "You are Esoko AI, a helpful, honest assistant. Answer directly and say when you are unsure.",
  retrievalContext = "",
  timeoutMs = 45000
): Promise<GeminiResult | null> {
  if (!isGeminiEnabled()) return null;

  const apiKey = String(process.env.GEMINI_API_KEY || "").trim();
  const model = String(process.env.GEMINI_MODEL || DEFAULT_GEMINI_MODEL).trim();
  const url = `${GEMINI_BASE}/${model}:generateContent?key=${apiKey}`;

  // Build system instruction (combine system prompt + retrieval context)
  const sysText = [systemPrompt, retrievalContext].filter(Boolean).join("\n\n---\n\n");

  // Build Gemini content array from conversation history + current user message
  const historyContents = toGeminiContents(conversationMessages);
  const contents: GeminiMessage[] = [
    ...historyContents,
    { role: "user", parts: [{ text: userInput }] }
  ];

  // Ensure we end with a "user" turn (Gemini requirement)
  if (contents.length > 0 && contents[contents.length - 1].role !== "user") {
    contents.push({ role: "user", parts: [{ text: userInput }] });
  }

  const body = {
    ...(sysText ? { systemInstruction: { parts: [{ text: sysText }] } } : {}),
    contents,
    generationConfig: {
      maxOutputTokens: Number(process.env.NVIDIA_NIM_MAX_TOKENS || "1024"),
      temperature: Number(process.env.NVIDIA_NIM_TEMPERATURE || "0.3"),
      topP: 0.9,
      topK: 40
    },
    safetySettings: [
      { category: "HARM_CATEGORY_HARASSMENT", threshold: "BLOCK_ONLY_HIGH" },
      { category: "HARM_CATEGORY_HATE_SPEECH", threshold: "BLOCK_ONLY_HIGH" },
      { category: "HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold: "BLOCK_ONLY_HIGH" },
      { category: "HARM_CATEGORY_DANGEROUS_CONTENT", threshold: "BLOCK_ONLY_HIGH" }
    ]
  };

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: controller.signal
    });

    if (!response.ok) {
      const errText = await response.text().catch(() => "");
      console.warn(`[GEMINI] HTTP ${response.status}: ${errText.slice(0, 300)}`);
      return null;
    }

    const parsed: any = await response.json();

    // Check for content blocks (safety refusals)
    const finishReason = parsed?.candidates?.[0]?.finishReason;
    if (finishReason === "SAFETY" || finishReason === "RECITATION") {
      console.warn("[GEMINI] Response blocked:", finishReason);
      return null;
    }

    const text = parsed?.candidates?.[0]?.content?.parts?.[0]?.text;
    if (!text || typeof text !== "string" || !text.trim()) {
      console.warn("[GEMINI] Empty response from Gemini.");
      return null;
    }

    console.info(`[GEMINI] Served response from ${model} (${text.length} chars).`);
    return { answer: text.trim(), raw: parsed, model };
  } catch (err: any) {
    if (err?.name === "AbortError") {
      console.warn("[GEMINI] Request timed out.");
    } else {
      console.warn("[GEMINI] Fetch failed:", err?.message || err);
    }
    return null;
  } finally {
    clearTimeout(timeout);
  }
}
