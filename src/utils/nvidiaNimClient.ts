export type NvidiaNimMessage = {
  role: "system" | "user" | "assistant" | "tool";
  content?: string;
  tool_call_id?: string;
  tool_calls?: Array<{
    id?: string;
    type?: string;
    function?: {
      name?: string;
      arguments?: string;
    };
  }>;
};

export type NvidiaNimResult = {
  answer: string;
  raw: unknown;
  model: string;
  toolCalls?: Array<{
    id?: string;
    type?: string;
    function?: {
      name?: string;
      arguments?: string;
    };
  }>;
};

const DEFAULT_NIM_URL = "http://127.0.0.1:8000/v1/chat/completions";
const DEFAULT_NIM_MODEL = "stepfun-ai/Step-3.7-Flash";

export function isNvidiaNimEnabled() {
  const raw = String(process.env.NVIDIA_NIM_ENABLED || "").trim().toLowerCase();
  return raw === "1" || raw === "true" || raw === "yes" || raw === "on" || Boolean(process.env.NVIDIA_NIM_BASE_URL);
}

function nimUrl() {
  const base = process.env.NVIDIA_NIM_BASE_URL || DEFAULT_NIM_URL;
  if (base.endsWith("/chat/completions")) return base;
  return `${base.replace(/\/$/, "")}/v1/chat/completions`;
}

function buildHeaders() {
  const headers: Record<string, string> = {
    Accept: "application/json",
    "Content-Type": "application/json"
  };
  const apiKey = process.env.NVIDIA_NIM_API_KEY;
  if (apiKey) headers.Authorization = `Bearer ${apiKey}`;
  return headers;
}

export async function askNvidiaNim(
  userInput: string,
  conversationMessages: Array<NvidiaNimMessage> = [],
  systemPrompt = "You are Esoko AI, a helpful, honest assistant. Answer directly, avoid fake citations, and say when you are unsure.",
  retrievalContext = "",
  timeoutMs = 30000,
  debugSnapshot?: Record<string, unknown>,
  tools?: Array<Record<string, unknown>>,
  overrideMessages?: Array<NvidiaNimMessage>
): Promise<NvidiaNimResult | null> {
  const maxAttempts = Number(process.env.NVIDIA_NIM_MAX_ATTEMPTS || "3");
  const endpoint = nimUrl();
  const model = process.env.NVIDIA_NIM_MODEL || DEFAULT_NIM_MODEL;
  if (debugSnapshot) {
    debugSnapshot.attempted = true;
    debugSnapshot.enabled = isNvidiaNimEnabled();
    debugSnapshot.endpoint = endpoint;
    debugSnapshot.model = model;
    debugSnapshot.startedAt = new Date().toISOString();
  }

  if (!isNvidiaNimEnabled()) {
    if (debugSnapshot) {
      debugSnapshot.error = { code: "disabled", message: "NVIDIA_NIM_ENABLED is not enabled." };
    }
    return null;
  }

  const messages = overrideMessages?.length
    ? overrideMessages
    : [
        { role: "system", content: systemPrompt },
        ...conversationMessages,
        { role: "system", content: retrievalContext },
        { role: "user", content: userInput }
      ];

  for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), timeoutMs);

    try {
      const response = await fetch(endpoint, {
        method: "POST",
        headers: buildHeaders(),
        signal: controller.signal,
        body: JSON.stringify({
          model,
          messages,
          max_tokens: Number(process.env.NVIDIA_NIM_MAX_TOKENS || "512"),
          temperature: Number(process.env.NVIDIA_NIM_TEMPERATURE || "0.2"),
          top_p: Number(process.env.NVIDIA_NIM_TOP_P || "0.9"),
          ...(tools?.length ? { tools, tool_choice: "auto" } : {})
        })
      });

      if (debugSnapshot) {
        debugSnapshot.status = response.status;
        debugSnapshot.statusText = response.statusText;
      }

      if (!response.ok) {
        const bodyText = await response.text().catch(() => "");
        const transient = response.status >= 500 || response.status === 429;
        console.warn(`[NIM] HTTP ${response.status} ${response.statusText} (attempt ${attempt}/${maxAttempts})`, bodyText.slice(0, 300));
        if (debugSnapshot) {
          debugSnapshot.error = { code: "http_error", status: response.status, statusText: response.statusText, body: bodyText.slice(0, 300), attempt };
        }
        if (transient && attempt < maxAttempts) {
          await new Promise(resolve => setTimeout(resolve, 800 * attempt));
          continue;
        }
        return null;
      }
      const parsed = await response.json();
      const content = parsed?.choices?.[0]?.message?.content;
      const toolCalls = parsed?.choices?.[0]?.message?.tool_calls;
      const answer = Array.isArray(content)
        ? content.map(part => typeof part === "string" ? part : part?.text || "").join("").trim()
        : String(content || "").trim();

      if (!answer && !Array.isArray(toolCalls)) {
        console.warn(`[NIM] Empty response on attempt ${attempt}/${maxAttempts}. Raw:`, JSON.stringify(parsed).slice(0, 200));
        if (debugSnapshot) {
          debugSnapshot.error = { code: "empty_response", message: "NVIDIA NIM returned no usable content.", raw: JSON.stringify(parsed).slice(0, 200), attempt };
        }
        if (attempt < maxAttempts) {
          await new Promise(resolve => setTimeout(resolve, 800 * attempt));
          continue;
        }
        return null;
      }

      if (debugSnapshot) {
        debugSnapshot.served = true;
        debugSnapshot.raw = parsed;
        debugSnapshot.attempts = attempt;
      }
      return {
        answer,
        raw: parsed,
        model,
        toolCalls: Array.isArray(toolCalls)
          ? toolCalls.map((item: any) => ({
              id: item?.id,
              type: item?.type,
              function: {
                name: item?.function?.name,
                arguments: item?.function?.arguments
              }
            }))
          : []
      };
    } catch (error) {
      const msg = error instanceof Error ? error.message : String(error);
      console.warn(`[NIM] Fetch failed (attempt ${attempt}/${maxAttempts}):`, msg);
      if (debugSnapshot) {
        debugSnapshot.error = { code: "fetch_failed", message: msg, attempt };
      }
      if (attempt < maxAttempts) {
        await new Promise(resolve => setTimeout(resolve, 800 * attempt));
        continue;
      }
      return null;
    } finally {
      clearTimeout(timeout);
    }
  }

  return null;
}
