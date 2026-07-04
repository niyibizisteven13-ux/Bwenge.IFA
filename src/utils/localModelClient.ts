export type LocalModelResult = {
  answer: string;
  raw: unknown;
  endpoint: string;
};

const DEFAULT_COLAB_ENDPOINT = "http://127.0.0.1:5002/generate";

export function isColabModelEnabled() {
  return process.env.COLAB_MODEL_ENABLED === "1" || Boolean(process.env.COLAB_MODEL_URL);
}

export async function askColabModel(prompt: string, timeoutMs = 30000): Promise<LocalModelResult | null> {
  if (!isColabModelEnabled()) return null;

  const endpoint = process.env.COLAB_MODEL_URL || DEFAULT_COLAB_ENDPOINT;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ input: prompt }),
      signal: controller.signal
    });

    if (!response.ok) return null;
    const parsed = await response.json();
    const answer = String(parsed.response || "").trim();
    if (!answer) return null;
    return { answer, raw: parsed, endpoint };
  } catch {
    return null;
  } finally {
    clearTimeout(timeout);
  }
}
