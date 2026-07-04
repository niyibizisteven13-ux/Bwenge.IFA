export type NeuralQualityResult = {
  ok: boolean;
  cleaned: string;
  issues: string[];
  score: number;
};

function normalizeWords(text: string) {
  return text.toLowerCase().match(/[a-zA-ZÀ-ÖØ-öø-ÿ0-9']+/g) ?? [];
}

function repeatedWordRatio(words: string[]) {
  if (!words.length) return 0;
  const counts = new Map<string, number>();
  for (const word of words) counts.set(word, (counts.get(word) ?? 0) + 1);
  return Math.max(...counts.values()) / words.length;
}

function hasKinyarwandaSignal(input: string) {
  return /\b(ni iki|nigute|nakwiga|mfite|nkore|amazi|urakoze|ndashaka|buri munsi|icyongereza|ubucuruzi|amafaranga)\b/i.test(input);
}

function hasEnglishSignal(input: string) {
  return /\b(what|why|how|explain|help|should|difference|correct|write|learn|start)\b/i.test(input);
}

function hasKinyarwandaAnswerSignal(output: string) {
  return /\b(ni|kuko|uburyo|watangira|buri|amazi|ubuzima|amafaranga|kwiga|icyongereza|ikibazo|abantu)\b/i.test(output);
}

function kinyarwandaKnownWordRatio(output: string) {
  const known = new Set([
    "ni", "iki", "kuko", "uburyo", "watangira", "buri", "munsi", "amazi", "ubuzima",
    "amafaranga", "kwiga", "icyongereza", "ikibazo", "abantu", "mfite", "nkore",
    "tangira", "buhoro", "ubwoba", "amakuru", "interuro", "amagambo", "ukoreshwa",
    "gute", "nubwo", "amakosa", "andik", "ndashaka", "urakoze", "bishobora"
  ]);
  const words = normalizeWords(output).filter(word => word.length >= 3);
  if (!words.length) return 0;
  return words.filter(word => known.has(word)).length / words.length;
}

function hasEnglishAnswerSignal(output: string) {
  // broaden expected English answer signals to avoid false positives for valid English replies
  return /\b(the|is|are|because|means|start|you|it|this|that|should|can|and|or|of|in|on|for|with|by|from|i|we|they|he|she|it|this|that)\b/i.test(output);
}

function cleanNeuralOutput(output: string) {
  return output
    .replace(/<\|im_(?:start|end)\|>/g, " ")
    .replace(/<\|(?:system|user|assistant|pad)\|>/g, " ")
    .replace(/\[\d+\]/g, "")
    .replace(/(.)\1{4,}/g, "$1$1")
    .replace(/\s+/g, " ")
    .trim();
}

export function assessNeuralResponse(input: string, output: string): NeuralQualityResult {
  const issues: string[] = [];
  const cleaned = cleanNeuralOutput(output);
  const lower = cleaned.toLowerCase();
  const words = normalizeWords(cleaned);
  const inputWords = normalizeWords(input).filter(word => word.length >= 4);
  const alphaRatio = cleaned.length ? (cleaned.match(/[a-zA-ZÀ-ÖØ-öø-ÿ0-9\s.,;:!?'"()$%/-]/g)?.length ?? 0) / cleaned.length : 0;
  const longWords = words.filter(word => word.length >= 4);
  const vowelWordRatio = longWords.length
    ? longWords.filter(word => /[aeiou]/i.test(word) && !/[bcdfghjklmnpqrstvwxyz]{5,}/i.test(word)).length / longWords.length
    : 0;
  const inputOverlap = inputWords.length
    ? inputWords.filter(word => lower.includes(word)).length / inputWords.length
    : 0;
  const isBriefCasualReply = /\b(hey|hi|hello|thanks|thank you|what's up|i'm here|glad to help|happy to help|nice to meet you|how can i help)\b/i.test(cleaned)
    || /\b(hey|hi|hello|thanks|thank you|what's up)\b/i.test(input);

  if (words.length < 8 && !isBriefCasualReply) issues.push("too_short");
  if (alphaRatio < 0.75) issues.push("low_text_ratio");
  if (/ï¿½|\ufffd|return to IFA risk discipline|retrieved context|cleaned results|synthesized signals|local memory|topic being asked|best explained by its definition/i.test(output)) {
    issues.push("template_or_encoding_leak");
  }
  if (/<\|system\|>|<\|user\|>|you are a helpful|system:/i.test(output)) issues.push("role_leak");
  if (/\[\d+\]/.test(output)) issues.push("fake_citation");
  if (repeatedWordRatio(words) > 0.32) issues.push("repetition");
  if (longWords.length >= 4 && vowelWordRatio < 0.55) issues.push("gibberish");
  if (inputWords.length >= 2 && lower.startsWith(inputWords.slice(0, 2).join(" "))) issues.push("echo_start");
  if (inputWords.length >= 3 && inputOverlap > 0.75 && words.length < inputWords.length + 8) issues.push("mostly_echo");
  if (hasKinyarwandaSignal(input) && !hasKinyarwandaAnswerSignal(cleaned)) issues.push("language_mismatch");
  if (hasKinyarwandaSignal(input) && kinyarwandaKnownWordRatio(cleaned) < 0.18) issues.push("kinyarwanda_gibberish");
  if (hasEnglishSignal(input) && !hasEnglishAnswerSignal(cleaned)) issues.push("language_mismatch");

  const score = Math.max(0, Number((1 - issues.length * 0.16).toFixed(2)));
  return {
    ok: issues.length === 0,
    cleaned,
    issues,
    score
  };
}
