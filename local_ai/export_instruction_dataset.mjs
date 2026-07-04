import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const dataPath = path.join(root, "ifa_data.json");
const vaultPath = path.join(root, "training_data", "ifa_business_vault.jsonl");
const quantRulesPath = path.join(root, "ifa_brain", "quant_rules.jsonl");
const quantDatasetPath = path.join(root, "data", "processed", "ifa_quant_train.jsonl");
const personaPath = path.join(root, "data", "processed", "ifa_persona.jsonl");
const personaExtendedPath = path.join(root, "data", "processed", "ifa_persona_extended.jsonl");
const correctionsPath = path.join(root, "data", "raw", "corrections.txt");
const outputPath = path.join(root, "training_data", "ifa_instruction_dataset.jsonl");

const data = fs.existsSync(dataPath)
  ? JSON.parse(fs.readFileSync(dataPath, "utf-8"))
  : {};

function readJsonl(filePath) {
  if (!fs.existsSync(filePath)) return [];
  return fs.readFileSync(filePath, "utf-8")
    .split(/\r?\n/)
    .filter(Boolean)
    .map(line => {
      try {
        return JSON.parse(line);
      } catch {
        return null;
      }
    })
    .filter(Boolean);
}

function vaultToInstruction(row) {
  const messages = Array.isArray(row.messages) ? row.messages : [];
  const user = messages.find(message => message.role === "user")?.content || row.instruction || "";
  const assistant = messages.find(message => message.role === "assistant")?.content || row.response || "";
  return { instruction: user.trim(), response: assistant.trim() };
}

function readCorrections(filePath) {
  if (!fs.existsSync(filePath)) return [];
  const text = fs.readFileSync(filePath, "utf-8");
  const blocks = text.split(/\n(?=Q:\s*)/g);
  return blocks.map(block => {
    const question = block.match(/Q:\s*([\s\S]*?)(?=\nA:\s*)/)?.[1]?.trim();
    const answer = block.match(/A:\s*([\s\S]*)/)?.[1]?.trim();
    return question && answer ? { instruction: question, response: answer } : null;
  }).filter(Boolean);
}

const rows = [
  ...readJsonl(vaultPath).map(vaultToInstruction),
  ...readJsonl(quantRulesPath).map(vaultToInstruction),
  ...readJsonl(quantDatasetPath).map(vaultToInstruction),
  ...readJsonl(personaPath).map(vaultToInstruction),
  ...readJsonl(personaExtendedPath).map(vaultToInstruction),
  ...readCorrections(correctionsPath),
  ...(data.trainingExamples ?? []).map(example => ({
    instruction: `[${example.domain}] ${example.instruction}`,
    response: example.response
  })),
  ...(data.businessIdeas ?? []).map(idea => ({
    instruction: `Create a business development plan for ${idea.title}.`,
    response: [
      `Customer: ${idea.customer}`,
      `Problem: ${idea.problem}`,
      `Solution: ${idea.solution}`,
      `Revenue model: ${idea.revenueModel}`,
      `Validation score: ${idea.score}/100`,
      "Next actions:",
      ...(idea.nextActions ?? []).map(action => `- ${action}`)
    ].join("\n")
  })),
  ...(data.marketResearch ?? []).map(research => ({
    instruction: `Summarize market research for ${research.market} serving ${research.segment}.`,
    response: [
      `Competitors: ${research.competitors || "Not recorded"}`,
      `Price range: ${research.priceRange || "Not recorded"}`,
      `Demand signals: ${research.demandSignals || "Not recorded"}`,
      "Opportunities:",
      ...(research.opportunities ?? []).map(item => `- ${item}`),
      "Risks:",
      ...(research.risks ?? []).map(item => `- ${item}`)
    ].join("\n")
  }))
];

const seen = new Set();
const cleanRows = rows.filter(row => {
  if (!row.instruction || !row.response || row.response.length < 20) return false;
  const key = `${row.instruction.toLowerCase()}::${row.response.toLowerCase()}`;
  if (seen.has(key)) return false;
  seen.add(key);
  return true;
});

fs.mkdirSync(path.dirname(outputPath), { recursive: true });
fs.writeFileSync(outputPath, cleanRows.map(row => JSON.stringify(row)).join("\n") + (cleanRows.length ? "\n" : ""));

console.log(`Exported ${cleanRows.length} high-quality instruction rows to ${path.relative(root, outputPath)}`);
