import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const files = [
  path.join(root, "training_data", "ifa_instruction_dataset.jsonl"),
  path.join(root, "data", "processed", "ifa_quant_train.jsonl"),
  path.join(root, "data", "processed", "ifa_persona.jsonl"),
  path.join(root, "data", "processed", "ifa_persona_extended.jsonl"),
  path.join(root, "training_data", "ifa_business_vault.jsonl")
];

function readRows(filePath) {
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

const rows = files.flatMap(readRows);
const text = rows.map(row => JSON.stringify(row)).join("\n").toLowerCase();

const domains = {
  Risk: ["risk", "1-2%", "position size", "stop-loss"],
  Compliance: ["compliance", "licensed", "legal", "guarantee", "privacy"],
  Technical: ["ema", "sma", "rsi", "golden cross"],
  "Market 2026": ["may 2026", "btc", "eth", "aapl", "72,000"],
  Business: ["business", "customer", "revenue", "cashflow"],
  Persona: ["hello", "thanks", "stressed", "worried", "friendly", "coffee"]
};

console.log("IFA Training Quality Studio");
console.log("=".repeat(32));
console.log(`Total loaded rows: ${rows.length}`);
console.log("");

for (const [domain, keywords] of Object.entries(domains)) {
  const count = keywords.reduce((sum, keyword) => sum + (text.match(new RegExp(keyword.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "g")) ?? []).length, 0);
  console.log(`${domain.padEnd(14)} ${String(count).padStart(4)} ${"#".repeat(Math.min(count, 40))}`);
}

console.log("");
console.log("Use the browser Training Lab for scoring and correction capture.");
