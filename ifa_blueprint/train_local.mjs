import fs from "fs";

const datasetPaths = [
  new URL("./synthetic_financial_cot.jsonl", import.meta.url),
  new URL("../training_data/ifa_instruction_dataset.jsonl", import.meta.url),
  new URL("../data/processed/ifa_quant_train.jsonl", import.meta.url),
  new URL("../data/processed/ifa_persona.jsonl", import.meta.url),
  new URL("../data/processed/ifa_persona_extended.jsonl", import.meta.url),
  new URL("../ifa_brain/quant_rules.jsonl", import.meta.url)
];
const modelPath = new URL("./ifa_tiny_brain.json", import.meta.url);

function tokenize(text) {
  return text.toLowerCase().match(/[a-z0-9$.,:%-]+|[^\sA-Za-z0-9]/g) ?? [];
}

function weightedChoice(weightMap) {
  const entries = Object.entries(weightMap);
  const total = entries.reduce((sum, [, weight]) => sum + weight, 0);
  let pick = Math.floor(Math.random() * total) + 1;

  for (const [word, weight] of entries) {
    pick -= weight;
    if (pick <= 0) return word;
  }

  return entries[0]?.[0] ?? "";
}

function train(rows) {
  const starts = {};
  const transitions = {};

  for (const row of rows) {
    const words = tokenize(row);
    if (words.length === 0) continue;

    starts[words[0]] = (starts[words[0]] ?? 0) + 1;

    for (let index = 0; index < words.length - 1; index += 1) {
      const current = words[index];
      const next = words[index + 1];
      transitions[current] ??= {};
      transitions[current][next] = (transitions[current][next] ?? 0) + 1;
    }
  }

  return {
    type: "ifa_tiny_bigram_brain",
    description: "Educational from-zero local language model trained only on IFA JSONL examples.",
    starts,
    transitions
  };
}

function sample(model, maxWords = 70) {
  let word = weightedChoice(model.starts);
  const output = [word];

  for (let index = 1; index < maxWords; index += 1) {
    const choices = model.transitions[word];
    if (!choices) break;
    word = weightedChoice(choices);
    output.push(word);
  }

  return output.join(" ");
}

const rows = datasetPaths.flatMap(datasetPath => {
  if (!fs.existsSync(datasetPath)) return [];
  return fs.readFileSync(datasetPath, "utf-8")
    .split(/\r?\n/)
    .filter(Boolean)
    .map(line => {
      const parsed = JSON.parse(line);
      if (parsed.text) return parsed.text;
      if (parsed.messages) return parsed.messages.map(message => message.content).join(" ");
      return `${parsed.instruction ?? ""} ${parsed.response ?? ""}`;
    });
});

if (rows.length === 0) {
  throw new Error("No local training data found. Add examples in the app or run npm run dataset:export.");
}

const model = train(rows);
fs.writeFileSync(modelPath, `${JSON.stringify(model, null, 2)}\n`);

console.log(`Trained local IFA tiny brain on ${rows.length} examples.`);
console.log(`Saved model to ${modelPath.pathname}`);
console.log("Sample output:");
console.log(sample(model));
