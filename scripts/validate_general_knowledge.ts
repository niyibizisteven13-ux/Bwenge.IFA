import { answerGeneralKnowledge } from "../src/utils/generalKnowledge";

const probes = [
  ["What is photosynthesis?", ["sunlight", "carbon dioxide", "oxygen"]],
  ["What is the difference between bacteria and viruses?", ["bacteria", "viruses", "host"]],
  ["I feel stuck. What should I do?", ["smaller", "control", "next step"]],
  ["Do you know everything?", ["no", "wrong", "verify"]],
  ["Nakwiga gute English?", ["Watangira", "amagambo", "Cyongereza"]],
  ["Amazi ni iki?", ["H2O", "buzima"]]
] as const;

let passed = 0;

for (const [prompt, expected] of probes) {
  const result = answerGeneralKnowledge(prompt);
  const response = result?.response || "";
  const normalized = response.toLowerCase();
  const ok = expected.every(token => normalized.includes(token.toLowerCase()));
  if (ok) passed += 1;
  console.log(`[${ok ? "PASS" : "FAIL"}] ${prompt}`);
  console.log(response || "No answer");
  console.log("");
}

console.log(`General knowledge validation: ${passed}/${probes.length}`);
if (passed !== probes.length) process.exit(1);
