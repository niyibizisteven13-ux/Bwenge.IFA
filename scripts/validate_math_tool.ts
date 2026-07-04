import { parseMathQuestion } from "../src/utils/mathParser";

type Probe = {
  category: string;
  prompt: string;
  expected: string[];
};

const probes: Probe[] = [
  {
    category: "arithmetic",
    prompt: "What is 236 times 18?",
    expected: ["4248"]
  },
  {
    category: "algebra",
    prompt: "Solve for m: 9m + 12 = 75",
    expected: ["m = 7"]
  },
  {
    category: "geometry",
    prompt: "Find the area of a triangle with base 18 and height 11.",
    expected: ["99"]
  },
  {
    category: "trigonometry",
    prompt: "What is sin of 60 degrees?",
    expected: ["0.866"]
  },
  {
    category: "statistics",
    prompt: "Find the mean of 6, 10, 14, 18.",
    expected: ["mean = 12"]
  },
  {
    category: "probability",
    prompt: "A bag has 4 red and 6 blue balls. What is the probability of blue?",
    expected: ["6/10", "60"]
  },
  {
    category: "finance",
    prompt: "Find simple interest on 20000 RWF at 5% for 4 years.",
    expected: ["4000"]
  },
  {
    category: "logic",
    prompt: "All birds are animals. All robins are birds. Are all robins animals?",
    expected: ["yes", "robins", "animals"]
  }
];

let failures = 0;

for (const probe of probes) {
  const answer = parseMathQuestion(probe.prompt);
  const normalized = (answer || "").toLowerCase();
  const passed = Boolean(answer) && probe.expected.every(token => normalized.includes(token.toLowerCase()));

  if (!passed) failures += 1;

  console.log(`[${passed ? "PASS" : "FAIL"}] ${probe.category}: ${probe.prompt}`);
  console.log(answer || "No deterministic answer.");
  console.log("");
}

if (failures) {
  console.error(`Math tool validation failed: ${failures}/${probes.length} probes failed.`);
  process.exit(1);
}

console.log(`Math tool validation passed: ${probes.length}/${probes.length} probes.`);
