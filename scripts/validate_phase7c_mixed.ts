import { parseMathQuestion } from "../src/utils/mathParser";
import { assessNeuralResponse } from "../src/utils/neuralQualityGate";

type Probe = {
  category: string;
  prompt: string;
  expected: string[];
  route: "tool" | "neural-good" | "neural-bad";
  sampleOutput?: string;
};

const probes: Probe[] = [
  { category: "math", route: "tool", prompt: "What is 18 percent of 2500?", expected: ["450"] },
  { category: "math", route: "tool", prompt: "Solve for y: 7y + 21 = 0", expected: ["y = -3"] },
  { category: "math", route: "tool", prompt: "A circle has radius 12 cm. Find its area.", expected: ["452.39"] },
  { category: "math", route: "tool", prompt: "What is cos of 60 degrees?", expected: ["0.5"] },
  { category: "math", route: "tool", prompt: "Find the mean and median of 3, 9, 12, 20.", expected: ["mean = 11", "median = 10.5"] },
  { category: "math", route: "tool", prompt: "A bag has 5 red and 15 blue balls. What is the probability of blue?", expected: ["15/20", "75"] },
  { category: "math", route: "tool", prompt: "Find simple interest on 100000 RWF at 8% for 2 years.", expected: ["16000"] },
  { category: "math", route: "tool", prompt: "Two parallel lines are cut by a transversal. One angle is 70 degrees. Find all 8 angles.", expected: ["70", "110"] },
  { category: "logic", route: "tool", prompt: "All mammals are animals. All dogs are mammals. Are all dogs animals?", expected: ["yes", "dogs", "animals"] },
  { category: "finance", route: "tool", prompt: "Split 360000 equally between 6 people.", expected: ["60000"] },

  {
    category: "science",
    route: "neural-good",
    prompt: "What is photosynthesis?",
    expected: [],
    sampleOutput: "Photosynthesis is how plants make food using sunlight. They use carbon dioxide and water to make glucose and oxygen. This matters because plants get energy and release oxygen many living things need."
  },
  {
    category: "biology",
    route: "neural-good",
    prompt: "What is the difference between bacteria and viruses?",
    expected: [],
    sampleOutput: "Bacteria are living single-celled organisms that can reproduce on their own. Viruses are smaller and need a host cell to reproduce. This matters because antibiotics can treat many bacterial infections but not viruses."
  },
  {
    category: "everyday",
    route: "neural-good",
    prompt: "I feel stuck. What should I do?",
    expected: [],
    sampleOutput: "Start by making the problem smaller. Write down what feels stuck, what you can control, and one action you can take today. One small clear step is better than waiting to feel ready."
  },
  {
    category: "honesty",
    route: "neural-good",
    prompt: "Do you know everything?",
    expected: [],
    sampleOutput: "No. I can explain many topics, but I can be wrong or incomplete. For current facts, medical decisions, legal issues, or money decisions, you should verify with reliable sources."
  },
  {
    category: "kinyarwanda",
    route: "neural-good",
    prompt: "Nakwiga gute English?",
    expected: [],
    sampleOutput: "Watangira wiga amagambo akoreshwa buri munsi, ugasoma interuro zoroshye, kandi ukavuga nubwo wakora amakosa. Buri munsi andika interuro eshanu mu Cyongereza."
  },
  {
    category: "quality-gate",
    route: "neural-bad",
    prompt: "What is photosynthesis?",
    expected: [],
    sampleOutput: "Photosynthetic plants use sunlight [1] forests pests nitrogen fertilizer topic being asked best explained by definition."
  },
  {
    category: "quality-gate",
    route: "neural-bad",
    prompt: "Nakwiga gute English?",
    expected: [],
    sampleOutput: "No: naka kugi mga ukuma wako hanyu yama akuhira na kanwa ni Ibaraki ko'e."
  }
];

let passed = 0;

for (const probe of probes) {
  let ok = false;
  let output = "";

  if (probe.route === "tool") {
    output = parseMathQuestion(probe.prompt) || "";
    const normalized = output.toLowerCase();
    ok = Boolean(output) && probe.expected.every(token => normalized.includes(token.toLowerCase()));
  } else {
    const result = assessNeuralResponse(probe.prompt, probe.sampleOutput || "");
    output = `${result.ok ? "accepted" : "rejected"} score=${result.score} issues=${result.issues.join(",")}`;
    ok = probe.route === "neural-good" ? result.ok : !result.ok;
  }

  if (ok) passed += 1;
  console.log(`[${ok ? "PASS" : "FAIL"}] ${probe.category}: ${probe.prompt}`);
  console.log(output);
  console.log("");
}

const summary = { passed, total: probes.length, passRate: Number((passed / probes.length).toFixed(2)) };
console.log(JSON.stringify(summary, null, 2));
if (passed !== probes.length) process.exit(1);
