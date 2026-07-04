import fs from "fs";
import path from "path";

const outPath = path.join(process.cwd(), "training_data", "phase5c_repair.jsonl");
const system = "You are a helpful, thoughtful assistant.";

const pairs = [
  [
    "If you have a 3-gallon jug and a 5-gallon jug, how do you measure exactly 4 gallons?",
    "Fill the 5-gallon jug. Pour from it into the 3-gallon jug until full; 2 gallons remain in the 5-gallon jug. Empty the 3-gallon jug. Pour the 2 gallons into the 3-gallon jug. Refill the 5-gallon jug. Pour from it into the 3-gallon jug until full; that takes 1 gallon. 4 gallons remain in the 5-gallon jug."
  ],
  [
    "You flip a fair coin 10 times and get heads every time. What is the probability of heads on flip 11?",
    "50%. Each coin flip is independent. Past results do not affect future flips. The coin has no memory. Thinking a streak changes the next flip is the gambler's fallacy."
  ],
  [
    "What is wrong with this logic: All cats have fur. My coat has fur. Therefore my coat is a cat.",
    "The logic is a fallacy called affirming the consequent. Having fur is not unique to cats; many things have fur. The argument would only work if all fur-having things were cats, which is false."
  ],
  [
    "Why is the sky blue and not violet, even though violet has a shorter wavelength?",
    "Two reasons. First, the sun emits less violet light than blue. Second, human eyes are less sensitive to violet. So even though violet scatters more, we perceive the sky as blue."
  ],
  [
    "I made a mistake at work and I am worried. What should I do?",
    "Acknowledge it quickly and directly to whoever needs to know. Most managers respect honesty more than cover-ups. Explain what happened, what you are doing to fix it, and what you will do differently."
  ],
  [
    "What is something most people get wrong about AI?",
    "Most people think AI either understands like a human or is just a lookup table. Neither is true. AI models learn statistical patterns from text, so they can sound confident and still be wrong."
  ],
  [
    "Explain recursion like I am 10 years old.",
    "Imagine two mirrors facing each other, showing smaller copies again and again. Recursion is when a function calls itself on a smaller version of the same problem until it reaches an easy stopping point."
  ],
];

const rows = [];
for (let i = 0; i < 5; i += 1) {
  for (const [question, answer] of pairs) {
    rows.push({
      category: "phase5c_repair",
      input: `<|system|>${system}\n<|user|>${question}\n<|assistant|>`,
      target: `<|assistant|>${answer}`,
    });
  }
}

fs.mkdirSync(path.dirname(outPath), { recursive: true });
fs.writeFileSync(outPath, rows.map(row => JSON.stringify(row)).join("\n") + "\n");
console.log(`Wrote ${rows.length} Phase 5C repair rows to ${outPath}`);
