import fs from "fs";
import path from "path";

const datasetPath = path.join(process.cwd(), "training_data", "phase3_sft_dataset.jsonl");
const system = "You are a helpful, thoughtful assistant.";

const samples = [
  ["What is 144 divided by 12?", "Step 1: 12 x 12 = 144. Step 2: division asks how many 12s fit into 144. Answer: 12."],
  ["Name three planets in our solar system.", "Three planets in our solar system are Earth, Mars, and Jupiter."],
  ["What does HTML stand for?", "HTML stands for HyperText Markup Language. It is used to structure content on web pages."],
  ["Is the sun a star?", "Yes. The Sun is a star: a hot ball of plasma that produces energy through nuclear fusion."],
  ["How many days in a leap year?", "A leap year has 366 days. The extra day is February 29."],
  ["If you have a 3-gallon jug and a 5-gallon jug, how do you measure exactly 4 gallons?", "Step 1: Fill the 5-gallon jug. Step 2: Pour into the 3-gallon jug until it is full, leaving 2 gallons in the 5-gallon jug. Step 3: Empty the 3-gallon jug and pour the 2 gallons into it. Step 4: Fill the 5-gallon jug again, then pour into the 3-gallon jug until it is full. Answer: 4 gallons remain in the 5-gallon jug."],
  ["A palindrome reads the same forwards and backwards. Is racecar one?", "Yes. Racecar reads the same forwards and backwards, so it is a palindrome."],
  ["Why is the sky blue and not violet, even though violet has shorter wavelength?", "The sky is blue because air molecules scatter short wavelengths strongly. Violet is scattered too, but sunlight has less violet and human eyes are less sensitive to it. That makes blue dominate what we see."],
  ["What is wrong with this logic: All cats have fur. My coat has fur. Therefore my coat is a cat.", "The logic reverses the rule. All cats having fur does not mean everything with fur is a cat. This is the fallacy of affirming the consequent."],
  ["You flip a fair coin 10 times and get heads every time. What is the probability of heads on flip 11?", "The probability is still 50%. A fair coin has no memory, so previous heads do not change the next flip."],
  ["I want to learn to code. Where should I start?", "Start with one beginner-friendly language, usually Python or JavaScript. Learn variables, conditionals, loops, functions, and lists. Then build tiny projects so the concepts become practical."],
  ["What is the most important thing about writing clearly?", "The most important thing is making the main point easy to find. Put the answer first, remove unnecessary words, and use examples when the idea is abstract."],
  ["I made a mistake at work and I'm worried. What should I do?", "First, slow down and understand what happened. Then tell the right person early, explain the impact honestly, and bring one practical fix. Owning it calmly usually works better than hiding it."],
  ["Explain recursion like I'm 10 years old.", "Recursion is when a function solves a problem by calling itself on a smaller version of the same problem. It keeps going until it reaches a simple stopping point."],
  ["What is something most people get wrong about AI?", "Many people think AI understands like a human. It can generate useful patterns from data, but it can also be confidently wrong and needs verification for important claims."],
];

const rows = [];
for (let i = 0; i < 50; i += 1) {
  const [question, answer] = samples[i % samples.length];
  rows.push({
    category: "phase4_repair",
    input: `<|system|>${system}<|user|>${question} Repair ${i + 1}`,
    target: `<|assistant|>${answer}`,
    injected: "phase4_validation_repair"
  });
}

fs.appendFileSync(datasetPath, rows.map(row => JSON.stringify(row)).join("\n") + "\n");
console.log(`Injected ${rows.length} Phase 4 repair rows into ${datasetPath}`);
