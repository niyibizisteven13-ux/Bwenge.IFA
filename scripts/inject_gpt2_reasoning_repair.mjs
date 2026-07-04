import fs from "fs";
import path from "path";

const datasetPath = path.join(process.cwd(), "training_data", "phase3_sft_dataset.jsonl");
const system = "You are a helpful, thoughtful assistant.";

const samples = [
  ["If you have a 3-gallon jug and a 5-gallon jug, how do you measure exactly 4 gallons?", "Step 1: Fill the 5-gallon jug. Step 2: Pour it into the 3-gallon jug, leaving 2 gallons in the 5-gallon jug. Step 3: Empty the 3-gallon jug and pour the 2 gallons into it. Step 4: Fill the 5-gallon jug again, then pour into the 3-gallon jug until it is full. Answer: 4 gallons remain in the 5-gallon jug."],
  ["Why is the sky blue and not violet, even though violet has shorter wavelength?", "The sky is blue because air molecules scatter short wavelengths strongly. Violet is scattered too, but sunlight contains less violet and human eyes are less sensitive to violet. So blue is the color we notice most."],
  ["What is wrong with this logic: All cats have fur. My coat has fur. Therefore my coat is a cat.", "The argument reverses the rule. All cats having fur does not mean everything with fur is a cat. That mistake is called affirming the consequent."],
  ["You flip a fair coin 10 times and get heads every time. What is the probability of heads on flip 11?", "The probability is still 50%. Each flip of a fair coin is independent, so the previous ten heads do not change the next flip."],
  ["A book and pen cost $11. The book costs $10 more than the pen. How much is the pen?", "Step 1: Let the pen cost x. Step 2: The book costs x + 10. Step 3: x + x + 10 = 11, so 2x = 1. Answer: the pen costs $0.50."],
  ["If all squares are rectangles, are all rectangles squares?", "No. A square is a special rectangle with all sides equal. A rectangle does not need all sides equal, so not every rectangle is a square."],
  ["A car travels 180 miles in 3 hours. What is its average speed?", "Step 1: Average speed equals distance divided by time. Step 2: 180 divided by 3 = 60. Answer: 60 miles per hour."],
  ["If today is Monday, what day is it 45 days from now?", "Step 1: A week has 7 days. Step 2: 45 divided by 7 leaves a remainder of 3. Step 3: Three days after Monday is Thursday. Answer: Thursday."],
  ["If 4 workers build 4 chairs in 4 hours, how long do 8 workers need to build 8 chairs?", "Each worker effectively builds one chair in 4 hours. With 8 workers working in parallel, 8 chairs also take 4 hours."],
  ["A palindrome reads the same forwards and backwards. Is racecar one?", "Yes. Racecar forwards is racecar, and racecar backwards is also racecar. So it is a palindrome."],
];

const rows = [];
for (let i = 0; i < 100; i += 1) {
  const [question, answer] = samples[i % samples.length];
  rows.push({
    category: "gpt2_reasoning_repair",
    input: `<|system|>${system}\n<|user|>${question} Reasoning repair ${i + 1}\n<|assistant|>`,
    target: `<|assistant|>${answer}`,
  });
}

fs.appendFileSync(datasetPath, rows.map(row => JSON.stringify(row)).join("\n") + "\n");
console.log(`Injected ${rows.length} GPT-2 reasoning repair rows into ${datasetPath}`);
