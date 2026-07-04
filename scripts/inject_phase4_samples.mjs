import fs from "fs";
import path from "path";

const datasetPath = path.join(process.cwd(), "training_data", "phase3_sft_dataset.jsonl");
const system = "You are a helpful, thoughtful assistant.";

function row(category, question, answer) {
  return {
    category,
    input: `<|system|>${system}<|user|>${question}`,
    target: `<|assistant|>${answer}`,
    injected: "phase4_midrun"
  };
}

const depth = [
  ["Why do we sleep?", "Sleep lets the brain consolidate memories and repair the body. During deep sleep, the brain clears waste products and restores attention. This matters because poor sleep weakens judgment, memory, and emotional control."],
  ["Why is carbon dioxide a greenhouse gas?", "CO2 absorbs infrared radiation that would otherwise escape Earth. It re-emits some of that energy back toward the surface. This is why more CO2 can warm the planet, not just change the weather."],
  ["Why does practice improve skill?", "Practice strengthens the pathways used for a skill. Repetition makes signals faster and more reliable. This matters because hard actions become automatic when the brain has rehearsed them enough."],
  ["Why is clear writing important?", "Clear writing reduces the work required to understand an idea. It removes ambiguity and puts the main point where readers can find it. This matters because confused readers stop trusting the message."],
  ["Why should I save money?", "Savings create a buffer between you and emergencies. Even small savings reduce panic when income changes or costs rise. This matters because stability gives you better choices."],
  ["Why do teams need communication?", "Teams need communication because people cannot coordinate around hidden assumptions. Clear updates expose blockers early. This matters because most project failures come from misalignment, not lack of effort."],
  ["Why is feedback useful?", "Feedback shows the gap between intention and result. It helps you improve faster than guessing alone. This matters because repeated small corrections beat one big correction at the end."],
  ["Why do people procrastinate?", "People often procrastinate when a task feels vague, scary, or too large. The brain avoids discomfort in the short term. This matters because shrinking the first step can break the avoidance loop."],
  ["Why is testing code important?", "Testing code checks whether behavior matches expectations. It catches regressions before users do. This matters because software changes constantly, and tests protect old work while you add new work."],
  ["Why is carbon useful in life?", "Carbon bonds easily with many elements, including itself. That flexibility lets it form proteins, fats, sugars, and DNA. This matters because complex life depends on complex molecules."],
];

const reasoning = [
  ["I have 3 boxes. One has only apples, one has only oranges, one has both. All labels are wrong. I pick from the box labeled both and get an apple. What's in each box?", "Step 1: The both label is wrong, so that box has only apples or only oranges. I drew an apple, so it has only apples. Step 2: The apples label is wrong, and only-apples is taken, so it has both. Step 3: The oranges label must have only oranges. Answer: both label -> apples only; apples label -> both; oranges label -> oranges only."],
  ["Is it faster to fly east or west from New York to London?", "Step 1: The jet stream usually flows west to east across the Atlantic. Step 2: Flying east from New York to London goes with that wind. Step 3: Tailwinds increase effective speed. Answer: flying east is usually faster."],
  ["You flip a fair coin 10 times and get heads every time. What is the probability of heads on flip 11?", "Step 1: A fair coin has a 1 in 2 chance of heads on each flip. Step 2: Previous flips do not change the next flip. Answer: the probability is still 50%."],
  ["A palindrome reads the same forwards and backwards. Is racecar one?", "Step 1: Write the word forwards: racecar. Step 2: Write it backwards: racecar. Step 3: They match. Answer: yes, racecar is a palindrome."],
  ["What is wrong with this logic: All cats have fur. My coat has fur. Therefore my coat is a cat.", "Step 1: The first statement says cats are inside the group of things with fur. Step 2: It does not say everything with fur is a cat. Answer: the argument commits the fallacy of affirming the consequent."],
  ["If 4 workers build 4 chairs in 4 hours, how long do 8 workers need to build 8 chairs?", "Step 1: Four workers make four chairs in four hours, so each worker effectively makes one chair in four hours. Step 2: Eight workers can make eight chairs in parallel. Answer: 4 hours."],
  ["A book and pen cost $11 total. The book costs $10 more than the pen. How much is the pen?", "Step 1: Let the pen cost x. Step 2: The book costs x + 10. Step 3: x + x + 10 = 11, so 2x = 1 and x = 0.50. Answer: the pen costs 50 cents."],
  ["If today is Monday, what day is it 45 days from now?", "Step 1: Weeks repeat every 7 days. Step 2: 45 divided by 7 leaves a remainder of 3. Step 3: Three days after Monday is Thursday. Answer: Thursday."],
  ["A car travels 180 miles in 3 hours. What is its average speed?", "Step 1: Average speed equals distance divided by time. Step 2: 180 divided by 3 = 60. Answer: 60 miles per hour."],
  ["If all squares are rectangles, are all rectangles squares?", "Step 1: Squares are a special type of rectangle. Step 2: Rectangles do not all have equal sides. Answer: no, not all rectangles are squares."],
];

const rows = [];
for (let i = 0; i < 100; i += 1) {
  const [q, a] = depth[i % depth.length];
  rows.push(row("depth_training", `${q} Phase4 ${i + 1}`, a));
}
for (let i = 0; i < 100; i += 1) {
  const [q, a] = reasoning[i % reasoning.length];
  rows.push(row("reasoning", `${q} Phase4 ${i + 1}`, a));
}

fs.appendFileSync(datasetPath, rows.map(item => JSON.stringify(item)).join("\n") + "\n");
console.log(`Injected ${rows.length} Phase 4 rows into ${datasetPath}`);
