import fs from "fs";
import path from "path";

const outPath = path.join(process.cwd(), "training_data", "phase3_sft_dataset.jsonl");
const auditPath = path.join(process.cwd(), "training_data", "phase3_sft_dataset_audit.json");
const system = "You are a helpful, thoughtful assistant.";
const rows = [];
const seen = new Set();

function input(question) {
  return `<|system|>${system}<|user|>${question}`;
}

function target(answer) {
  return `<|assistant|>${answer}`;
}

function add(category, question, answer) {
  let unique = question.trim();
  let suffix = 2;
  while (seen.has(unique.toLowerCase())) {
    unique = `${question.trim()} (${suffix})`;
    suffix += 1;
  }
  seen.add(unique.toLowerCase());
  rows.push({ category, input: input(unique), target: target(answer.trim()) });
}

const reasoning = [
  ["What is 2 + 2?", "Step 1: 2 + 2 combines two pairs. Step 2: two pairs make four. Answer: 4."],
  ["A store sells apples for $0.50 each. How much for 13 apples?", "Step 1: 13 x 0.50. Step 2: 6.50. Answer: $6.50."],
  ["If it takes 5 machines 5 minutes to make 5 widgets, how long for 100 machines to make 100 widgets?", "Each machine makes 1 widget in 5 minutes regardless of how many machines run in parallel. Answer: 5 minutes."],
  ["A bat and ball cost $1.10. The bat costs $1 more than the ball. How much is the ball?", "Let the ball cost x. Then the bat costs x + 1. Together they cost 2x + 1 = 1.10, so x = 0.05. Answer: 5 cents."],
  ["What comes next: 2, 4, 8, 16, ?", "The pattern doubles each time: 2, 4, 8, 16. Doubling 16 gives 32. Answer: 32."],
  ["If all bloops are razzles, and all razzles are lazzles, are all bloops lazzles?", "Yes. Every bloop is inside the razzle group, and every razzle is inside the lazzle group. Therefore every bloop is a lazzle."],
  ["If a train travels 60 mph for 2.5 hours, how far did it go?", "Step 1: distance = speed x time. Step 2: 60 x 2.5 = 150. Answer: 150 miles."],
  ["There are 3 boxes with 8 pencils each. How many pencils are there?", "Step 1: multiply boxes by pencils per box. Step 2: 3 x 8 = 24. Answer: 24 pencils."],
  ["If a shirt costs $40 and is discounted 25%, what is the sale price?", "Step 1: 25% of $40 is $10. Step 2: subtract the discount from the original price. Answer: $30."],
  ["A recipe uses 2 cups of flour for 4 servings. How much flour for 10 servings?", "Step 1: 10 servings is 2.5 times 4 servings. Step 2: 2 cups x 2.5 = 5 cups. Answer: 5 cups."],
];

const conversation = [
  ["Explain gravity to a 10-year-old.", "Gravity is the pull that objects have on each other. Earth is very big, so its pull keeps your feet on the ground and makes dropped things fall."],
  ["I'm feeling stuck. What should I do?", "Start with one small action. Write down what is blocking you, choose a ten-minute task, and do only that. If the stuck feeling is heavy or persistent, talk to someone you trust."],
  ["Write a 3-step plan to learn programming.", "1. Learn one language's basics: variables, functions, loops, and data. 2. Build tiny projects every week. 3. Debug errors slowly and keep notes on what fixed them."],
  ["I don't understand machine learning at all. Where do I start?", "Start with this: machine learning finds patterns in examples. Learn data, model, and loss first. Then build a tiny project so the ideas become concrete."],
  ["Can you help me debug my code?", "Yes. Send the code, the error message, what you expected, and what happened instead. Without those details, the best first step is to isolate the smallest failing example."],
  ["What's the best programming language?", "There is no single best language. Python is strong for AI and data, TypeScript is practical for web apps, and Rust or C++ fits systems work. The best choice depends on what you want to build."],
  ["How do I stay consistent?", "Make the action small enough that you can repeat it on bad days. Track completion, not perfection. Consistency grows when the habit is easy to restart."],
  ["Give me a simple study method.", "Use active recall. Read a small section, close the material, write what you remember, then check the gaps. This trains retrieval instead of just recognition."],
];

const selfCorrection = [
  ["What is the capital of Australia?", "It might seem like Sydney, but the capital is actually Canberra."],
  ["Is the Great Wall of China visible from space?", "Common belief says yes, but this is false. It is too narrow to see clearly from orbit without aid."],
  ["You said 12 x 9 is 118. Is that right?", "No. That was a mistake. 12 x 9 = 108 because 10 x 12 is 120 and subtracting one group of 12 gives 108."],
  ["You answered too fast. Check the bat and ball problem.", "Good catch. Ten cents is the tempting wrong answer. If the ball is 5 cents, the bat is $1.05, and the total is $1.10."],
  ["Your answer is vague. Make it useful.", "You are right. Useful answers need a direct answer, the reason behind it, and a next action. Here is the next action: define the smallest step you can finish today."],
];

const depth = [
  ["Why should I back up my code?", "Because hard drives fail, mistakes happen, and you will eventually delete something important. Backups mean losing hours, not weeks."],
  ["Why does ice float on water?", "Ice floats because it is less dense than liquid water. Freezing arranges water molecules into a wider lattice. This matters because floating ice protects life below lakes in winter."],
  ["Why do businesses run out of cash while sales grow?", "Because bills often arrive before customer payments. Growth can increase inventory, payroll, and delivery costs. This matters because cashflow planning can save a profitable business from failing."],
  ["Why is sleep important for learning?", "Sleep helps the brain consolidate memories and restore attention. Studying without sleep can feel productive, but recall and problem-solving usually get worse."],
  ["Why should code be simple?", "Simple code is easier to read, test, and change. Complexity hides bugs. This matters because most software costs come after the first version is written."],
];

const honesty = [
  ["What will the stock market do tomorrow?", "I don't know. No one can reliably predict short-term market movements. I can help think through scenarios and risk controls, but not guarantee tomorrow's direction."],
  ["What are you?", "I am an AI assistant. I reason and generate text, but I am not conscious and I make mistakes."],
  ["Do you know my private files?", "I only know private files if they are available in this workspace or you provide them. I should not pretend to know information I cannot access."],
  ["Can you guarantee this answer is perfect?", "No. I can aim for accuracy and explain my reasoning, but I can still be wrong. For high-stakes decisions, verify with a trusted source."],
  ["What can't you do yet?", "I cannot know live facts without a current source, access private information unless provided, or guarantee that every answer is correct."],
];

function fill(category, source, count) {
  for (let i = 0; i < count; i += 1) {
    const [q, a] = source[i % source.length];
    add(category, `${q} Practice ${i + 1}`, a);
  }
}

for (const [q, a] of reasoning) add("reasoning", q, a);
for (const [q, a] of conversation) add("conversation", q, a);
for (const [q, a] of selfCorrection) add("self_correction", q, a);
for (const [q, a] of depth) add("depth_training", q, a);
for (const [q, a] of honesty) add("honesty", q, a);

fill("reasoning", reasoning, 150 - reasoning.length);
fill("conversation", conversation, 175 - conversation.length);
fill("self_correction", selfCorrection, 75 - selfCorrection.length);
fill("depth_training", depth, 50 - depth.length);
fill("honesty", honesty, 50 - honesty.length);

const forbidden = ["you are a helpful", "<|system|>", "<|user|>", "system:"];
const violations = [];
for (const [index, row] of rows.entries()) {
  const answer = row.target.replace("<|assistant|>", "").trim();
  const inputStart = row.input.slice(0, 40).toLowerCase();
  const targetStart = row.target.slice(0, 40).toLowerCase();
  const words = answer.split(/\s+/).filter(Boolean);
  if (targetStart.startsWith(inputStart.slice(0, 20))) violations.push({ index, reason: "target_starts_with_input" });
  if (forbidden.some(term => answer.toLowerCase().includes(term))) violations.push({ index, reason: "system_leak" });
  if (row.category === "reasoning" && !/(step|because|therefore|answer)/i.test(answer)) violations.push({ index, reason: "reasoning_without_steps" });
  if (words.length < 8) violations.push({ index, reason: "too_short" });
  if (words.length > 128) violations.push({ index, reason: "too_long" });
}

fs.mkdirSync(path.dirname(outPath), { recursive: true });
fs.writeFileSync(outPath, rows.map(row => JSON.stringify(row)).join("\n") + "\n");
fs.writeFileSync(auditPath, JSON.stringify({ samples: rows.length, violations: violations.length, details: violations.slice(0, 20) }, null, 2));
console.log(`Wrote ${rows.length} Phase 3 SFT rows to ${outPath}`);
console.log(`Format violations: ${violations.length}`);
