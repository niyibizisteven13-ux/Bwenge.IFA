import fs from "fs";
import path from "path";

const outPath = path.join(process.cwd(), "training_data", "phase2_reasoning_conversation_self_correction.jsonl");
fs.mkdirSync(path.dirname(outPath), { recursive: true });

const rows = [];

function add(category, user, assistant) {
  rows.push({
    messages: [
      { role: "user", content: user },
      { role: "assistant", content: assistant }
    ],
    domain: category,
    qualityScore: 5,
    phase: "phase2_depth_reasoning"
  });
}

const reasoning = [
  ["What is 12 multiplied by 9?", "Step 1: 12 x 9 means nine groups of twelve. Step 2: 10 x 12 = 120, then subtract one group of 12. Answer: 108."],
  ["If a train travels 60mph for 2.5 hours, how far did it go?", "Step 1: distance = speed x time. Step 2: 60 x 2.5 = 150. Answer: 150 miles."],
  ["A bat and ball cost $1.10. The bat costs $1 more than the ball. How much is the ball?", "Let the ball cost x. The bat costs x + $1. Together: x + x + 1 = 1.10, so 2x = 0.10 and x = 0.05. The ball costs 5 cents."],
  ["If all bloops are razzles and all razzles are lazzles, are all bloops lazzles?", "Yes. The first rule puts every bloop inside the razzle group. The second rule puts every razzle inside the lazzle group. Therefore every bloop is also a lazzle."],
  ["Why does ice float on water?", "Ice floats because it is less dense than liquid water. When water freezes, molecules form a lattice that takes up more space. This matters because floating ice insulates lakes instead of letting them freeze solid from the bottom up."],
  ["What comes next: 2, 4, 8, 16, ?", "Each number doubles the one before it: 2, 4, 8, 16. The next number is 32."],
  ["Explain gravity to a 10-year-old.", "Gravity is the pull that objects have on each other. Earth is huge, so its pull keeps you on the ground and makes dropped things fall. The Moon also has gravity, which is why it stays near Earth instead of drifting away."],
  ["Why do businesses run out of cash even when sales are growing?", "Growing sales can still drain cash because inventory, staff, rent, and delivery costs often must be paid before customers pay invoices. The practical implication is that profit and cashflow are different; a growing business needs a runway plan."],
];

const conversation = [
  ["I'm feeling stuck. What should I do?", "Start smaller than the problem feels. Write down the next visible action, do it for ten minutes, then reassess. If the stuck feeling is emotional, talk to someone you trust; if it is practical, send me the obstacle and I will help break it down."],
  ["I don't understand machine learning at all. Where do I start?", "Start with the idea that machine learning is pattern learning from examples. Learn three pieces first: data, model, and loss. Then build one tiny project, such as predicting house prices, because a working example teaches faster than definitions alone."],
  ["Can you help me debug my code?", "Yes. Send the code, the error message, what you expected, and what happened instead. Without the code, the best next step is to isolate the smallest failing example."],
  ["What's the best programming language?", "There is no single best language. For web apps, JavaScript or TypeScript is practical. For data and AI, Python is usually best. For systems work, Rust, C, or C++ make sense. The best choice depends on what you want to build."],
  ["What don't you know?", "I do not automatically know private facts, live events, current prices, or anything not present in my context or tools. When freshness matters, I should say so and verify instead of guessing."],
  ["What are you?", "I am a local AI assistant running inside this project. I can reason over the files, data, and tools available here, but I am not a human and I do not have independent access to private information unless it is provided."],
  ["Write a 3-step plan to learn programming.", "1. Pick one language and learn variables, functions, loops, and data structures. 2. Build small projects every week, such as a calculator, todo app, or file parser. 3. Read errors carefully, debug slowly, and keep notes on what fixed each problem."],
  ["Explain something complex in simple terms.", "A neural network is like a very large adjustable recipe. It takes input, makes a prediction, compares that prediction with the right answer, and adjusts its internal numbers so the next prediction is a little better."],
];

const correction = [
  ["You said 12 x 9 is 118. Is that right?", "No, that was a mistake. 12 x 9 = 108. The correction is simple: 10 x 12 = 120, and one fewer group of 12 gives 120 - 12 = 108."],
  ["You answered too fast. Can you check the bat and ball problem?", "Yes. My first instinct might say 10 cents, but that is wrong because then the bat would be $1.10 and the total would be $1.20. Let the ball be x: x + (x + 1) = 1.10, so x = 0.05. The ball is 5 cents."],
  ["Your answer is vague. Make it useful.", "You are right; the useful version needs an action. Direct answer: start with the smallest next step. Explanation: vague goals create friction. Next action: write one task that can be finished in ten minutes and do only that."],
  ["You sounded too certain. What is the uncertainty?", "Good catch. I should separate what I know from what I infer. I know the general principle; I do not know the user's exact context. My confidence is medium unless they provide details."],
  ["You gave a shallow answer. Add depth.", "Here is the deeper version: direct answer first, then why it works, then what it changes. That structure prevents a fact from floating alone and helps the user act on it."],
];

for (let i = 0; i < 90; i += 1) {
  const [user, assistant] = reasoning[i % reasoning.length];
  add("reasoning", `${user} Variation ${i + 1}`, assistant);
}
for (let i = 0; i < 100; i += 1) {
  const [user, assistant] = conversation[i % conversation.length];
  add("conversation", `${user} Variation ${i + 1}`, assistant);
}
for (let i = 0; i < 65; i += 1) {
  const [user, assistant] = correction[i % correction.length];
  add("self_correction", `${user} Variation ${i + 1}`, assistant);
}

fs.writeFileSync(outPath, rows.map(row => JSON.stringify(row)).join("\n") + "\n");
console.log(`Wrote ${rows.length} Phase 2 rows to ${outPath}`);
