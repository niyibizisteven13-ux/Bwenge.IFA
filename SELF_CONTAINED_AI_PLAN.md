# IFA Self-Contained AI Training Plan

This project should not depend on Gemini, OpenAI, or any hosted AI API.

## Stage 1: Local Brain

Edit the Markdown files in `ifa_brain/`. These files are searched by the server every time the agent answers.

Run the app:

```bash
npm run dev
```

Ask questions in the console. If the answer is weak, add better knowledge to `ifa_brain/` or add examples in the Training Lab.

## Stage 2: Training Examples

Use the Training Lab to add instruction and response examples. They are saved offline in:

```txt
ifa_blueprint/synthetic_financial_cot.jsonl
```

Good examples teach the assistant:

- How IFA should explain topics.
- What it should refuse.
- What questions it should ask before giving personalized guidance.
- How accounting entries should look.
- How compliance decisions should be phrased.

## Stage 3: Local Model Upgrade

After the local brain and dataset are good, connect a small local model runner. The model should run on your own machine or your own server.

Suggested local folders:

```txt
models/
local_ai/
  train_tokenizer.py
  train_small_model.py
  run_model.py
```

Start with a tiny educational model that you train yourself. Later, if you want stronger quality while still avoiding APIs, you can run an open-weight model locally and fine-tune it with your IFA dataset.

You can train the first tiny from-zero brain with Node:

```bash
npm run train:tiny
```

This creates:

```txt
ifa_blueprint/ifa_tiny_brain.json
```

## Stage 4: Evaluation

Create a test list of real client questions and expected safe answers. Do not deploy until the assistant passes compliance, accounting, and basic financial safety tests.
