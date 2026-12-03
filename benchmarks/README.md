# English and Kinyarwanda finance baseline

From the repository root, install the CPU build of PyTorch and run:

```sh
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
npm run finance:baseline -- run
npm run finance:baseline -- evaluate
```

The reference run used Python 3.12, CPU PyTorch 2.15.0 and seed 1337. The run command fits the repository's byte-pair tokenizer and two-layer TinyGPT from scratch on 88 generated examples, saves the weights and tokenizer, reloads them, and evaluates 24 prompts. Outputs go to `models/finance_baseline/`. To keep multiple runs, pass `--checkpoint PATH` to both commands. Run mode requires a new directory. Evaluate mode loads an existing checkpoint without retraining.

Three revenue amounts are reserved for evaluation in both languages. The test reuses the training phrasing and cost amounts. Greedy decoding and case-insensitive exact matching measure whether the model reproduces the requested answer, including the explanation. A correct paraphrase can miss this metric. This small benchmark does not measure general language fluency or robustness to new question wording.

The [reference report](finance_baseline_cpu.json) includes every prompt, expected answer and generated answer. The reference run matched 2 of 18 profit answers and all 6 requests for missing costs.
