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

## Continue from the saved weights

After running the baseline, run `python scripts/continue_finance.py models/finance_baseline models/finance_round2`. The command retains the tokenizer and model weights, starts a fresh AdamW optimizer, and prints progress after every epoch. It trains for 16 epochs on 560 synthetic English and Kinyarwanda examples. The three original test revenue amounts remain held out. Evaluate the saved weights again with `npm run finance:baseline -- evaluate --checkpoint models/finance_round2`.

The [continuation report](finance_continuation_cpu.json) records 5/18 exact profit answers and 6/6 missing-cost answers. This comparison uses the original test wording.
