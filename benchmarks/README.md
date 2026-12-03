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

## Trilingual instruction training

Run `python scripts/train_trilingual.py models/finance_round2 models/trilingual` to initialize TinyGPT from the bilingual finance weights and reuse its tokenizer. This CPU experiment creates 180 single-turn training pairs from 60 hand-written prompts with three prefix choices. Each of ten topics has one reference answer per language. Training uses a fresh AdamW optimizer for 160 epochs. Model sizes and dependencies match the finance baseline.

Run `python scripts/ask_tinygpt.py models/trilingual "Quelle ville est la capitale du Rwanda ?"` to generate a reply. The same command accepts English and Kinyarwanda prompts.

The [evaluation report](trilingual/results.json) contains actual greedy replies. The first 30 prompts are a development benchmark that informed the prefix augmentation. Fifteen separately written prompts test new wording after that decision. The topics and expected replies are familiar to the model in both sets. Exact matching ignores case and surrounding whitespace. These scores measure a narrow set of instructions and do not establish conversational fluency.
