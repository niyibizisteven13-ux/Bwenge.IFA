# CPU SLM Training Plan

This project supports a self-contained CPU path in two stages.

## Track A: From-Zero Tiny Brain

Use this to learn training from scratch on your own data.

```bash
npm run quant:generate
npm run persona:generate
npm run dataset:export
npm run train:tiny
```

Output:

```txt
ifa_blueprint/ifa_tiny_brain.json
```

This is intentionally small. It teaches the training loop, dataset quality, and local persistence, but it will not reason like a large model.

## Track B: Local CPU SLM

Use this when you want stronger offline answers without an external API.

Place a CPU-friendly GGUF model in:

```txt
models/
```

Then check status:

```bash
npm run model:status
```

Good CPU model targets:

- 0.5B to 1B parameters for 8GB RAM
- 1B to 2B parameters for 16GB RAM
- GGUF quantized format for CPU deployment

## Dataset Flow

1. Add business ideas and market research in the app.
2. Add training examples in the Training Lab or the JSONL vault.
3. Export instruction rows:

```bash
npm run dataset:export
```

Output:

```txt
training_data/ifa_instruction_dataset.jsonl
```

4. Run Weakness Finder evaluations.
5. If an answer scores below 3, write a correction and promote it into:

```txt
training_data/ifa_business_vault.jsonl
```

6. Use that dataset for the tiny trainer first.
7. Later use it for LoRA or continued training with a local CPU toolchain.

## Quality Rule

Use JSONL messages for high-quality examples:

```json
{"messages":[{"role":"user","content":"How do I calculate monthly burn rate?"},{"role":"assistant","content":"Burn rate = (Starting Balance - Ending Balance) / Number of Months."}],"domain":"business","qualityScore":5}
```

## Quant Readiness Files

These files define the CPU quant path:

```txt
ifa_brain/market_may_2026.txt
ifa_brain/quant_rules.jsonl
data/processed/ifa_quant_train.jsonl
scripts/quant_check.py
scripts/train_tiny.py
scripts/inference_local.py
scripts/stress_test.py
models/ifa_brain_v1/
```

Generate the 50-row quant dataset:

```bash
npm run quant:generate
```

Generate the 100-row friendly persona dataset:

```bash
npm run persona:generate
```

Run the stress test after CPU training:

```bash
npm run test:stress
```

This repository also includes Python versions of the CPU scripts in `scripts/`. On this Windows machine, Python is not currently installed, so the default stress test uses Node and the Python stress test is available later as:

```bash
npm run test:stress:python
```

## Rule

No hosted AI API is required. If you add a downloaded base model later, keep the model file local in `models/` and deploy it from your own server.

## Local Search Engine

The app includes a self-contained retrieval pipeline:

```txt
Crawler: reads local .md, .txt, and .jsonl knowledge files
Indexer: builds database/local_search_index.json with sparse TF-IDF vectors
Retriever: serves /api/search and injects matched context into /api/reason
```

Useful endpoints:

```bash
GET  /api/search/status
POST /api/search/index
POST /api/search {"query":"BTC risk EMA RSI","limit":3}
```

## Neural Engine Tokenizer

`scripts/neural_engine_train.py` uses a self-contained byte-level BPE tokenizer.
It starts from raw UTF-8 bytes, learns frequent byte-pair merges from the local
JSONL corpus, and saves the exact merge table beside the model checkpoint:

```txt
models/ifa_neural_engine_v0/tokenizer.json
```

Run a small BPE smoke test:

```bash
npm run train:neural -- --epochs 1 --max-steps 1 --bpe-vocab-size 384
```

For fuller local training, raise `--bpe-vocab-size` toward `1024` or higher.

## Conversational SFT Path

The neural trainer serializes examples in a ChatML-style format:

```txt
<|im_start|>system
You are IFA, a self-contained professional Quant-Agent...
<|im_end|>
<|im_start|>user
...
<|im_end|>
<|im_start|>assistant
...
<|im_end|>
```

Runtime responses also receive a local memory packet from the app server:

```txt
recent ledger rows
recent trade rows
local sync prices
previous conversation turns
retrieved local search context
```

The same packet can be inspected from the command line:

```bash
npm run context:dump
```

The professional response policy lives in:

```txt
config_tools.json
```

The UI uses a visible agent loop for professional inference:

```txt
POST /api/reason/stream
phase: Searching local knowledge index
phase: Loading ledger, trades, and market sync
phase: Applying IFA risk and compliance rules
phase: Composing final answer
token: streamed final response chunks
```

The visible phases are operational status only. Hidden chain-of-thought is not
shown; the user sees tool activity and the final answer.

Use the conversational profile for longer local context:

```bash
npm run train:neural -- --profile conversational --epochs 3 --max-steps 250
```

Use the larger experimental profile only on a real high-memory GPU:

```bash
npm run train:neural -- --profile h100-24gb --epochs 3 --max-steps 250
```

## Real Local Data Cycle

Use manually synced local market data instead of pretending the model has live internet.

```bash
npm run market:update
npm run market:history
npm run dataset:export
npm run train:tiny
```

Local market memory:

```txt
data/local_market.json
data/market_history.csv
```

Weekly corrections can be written to:

```txt
data/raw/corrections.txt
```
