# Free Dataset Training Plan for Esoko/SelfBrain

This plan upgrades Esoko from a small local assistant into a stronger conversational model by using open datasets, QLoRA, and a mobile GGUF export path.

## Goal

```txt
Free public datasets
  -> filtered ChatML dataset
  -> QLoRA adapter training
  -> merged model
  -> GGUF export
  -> Android/iOS on-device Esoko AI
```

The objective is not to train a full foundation model from zero. That is too expensive. The practical path is to start from an open instruct model and train a lightweight LoRA/QLoRA adapter for Esoko behavior, continuity, formatting, bilingual ability, and domain skill.

## Recommended Dataset Mix

| Purpose | Dataset Examples | Use |
| --- | --- | --- |
| Conversation | `timdettmers/openassistant-guanaco`, `LMSYS/lmsys-chat-1m` | Smooth multi-turn chat |
| Reasoning/instruction | `mlabonne/llm-datasets`, OpenAssistant-style sets | Better explanations and task following |
| Coding | permissive code instruction datasets | Code answers and debugging |
| Knowledge | Wikipedia dumps | Broad facts and background |
| Esoko-specific | `training_data/*.jsonl`, `data/raw/conversation_learnings.jsonl` | Persona, continuity, Rwanda/business/IFA behavior |

## Data Quality Rules

- Keep samples with clear user/assistant structure.
- Remove empty, spammy, or very short responses.
- Cap very long samples so they do not waste mobile context.
- Keep system prompts short.
- Preserve Markdown, tables, LaTeX, and code fences.
- Add Esoko-specific samples after general samples so the persona remains visible.

## Build A Free ChatML Dataset

Install optional Python dependency:

```bash
pip install datasets
```

Build a starter dataset:

```bash
npm run dataset:hf -- --dataset timdettmers/openassistant-guanaco --split train --limit 2000
```

If Hugging Face is slow or offline, build a local Esoko-only dataset first:

```bash
npm run dataset:hf -- --local-only
```

Output:

```txt
training_data/free_chatml_dataset.jsonl
training_data/free_chatml_dataset_meta.json
```

Each row is:

```json
{"text":"<|im_start|>system\n...\n<|im_end|>\n<|im_start|>user\n...\n<|im_end|>\n<|im_start|>assistant\n...\n<|im_end|>"}
```

## QLoRA Training Path

Use Colab or another free/cheap GPU runtime.

Recommended base model for the first attempt:

```txt
unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit
```

Why:

- small enough for free GPUs
- good enough for mobile
- easier to export to GGUF than a huge model

After QLoRA:

1. Save the LoRA adapter.
2. Merge adapter into base model.
3. Convert merged model to GGUF.
4. Quantize to `Q4_K_M`.
5. Run:

```bash
npm run mobile:model -- --model C:\path\to\model.gguf --name esoko-qwen2.5-1.5b-q4
```

## What This Will Improve

- Less hardcoded answering.
- More natural conversation.
- Better instruction following.
- Better Markdown/code/math formatting.
- More robust follow-up handling.
- Better mobile offline answers.

## What It Will Not Do Alone

- It will not make a small phone model equal to a frontier hosted model.
- It will not guarantee factual freshness offline.
- It will not replace live research for admissions, fees, laws, prices, or deadlines.

For current facts, Esoko still needs either online research mode or periodically updated local knowledge packs.
