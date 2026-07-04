# Esoko QLoRA Colab Training

This is the next step after building:

```txt
training_data/free_chatml_dataset.jsonl
```

The goal is to train a small LoRA adapter, merge it into the base model, export to GGUF, and load it in the mobile app.

## 1. Build The Dataset Locally

Run this in the repo first:

```bash
npm run dataset:hf -- --dataset timdettmers/openassistant-guanaco --split train --limit 2000 --include-local
```

Upload this file to Google Drive:

```txt
training_data/free_chatml_dataset.jsonl
```

Recommended Drive path:

```txt
/content/drive/MyDrive/esoko/free_chatml_dataset.jsonl
```

## 2. Open The Colab Script

Use:

```txt
notebooks/esoko_qlora_colab.py
```

In Colab:

1. Create a new notebook.
2. Set runtime to `T4 GPU`.
3. Copy the script cells from `notebooks/esoko_qlora_colab.py`.
4. Run from top to bottom.

Default base model:

```txt
Qwen/Qwen2.5-1.5B-Instruct
```

This is a good first target because it is small enough for free GPU training and mobile export.

## 3. Training Outputs

The script saves:

```txt
/content/esoko-qlora-adapter
/content/esoko-merged-model
```

The adapter is the small trained delta. The merged model is the base model plus adapter.

## 4. Convert To GGUF

The Colab script includes the GGUF conversion commands using `llama.cpp`.

Expected files:

```txt
/content/esoko-merged-model.gguf
/content/esoko-q4_k_m.gguf
```

Download:

```txt
esoko-q4_k_m.gguf
```

## 5. Register The Mobile Model

Back on your computer:

```bash
npm run mobile:model -- --model C:\path\to\esoko-q4_k_m.gguf --name esoko-qwen2.5-1.5b-q4
```

This writes:

```txt
models/mobile/mobile-model-manifest.json
```

The Android/iOS local AI bridge can read that manifest and load the model from device storage.

## Practical Settings

Start with:

```txt
max_seq_length = 2048
rank = 16
batch_size = 1
gradient_accumulation_steps = 8
epochs = 1
learning_rate = 2e-4
```

For better quality later:

```txt
rank = 32
limit = 10000-50000 samples
epochs = 1-2
```

## Reality Check

This will make Esoko more fluent and less hardcoded, but a 1.5B mobile model will still be smaller than ChatGPT. The best architecture is:

```txt
On-device model = private conversation, drafting, offline help
Local memory = user preferences and domain facts
Optional web research = current facts like fees, deadlines, prices, laws
```
