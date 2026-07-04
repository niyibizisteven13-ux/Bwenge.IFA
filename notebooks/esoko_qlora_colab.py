# %% [markdown]
# # Esoko/SelfBrain QLoRA Training
#
# Train a small LoRA adapter from `free_chatml_dataset.jsonl`, merge it into a
# base instruct model, then export to GGUF for the mobile app.
#
# Runtime target: Google Colab T4 GPU.
#
# Recommended dataset path:
# `/content/drive/MyDrive/esoko/free_chatml_dataset.jsonl`

# %%
# Install dependencies.
# Run this cell in Colab. Restart runtime if Colab asks.
#
# !pip -q install -U "transformers>=4.45.0" "datasets>=2.20.0" "accelerate>=0.34.0" "peft>=0.12.0" "trl>=0.10.1" "bitsandbytes>=0.43.3" "sentencepiece" "protobuf"

# %%
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer


# %% [markdown]
# ## Optional Hugging Face Login
#
# In Colab, store your token in Secrets as `HF_TOKEN`. Do not paste the token
# directly into the notebook.

# %%
try:
    from google.colab import userdata
    from huggingface_hub import login

    hf_token = userdata.get("HF_TOKEN") or os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
        print("Hugging Face login ready.")
    else:
        print("No HF_TOKEN found. Public models may still work, but rate limits can be lower.")
except Exception:
    print("Colab Secrets login skipped. Set HF_TOKEN in the environment if needed.")


# %% [markdown]
# ## Configuration
#
# For free Colab, start small. Increase `MAX_SAMPLES` only after the first run works.

# %%
@dataclass
class TrainConfig:
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    dataset_path: str = "/content/drive/MyDrive/esoko/free_chatml_dataset.jsonl"
    adapter_dir: str = "/content/esoko-qlora-adapter"
    merged_dir: str = "/content/esoko-merged-model"
    max_samples: int = 3000
    max_seq_length: int = 2048
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 2e-4
    epochs: float = 1.0
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    save_steps: int = 200
    logging_steps: int = 10


cfg = TrainConfig()
print(cfg)


# %% [markdown]
# ## Mount Google Drive

# %%
# from google.colab import drive
# drive.mount("/content/drive")


# %% [markdown]
# ## Validate Dataset

# %%
dataset_file = Path(cfg.dataset_path)
if not dataset_file.exists():
    raise FileNotFoundError(
        f"Dataset not found: {dataset_file}\n"
        "Upload training_data/free_chatml_dataset.jsonl to Google Drive or change cfg.dataset_path."
    )

with dataset_file.open("r", encoding="utf-8") as handle:
    first = json.loads(handle.readline())
print(first["text"][:800])


# %% [markdown]
# ## Load Dataset

# %%
dataset = load_dataset("json", data_files=str(dataset_file), split="train")
if cfg.max_samples and len(dataset) > cfg.max_samples:
    dataset = dataset.shuffle(seed=42).select(range(cfg.max_samples))

dataset = dataset.filter(lambda row: isinstance(row.get("text"), str) and len(row["text"]) > 80)
dataset = dataset.train_test_split(test_size=min(200, max(1, int(len(dataset) * 0.05))), seed=42)
print(dataset)


# %% [markdown]
# ## Load 4-bit Base Model

# %%
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    cfg.base_model,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)
model.config.use_cache = False
model = prepare_model_for_kbit_training(model)


# %% [markdown]
# ## Attach LoRA

# %%
target_modules = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

lora_config = LoraConfig(
    r=cfg.lora_rank,
    lora_alpha=cfg.lora_alpha,
    lora_dropout=cfg.lora_dropout,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=target_modules,
)


# %% [markdown]
# ## Train

# %%
training_args = TrainingArguments(
    output_dir=cfg.adapter_dir,
    num_train_epochs=cfg.epochs,
    per_device_train_batch_size=cfg.per_device_batch_size,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=cfg.gradient_accumulation_steps,
    learning_rate=cfg.learning_rate,
    fp16=True,
    logging_steps=cfg.logging_steps,
    save_steps=cfg.save_steps,
    eval_strategy="steps",
    eval_steps=cfg.save_steps,
    save_total_limit=2,
    optim="paged_adamw_8bit",
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    peft_config=lora_config,
    dataset_text_field="text",
    max_seq_length=cfg.max_seq_length,
    packing=False,
    args=training_args,
)

trainer.train()
trainer.save_model(cfg.adapter_dir)
tokenizer.save_pretrained(cfg.adapter_dir)
print(f"Saved adapter to {cfg.adapter_dir}")


# %% [markdown]
# ## Quick Test Adapter

# %%
prompt = """<|im_start|>system
You are Esoko AI, a private SelfBrain assistant. Answer clearly and keep context.<|im_end|>
<|im_start|>user
What can you do?<|im_end|>
<|im_start|>assistant
"""

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    output = model.generate(
        **inputs,
        max_new_tokens=220,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id,
    )
print(tokenizer.decode(output[0], skip_special_tokens=False))


# %% [markdown]
# ## Merge Adapter Into Base Model
#
# For a 1.5B model, Colab can usually merge in fp16. If memory fails, restart
# runtime and run only the merge cells.

# %%
del model
torch.cuda.empty_cache()

base_fp16 = AutoModelForCausalLM.from_pretrained(
    cfg.base_model,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
)

merged = PeftModel.from_pretrained(base_fp16, cfg.adapter_dir)
merged = merged.merge_and_unload()
merged.save_pretrained(cfg.merged_dir, safe_serialization=True, max_shard_size="2GB")
tokenizer.save_pretrained(cfg.merged_dir)
print(f"Saved merged model to {cfg.merged_dir}")


# %% [markdown]
# ## Convert Merged Model To GGUF
#
# Run these cells after merge. They clone and build `llama.cpp`, convert the
# Hugging Face model to GGUF, then quantize to Q4_K_M.

# %%
# !git clone https://github.com/ggerganov/llama.cpp /content/llama.cpp
# !cmake -S /content/llama.cpp -B /content/llama.cpp/build -DLLAMA_CURL=OFF
# !cmake --build /content/llama.cpp/build --config Release -j 2


# %%
# HF_TO_GGUF = "/content/llama.cpp/convert_hf_to_gguf.py"
# F16_GGUF = "/content/esoko-merged-model-f16.gguf"
# Q4_GGUF = "/content/esoko-q4_k_m.gguf"
#
# !python "$HF_TO_GGUF" "$cfg.merged_dir" --outfile "$F16_GGUF" --outtype f16
# !/content/llama.cpp/build/bin/llama-quantize "$F16_GGUF" "$Q4_GGUF" Q4_K_M


# %% [markdown]
# ## Download The Mobile Model
#
# In Colab:
#
# ```python
# from google.colab import files
# files.download("/content/esoko-q4_k_m.gguf")
# ```
#
# Back on your computer:
#
# ```bash
# npm run mobile:model -- --model C:\path\to\esoko-q4_k_m.gguf --name esoko-qwen2.5-1.5b-q4
# ```
