"""Shared private registry and approved-data validation. No prompt logging."""
import json
import os
import re
from pathlib import Path

BASE = "Qwen/Qwen3-4B-Instruct-2507"
LANGS = {"en", "rw", "fr"}
SYSTEM = ("You are IFA, an assistant developed by Bwenge and adapted from Qwen. "
          "Answer in the user's language. Be accurate, acknowledge uncertainty, "
          "and distinguish financial education from regulated advice.")

def approved_rows(path):
    rows = []
    seen = set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or row.get("approved") is not True or row.get("language") not in LANGS:
            raise ValueError(f"Unapproved or invalid row {number}")
        for field in ("question", "answer", "source", "rights"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Missing {field} at row {number}")
        key = normalized(row["question"])
        if key in seen:
            raise ValueError(f"Duplicate question at row {number}")
        seen.add(key)
        rows.append(row)
    if not rows:
        raise ValueError("Dataset is empty")
    return rows

def normalized(text):
    return " ".join(text.casefold().split())

def validate_splits(train, test):
    if {normalized(r["question"]) for r in train} & {normalized(r["question"]) for r in test}:
        raise ValueError("Training/evaluation question overlap")
    for rows in (train, test):
        if {r["language"] for r in rows} != LANGS:
            raise ValueError("Both splits must contain en, rw and fr")

def registry():
    from huggingface_hub import HfApi
    repo = os.environ["IFA_HF_REPO"]
    token = os.environ["HF_TOKEN"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError("Invalid registry name")
    api = HfApi(token=token)
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    if api.repo_info(repo, repo_type="model").private is not True:
        raise RuntimeError("Refusing to write to a non-private repository")
    return api, repo

def run_id():
    value = os.environ["IFA_RUN_ID"]
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
        raise ValueError("Invalid run ID")
    return value

def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=False)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        BASE, trust_remote_code=False, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype),
        torch_dtype=dtype)
    return model, tokenizer, dtype
