"""Shared private registry and approved-data validation. No prompt logging."""
import json
import os
import re
from pathlib import Path

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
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

def load_base(cpu=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    local = os.environ.get("IFA_BASE_PATH") or BASE
    if local != BASE and not Path(local).is_dir():
        raise ValueError("IFA_BASE_PATH must be a downloaded model directory")
    if cpu:
        # Avoid attempting full-precision training on an 8 GB Codespace.
        import sys
        if sys.platform.startswith("linux"):
            available = int(next(x.split()[1] for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))) * 1024
            limit = Path("/sys/fs/cgroup/memory.max")
            current = Path("/sys/fs/cgroup/memory.current")
            if limit.exists() and current.exists() and limit.read_text().strip() != "max":
                available = min(available, int(limit.read_text()) - int(current.read_text()))
            if available < 10 * 2**30:
                raise RuntimeError("CPU experiment requires at least 10 GiB available RAM; use a 16 GB machine or Colab GPU")
        torch.set_num_threads(min(4, len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else 2)
        tokenizer = AutoTokenizer.from_pretrained(local, trust_remote_code=False)
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(local, trust_remote_code=False, torch_dtype=torch.float32, low_cpu_mem_usage=True)
        return model, tokenizer, torch.float32
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required unless --cpu is selected")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(local, trust_remote_code=False)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        local, trust_remote_code=False, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype),
        torch_dtype=dtype)
    return model, tokenizer, dtype
