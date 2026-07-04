from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


ROOT = Path(__file__).resolve().parents[1]
SYSTEM_PROMPT = "You are a helpful, thoughtful assistant."
LOG_PATH = ROOT / "logs" / "neural_responses.jsonl"


def _default_model_dir() -> Path:
    for name in ["ifa_gpt2_v3", "ifa_gpt2_v2", "ifa_gpt2_v1", "ifa_gpt2_base"]:
        candidate = ROOT / "models" / name
        if (candidate / "config.json").exists():
            return candidate
    return ROOT / "models" / "ifa_gpt2_base"


MODEL_PATH = _default_model_dir()
if os.getenv("IFA_GPT2_MODEL_PATH"):
    MODEL_PATH = (ROOT / os.environ["IFA_GPT2_MODEL_PATH"]).resolve()
DEFAULT_GENERATION = {
    "temperature": 0.7,
    "top_p": 0.9,
    "repetition_penalty": 1.3,
}
_CACHE: tuple[GPT2Tokenizer, GPT2LMHeadModel, torch.device] | None = None


def _load_model() -> tuple[GPT2Tokenizer, GPT2LMHeadModel, torch.device]:
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
    model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    _CACHE = (tokenizer, model, device)
    return _CACHE


def build_prompt(user_input: str) -> str:
    return f"<|system|>{SYSTEM_PROMPT}\n<|user|>{user_input.strip()}\n<|assistant|>"


def is_valid_response(output: str, input_prompt: str) -> bool:
    if len(output.strip()) < 8:
        return False
    if output.lower().startswith(input_prompt[:20].lower()):
        return False
    forbidden = ["<|system|>", "<|user|>", "<|assistant|>"]
    if any(token in output for token in forbidden):
        return False
    words = output.split()
    if words and max(words.count(word) for word in set(words)) / len(words) > 0.45:
        return False
    real_chars = sum(char.isalpha() for char in output)
    if real_chars / max(len(output), 1) < 0.45:
        return False
    return True


def log_generation(user_input: str, raw_output: str, passed_gate: bool, served_by: str, response_time_ms: int) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "user_input": user_input,
            "neural_output": raw_output,
            "gate_passed": passed_gate,
            "served_by": served_by,
            "response_time_ms": response_time_ms,
        }, ensure_ascii=True) + "\n")


def generate_response(
    user_input: str,
    max_new_tokens: int = 150,
    temperature: float | None = None,
    top_p: float | None = None,
    repetition_penalty: float | None = None,
) -> str:
    started = time.perf_counter()
    tokenizer, model, device = _load_model()
    prompt = build_prompt(user_input)
    inputs = tokenizer.encode(prompt, return_tensors="pt").to(device)
    temperature = DEFAULT_GENERATION["temperature"] if temperature is None else temperature
    top_p = DEFAULT_GENERATION["top_p"] if top_p is None else top_p
    repetition_penalty = DEFAULT_GENERATION["repetition_penalty"] if repetition_penalty is None else repetition_penalty
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=repetition_penalty,
        )
    new_tokens = outputs[0][inputs.shape[-1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    response = re.split(r"<\|(?:system|user|assistant)\|>", response, maxsplit=1)[0].strip()
    passed = is_valid_response(response, prompt)
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    log_generation(user_input, response, passed, "neural" if passed else "rule", elapsed_ms)
    return response


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", nargs="*")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--repetition-penalty", type=float)
    args = parser.parse_args()
    user_input = " ".join(args.prompt).strip() or input().strip()
    started = time.perf_counter()
    response = generate_response(user_input, temperature=args.temperature, top_p=args.top_p, repetition_penalty=args.repetition_penalty)
    passed = is_valid_response(response, build_prompt(user_input))
    payload = {
        "response": response,
        "passed_gate": passed,
        "model_path": str(MODEL_PATH.relative_to(ROOT)),
        "response_time_ms": int((time.perf_counter() - started) * 1000),
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=True))
    else:
        print(response)


if __name__ == "__main__":
    main()
