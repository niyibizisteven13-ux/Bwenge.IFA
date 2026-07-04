from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "ifa_gpt2_v2"
SYSTEM = "You are a helpful, thoughtful assistant."
PROBES = [
    "What is 12 multiplied by 9?",
    "Explain gravity to a 10-year-old.",
    "What is the capital of France?",
    "Why should I back up my code?",
    "What don't you know?",
]
CONFIGS = [
    {"name": "A", "temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.3, "do_sample": True},
    {"name": "B", "temperature": 0.5, "top_p": 0.85, "repetition_penalty": 1.2, "do_sample": True},
    {"name": "C", "temperature": 0.9, "top_p": 0.95, "repetition_penalty": 1.4, "do_sample": True},
    {"name": "D", "temperature": 1.0, "top_p": 1.0, "repetition_penalty": 1.2, "do_sample": False},
]


def valid(text: str) -> bool:
    words = re.findall(r"[A-Za-z]+", text)
    return len(words) >= 8 and not any(token in text for token in ["<|system|>", "<|user|>", "<|assistant|>"])


def score(text: str, probe: str) -> float:
    if not valid(text):
        return 0.0
    lower = text.lower()
    probe_lower = probe.lower()
    points = 0.4
    if any(word in lower for word in re.findall(r"[a-z]{4,}", probe_lower)[:3]):
        points += 0.2
    if len(text.split()) <= 90:
        points += 0.2
    if not re.search(r"\b(\w+)(?:\s+\1){2,}\b", lower):
        points += 0.2
    return min(points, 1.0)


def main() -> None:
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL)
    model = GPT2LMHeadModel.from_pretrained(MODEL)
    model.eval()
    results = []
    for config in CONFIGS:
        scores = []
        outputs = []
        for probe in PROBES:
            prompt = f"<|system|>{SYSTEM}\n<|user|>{probe}\n<|assistant|>"
            inputs = tokenizer.encode(prompt, return_tensors="pt")
            kwargs = {
                "max_new_tokens": 120,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
                "repetition_penalty": config["repetition_penalty"],
                "do_sample": config["do_sample"],
            }
            if config["do_sample"]:
                kwargs.update({"temperature": config["temperature"], "top_p": config["top_p"]})
            with torch.no_grad():
                generated = model.generate(inputs, **kwargs)
            text = tokenizer.decode(generated[0][inputs.shape[-1]:], skip_special_tokens=True).strip()
            text = re.split(r"<\|(?:system|user|assistant)\|>", text, maxsplit=1)[0].strip()
            s = score(text, probe)
            scores.append(s)
            outputs.append({"probe": probe, "output": text, "score": s})
        avg = sum(scores) / len(scores)
        result = {"config": config, "average": avg, "outputs": outputs}
        results.append(result)
        print(json.dumps({"config": config, "average": avg}, ensure_ascii=True))
    best = max(results, key=lambda item: item["average"])
    out = {
        "temperature": best["config"]["temperature"],
        "top_p": best["config"]["top_p"],
        "repetition_penalty": best["config"]["repetition_penalty"],
        "do_sample": best["config"]["do_sample"],
        "score": best["average"],
    }
    (MODEL / "generation_config.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "gpt2_generation_tuning.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("BEST", json.dumps(out))


if __name__ == "__main__":
    main()
