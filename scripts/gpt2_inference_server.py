from __future__ import annotations

import os
from pathlib import Path

import torch
from flask import Flask, jsonify, request
from transformers import GPT2LMHeadModel, GPT2Tokenizer


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("IFA_MODEL_PATH", ROOT / "models" / "ifa_gpt2_v3"))
if not MODEL_PATH.is_absolute():
    MODEL_PATH = ROOT / MODEL_PATH
SYSTEM_PROMPT = "You are a helpful, thoughtful assistant."

app = Flask(__name__)

tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

print(f"[ready] model={MODEL_PATH}", flush=True)


def build_prompt(user_input: str) -> str:
    return f"<|system|>{SYSTEM_PROMPT}\n<|user|>{user_input.strip()}\n<|assistant|>"


@app.post("/generate")
def generate():
    payload = request.get_json(silent=True) or {}
    user_input = str(payload.get("input", ""))
    prompt = build_prompt(user_input)
    # tokenize then ensure the input length + new tokens does not exceed model context
    inputs = tokenizer(prompt, return_tensors="pt")
    # move tensors to device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # determine model context size (some GPT2 variants use n_positions or n_ctx)
    max_positions = getattr(model.config, "n_positions", None) or getattr(model.config, "n_ctx", None) or 1024
    max_new_tokens = 80
    max_input_len = max(max_positions - max_new_tokens - 1, 1)

    input_len = inputs["input_ids"].shape[-1]
    if input_len > max_input_len:
        # truncate to the last tokens that fit
        start = input_len - max_input_len
        inputs["input_ids"] = inputs["input_ids"][..., start:]
        if "attention_mask" in inputs:
            inputs["attention_mask"] = inputs["attention_mask"][..., start:]

    try:
        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.3,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
    except Exception as e:
        # return a clean JSON error instead of letting Flask emit HTML 500
        return jsonify({"error": "model_generation_failed", "message": str(e)}), 500

    new_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return jsonify({"response": response})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("IFA_INFERENCE_PORT", "5001")))
