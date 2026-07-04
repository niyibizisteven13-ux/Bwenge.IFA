from __future__ import annotations

from pathlib import Path

from transformers import GPT2LMHeadModel, GPT2Tokenizer


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "models" / "ifa_gpt2_base"
MODEL_NAME = "gpt2"


def main() -> None:
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
    tokenizer.add_special_tokens({
        "pad_token": "<|pad|>",
        "additional_special_tokens": ["<|system|>", "<|user|>", "<|assistant|>"],
    })
    model.resize_token_embeddings(len(tokenizer))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(OUT_DIR)
    model.save_pretrained(OUT_DIR)
    print(f"Saved GPT-2 base to {OUT_DIR}")
    print(f"Parameters: {sum(param.numel() for param in model.parameters()):,}")


if __name__ == "__main__":
    main()
