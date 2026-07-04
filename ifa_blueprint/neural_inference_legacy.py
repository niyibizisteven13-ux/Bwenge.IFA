from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
def _default_model_dir() -> Path:
    for name in ["ifa_neural_engine_v8", "ifa_neural_engine_v7", "ifa_neural_engine_v6", "ifa_neural_engine_v5", "ifa_neural_engine_v4", "ifa_neural_engine_v3", "ifa_neural_engine_v2", "ifa_neural_engine_v1", "ifa_neural_engine_v0"]:
        candidate = ROOT / "models" / name
        if (candidate / "model.pt").exists() and (candidate / "tokenizer.json").exists():
            return candidate
    return ROOT / "models" / "ifa_neural_engine_v0"


DEFAULT_MODEL_DIR = _default_model_dir()
SYSTEM_PROMPT = (
    "You are a helpful, thoughtful assistant."
)
LOG_PATH = ROOT / "logs" / "neural_responses.jsonl"


@dataclass
class EngineConfig:
    block_size: int = 256
    batch_size: int = 2
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 288
    bpe_vocab_size: int = 1024
    tokenizer_train_bytes: int = 1_000_000
    dropout: float = 0.1
    lr: float = 3e-4
    min_lr: float = 3e-5
    epochs: int = 1
    max_steps: int = 5
    grad_clip: float = 1.0
    seed: int = 1337


class ByteBPETokenizer:
    def __init__(self, data: dict) -> None:
        self.special_tokens = {str(key): int(value) for key, value in data["special_tokens"].items()}
        self.byte_offset = int(data["byte_offset"])
        self.merges = [tuple(int(part) for part in row) for row in data.get("merges", [])]
        self.vocab = {int(token_id): bytes.fromhex(token_hex) for token_id, token_hex in data["vocab"].items()}

    @property
    def vocab_size(self) -> int:
        return max(self.vocab) + 1

    def encode(self, text: str, add_specials: bool = True) -> list[int]:
        ids = [byte + self.byte_offset for byte in text.encode("utf-8")]
        for left, right, new_id in self.merges:
            ids = self._merge(ids, (left, right), new_id)
        if add_specials:
            return [self.special_tokens["<bos>"], *ids, self.special_tokens["<eos>"]]
        return ids

    def decode(self, ids: list[int]) -> str:
        specials = set(self.special_tokens.values())
        pieces = [self.vocab.get(token_id, b"") for token_id in ids if token_id not in specials]
        return b"".join(pieces).decode("utf-8", errors="replace")

    @staticmethod
    def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        merged = []
        index = 0
        while index < len(ids):
            if index < len(ids) - 1 and (ids[index], ids[index + 1]) == pair:
                merged.append(new_id)
                index += 2
            else:
                merged.append(ids[index])
                index += 1
        return merged


class CausalSelfAttention(nn.Module):
    def __init__(self, config: EngineConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, channels = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(channels, dim=2)
        q = q.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(batch, seq_len, channels)
        return self.proj(y)


class TransformerBlock(nn.Module):
    def __init__(self, config: EngineConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab_size: int, config: EngineConfig) -> None:
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, vocab_size, bias=False)
        self.head.weight = self.token_emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, seq_len = idx.shape
        positions = torch.arange(seq_len, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(positions)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 120, temperature: float = 0.8, top_p: float = 0.9) -> torch.Tensor:
        eos = 1
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size :]
            logits = self(idx_cond)[:, -1, :] / max(temperature, 1e-5)
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            probs = F.softmax(sorted_logits, dim=-1)
            cumulative = torch.cumsum(probs, dim=-1)
            remove = cumulative > top_p
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            sorted_logits[remove] = -float("inf")
            filtered = torch.full_like(logits, -float("inf"))
            filtered.scatter_(1, sorted_indices, sorted_logits)
            next_id = torch.multinomial(F.softmax(filtered, dim=-1), num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
            if int(next_id[0, 0]) == eos:
                break
        return idx


_CACHE: tuple[ByteBPETokenizer, TinyGPT, torch.device] | None = None


def _load_model(model_dir: Path = DEFAULT_MODEL_DIR) -> tuple[ByteBPETokenizer, TinyGPT, torch.device]:
    global _CACHE
    if _CACHE is not None:
        return _CACHE

    config_data = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    config = EngineConfig(**{key: config_data[key] for key in EngineConfig.__annotations__ if key in config_data})
    tokenizer = ByteBPETokenizer(json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyGPT(tokenizer.vocab_size, config).to(device)
    state = torch.load(model_dir / "model.pt", map_location=device)
    model.load_state_dict(state)
    model.eval()
    _CACHE = (tokenizer, model, device)
    return _CACHE


def _prompt(user_input: str) -> str:
    return f"<|system|>{SYSTEM_PROMPT}<|user|>{user_input.strip()}<|assistant|>"


def _extract_assistant(text: str) -> str:
    marker = "<|assistant|>"
    if marker in text:
        text = text.rsplit(marker, 1)[1]
    text = text.split("<|end|>", 1)[0]
    text = text.split("<|system|>", 1)[0]
    text = text.split("<|user|>", 1)[0]
    text = re.sub(r"<\|im_(?:start|end)\|>", "", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_valid_response(output: str, input_prompt: str) -> bool:
    if len(output.strip()) < 10:
        return False
    input_start = input_prompt[:40].lower().strip()
    if output.lower().startswith(input_start[:20]):
        return False
    forbidden = ["<|system|>", "<|user|>", "you are a helpful", "system:", "system you are"]
    if any(item in output.lower() for item in forbidden):
        return False
    words = output.lower().split()
    if words and max(words.count(word) for word in set(words)) / len(words) > 0.4:
        return False
    real_word_chars = sum(char.isalpha() for char in output)
    if real_word_chars / max(len(output), 1) < 0.5:
        return False
    common_words = {
        "a", "an", "and", "answer", "are", "as", "because", "but", "can", "cost", "do", "does",
        "each", "for", "from", "good", "have", "help", "i", "if", "in", "is", "it", "know",
        "learn", "make", "means", "minutes", "no", "not", "of", "one", "or", "step", "that",
        "the", "then", "this", "to", "what", "when", "with", "you", "your",
    }
    alpha_words = re.findall(r"[a-zA-Z]+", output.lower())
    if len(alpha_words) >= 8:
        recognizable = sum(1 for word in alpha_words if word in common_words or len(word) <= 3)
        if recognizable / len(alpha_words) < 0.5:
            return False
        malformed_long_words = sum(1 for word in alpha_words if len(word) >= 7 and word not in common_words and not re.search(r"(tion|ing|able|ible|ment|ness|ally|ive|ous|ary|ate|ity|ize|ise|ed|er|est|ful|less|ship|work|code|learn|planet|system|answer|because|recursion|probability)", word))
        if malformed_long_words / max(len(alpha_words), 1) > 0.25:
            return False
    return True


def log_generation(user_input: str, raw_output: str, passed_gate: bool, served_by: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "input": user_input,
            "raw_output": raw_output,
            "passed_gate": passed_gate,
            "served_by": served_by,
        }, ensure_ascii=True) + "\n")


def generate_response(user_input: str) -> str:
    tokenizer, model, device = _load_model()
    prompt = _prompt(user_input)
    input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    output_ids = model.generate(input_ids, max_new_tokens=120, temperature=0.8, top_p=0.9)[0].tolist()
    decoded = tokenizer.decode(output_ids)
    output = _extract_assistant(decoded)
    passed = is_valid_response(output, prompt)
    log_generation(user_input, output, passed, "neural" if passed else "rule")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", nargs="*", help="User input to answer")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    user_input = " ".join(args.prompt).strip()
    if not user_input:
        user_input = input().strip()
    response = generate_response(user_input)
    if args.json:
        print(json.dumps({"response": response, "passed_gate": is_valid_response(response, _prompt(user_input))}, ensure_ascii=True))
    else:
        print(response)


if __name__ == "__main__":
    main()
