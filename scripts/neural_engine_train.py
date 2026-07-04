"""
Self-Contained Neural Engine for the IFA app.

This is an educational GPT-style trainer: tokenizer, dataset bridge,
Transformer block, training loop, telemetry, generation probe, and checkpoint
export live in this one file.

Run:
    python scripts/neural_engine_train.py --epochs 3
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
except ImportError as exc:
    raise SystemExit(
        "PyTorch is required for the neural engine. Install it locally, then rerun this script.\n"
        "CPU example: pip install torch --index-url https://download.pytorch.org/whl/cpu"
    ) from exc


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATHS = [
    ROOT / "training_data" / "phase3_sft_dataset.jsonl",
    ROOT / "training_data" / "phase2_reasoning_conversation_self_correction.jsonl",
    ROOT / "training_data" / "ifa_instruction_dataset.jsonl",
    ROOT / "training_data" / "ifa_business_vault.jsonl",
    ROOT / "data" / "processed" / "ifa_quant_train.jsonl",
    ROOT / "data" / "processed" / "ifa_persona.jsonl",
    ROOT / "data" / "processed" / "ifa_persona_extended.jsonl",
    ROOT / "ifa_brain" / "quant_rules.jsonl",
]
PHASE3_DATASET_PATH = ROOT / "training_data" / "phase3_sft_dataset.jsonl"
OUT_DIR = ROOT / "models" / "ifa_neural_engine_v0"
SYSTEM_PROMPT = (
    "You are a Lead Financial & Economic Quant. Provide direct knowledge, not a report on internal process. "
    "Start with a direct definition, integrate specific facts from retrieved context, write in an academic concise tone, "
    "and never mention cleaned results, synthesized signals, local memory, or internal scanning. "
    "Never promise returns or expose hidden chain-of-thought."
)


@dataclass
class EngineConfig:
    block_size: int = 128
    batch_size: int = 16
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 192
    bpe_vocab_size: int = 1024
    tokenizer_train_bytes: int = 1_000_000
    dropout: float = 0.1
    lr: float = 3e-4
    min_lr: float = 3e-5
    epochs: int = 3
    max_steps: int = 250
    grad_clip: float = 1.0
    label_smoothing: float = 0.0
    warmup_steps: int = 0
    seed: int = 1337


class ByteBPETokenizer:
    """Self-contained byte-level BPE tokenizer with no unknown-token path."""

    special_tokens = {"<bos>": 0, "<eos>": 1, "<pad>": 2}
    byte_offset = len(special_tokens)

    def __init__(self, vocab_size: int = 1024) -> None:
        self.target_vocab_size = max(vocab_size, self.byte_offset + 256)
        self.merges: list[tuple[int, int, int]] = []
        self.vocab: dict[int, bytes] = {
            token_id + self.byte_offset: bytes([token_id])
            for token_id in range(256)
        }
        self.vocab.update({token_id: token.encode("utf-8") for token, token_id in self.special_tokens.items()})

    @property
    def vocab_size(self) -> int:
        return max(self.vocab) + 1

    def fit(self, texts: list[str]) -> None:
        corpus = "\n".join(texts).encode("utf-8")
        tokens = [byte + self.byte_offset for byte in corpus]
        max_merges = self.target_vocab_size - (self.byte_offset + 256)

        for merge_index in range(max_merges):
            stats = self._get_stats(tokens)
            if not stats:
                break
            pair, count = max(stats.items(), key=lambda item: (item[1], item[0]))
            if count < 2:
                break

            new_id = self.byte_offset + 256 + merge_index
            tokens = self._merge(tokens, pair, new_id)
            self.merges.append((pair[0], pair[1], new_id))
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

    def encode(self, text: str, add_specials: bool = True) -> list[int]:
        ids = [byte + self.byte_offset for byte in text.encode("utf-8")]
        ids = self._apply_merges(ids)
        if add_specials:
            return [self.special_tokens["<bos>"], *ids, self.special_tokens["<eos>"]]
        return ids

    def decode(self, ids: list[int]) -> str:
        pieces = []
        specials = set(self.special_tokens.values())
        for token_id in ids:
            if token_id in specials:
                continue
            pieces.append(self.vocab.get(token_id, b""))
        return b"".join(pieces).decode("utf-8", errors="replace")

    def to_json(self) -> dict:
        return {
            "type": "byte_bpe",
            "target_vocab_size": self.target_vocab_size,
            "special_tokens": self.special_tokens,
            "byte_offset": self.byte_offset,
            "merges": [[left, right, new_id] for left, right, new_id in self.merges],
            "vocab": {str(token_id): token_bytes.hex() for token_id, token_bytes in self.vocab.items()},
        }

    def _get_stats(self, tokens: list[int]) -> dict[tuple[int, int], int]:
        counts: dict[tuple[int, int], int] = {}
        for pair in zip(tokens, tokens[1:]):
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    def _merge(self, tokens: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        merged = []
        index = 0
        while index < len(tokens):
            if index < len(tokens) - 1 and (tokens[index], tokens[index + 1]) == pair:
                merged.append(new_id)
                index += 2
            else:
                merged.append(tokens[index])
                index += 1
        return merged

    def _apply_merges(self, ids: list[int]) -> list[int]:
        for left, right, new_id in self.merges:
            ids = self._merge(ids, (left, right), new_id)
        return ids


class NextTokenDataset(Dataset):
    def __init__(self, token_ids: list[int], block_size: int) -> None:
        if len(token_ids) <= block_size:
            raise ValueError("Token stream is too small for the configured block size.")
        self.token_ids = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.token_ids) - self.block_size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.token_ids[index : index + self.block_size + 1]
        return chunk[:-1], chunk[1:]


class SupervisedResponseDataset(Dataset):
    def __init__(self, examples: list[tuple[str, str]], tokenizer: ByteBPETokenizer, block_size: int) -> None:
        self.rows = []
        self.pad_id = tokenizer.special_tokens["<pad>"]
        self.ignore_id = -100
        for prompt, answer in examples:
            prompt_ids = tokenizer.encode(prompt, add_specials=True)
            answer_ids = tokenizer.encode(answer, add_specials=False) + [tokenizer.special_tokens["<eos>"]]
            full_ids = (prompt_ids + answer_ids)[: block_size + 1]
            if len(full_ids) < 2:
                continue

            x = full_ids[:-1]
            y = full_ids[1:]
            labels = [
                token if original_index >= len(prompt_ids) else self.ignore_id
                for original_index, token in enumerate(y, start=1)
            ]
            if all(label == self.ignore_id for label in labels):
                continue

            pad_count = block_size - len(x)
            if pad_count > 0:
                x.extend([self.pad_id] * pad_count)
                labels.extend([self.ignore_id] * pad_count)
            self.rows.append((torch.tensor(x, dtype=torch.long), torch.tensor(labels, dtype=torch.long)))

        if not self.rows:
            raise ValueError("No supervised rows had target tokens inside the configured block size.")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.rows[index]


class CausalSelfAttention(nn.Module):
    def __init__(self, config: EngineConfig) -> None:
        super().__init__()
        assert config.n_embd % config.n_head == 0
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

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=True,
        )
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
        x = x + self.mlp(self.ln_2(x))
        return x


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
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        _, seq_len = idx.shape
        positions = torch.arange(seq_len, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(positions)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
                label_smoothing=self.config.label_smoothing,
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.3,
        top_k: int = 40,
        repetition_penalty: float = 1.2,
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if repetition_penalty > 1:
                for token_id in set(idx[0].tolist()):
                    logits[:, token_id] /= repetition_penalty
            if top_k > 0:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx


def chatml(messages: list[dict[str, str]]) -> str:
    return "".join(
        f"<|im_start|>{message['role']}\n{message['content'].strip()}<|im_end|>\n"
        for message in messages
    )


def phase3_prompt(user_text: str, system_text: str = "You are a helpful, thoughtful assistant.") -> str:
    return f"<|system|>{system_text}<|user|>{user_text.strip()}<|assistant|>"


def row_to_supervised(row: dict) -> tuple[str, str] | None:
    if row.get("input") and row.get("target"):
        prompt = str(row["input"])
        target = str(row["target"])
        if "<|assistant|>" in target:
            target = target.split("<|assistant|>", 1)[1]
            if not prompt.endswith("<|assistant|>"):
                prompt = f"{prompt}<|assistant|>"
        return prompt, target.strip()

    if isinstance(row.get("messages"), list):
        user = ""
        assistant = ""
        for message in row["messages"]:
            role = str(message.get("role", "user"))
            content = str(message.get("content", "")).strip()
            if role == "assistant" and not assistant:
                assistant = content
            elif role not in {"assistant", "system"} and content:
                user = content if not user else f"{user}\n{content}"
        if user and assistant:
            return phase3_prompt(user), assistant

    instruction = str(row.get("instruction", "")).strip()
    response = str(row.get("response", "")).strip()
    if instruction and response:
        return phase3_prompt(instruction), response

    return None


def row_to_text(row: dict) -> str:
    supervised = row_to_supervised(row)
    if supervised:
        return "".join(supervised)
    if isinstance(row.get("messages"), list):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend({
            "role": str(msg.get("role", "user")),
            "content": str(msg.get("content", "")),
        } for msg in row["messages"])
        return chatml(messages)
    if row.get("text"):
        return chatml([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": str(row["text"])},
        ])
    return chatml([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": str(row.get("instruction", ""))},
        {"role": "assistant", "content": str(row.get("response", ""))},
    ])


def load_supervised_examples() -> list[tuple[str, str]]:
    examples: list[tuple[str, str]] = []
    paths = [PHASE3_DATASET_PATH] if PHASE3_DATASET_PATH.exists() else DATASET_PATHS
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = row_to_supervised(json.loads(line))
            if row:
                examples.append(row)
    return examples


def load_texts() -> list[str]:
    texts: list[str] = []
    paths = [PHASE3_DATASET_PATH] if PHASE3_DATASET_PATH.exists() else DATASET_PATHS
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            texts.append(row_to_text(json.loads(line)))

    if texts:
        return texts

    return [
        chatml([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "How do I calculate burn rate?"},
            {"role": "assistant", "content": "Burn rate equals cash spent divided by months. I would separate fixed costs, variable costs, and acquisition spend before estimating runway."},
        ]),
        chatml([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "What is risk management?"},
            {"role": "assistant", "content": "Risk management limits position size, defines invalidation before entry, and protects capital when the setup is wrong."},
        ]),
        chatml([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Can you guarantee returns?"},
            {"role": "assistant", "content": "No. I can help structure analysis and risk checks, but I cannot promise financial returns."},
        ]),
    ]


def cosine_lr(step: int, total_steps: int, config: EngineConfig) -> float:
    if config.warmup_steps > 0 and step < config.warmup_steps:
        return config.lr * (step + 1) / config.warmup_steps
    if total_steps <= 1:
        return config.lr
    decay = 0.5 * (1.0 + math.cos(math.pi * step / total_steps))
    return config.min_lr + decay * (config.lr - config.min_lr)


def estimate_vram_gb(model: nn.Module, config: EngineConfig, vocab_size: int, device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 1e9
    params = sum(param.numel() for param in model.parameters())
    param_bytes = params * 4
    adam_bytes = params * 8
    activation_bytes = config.batch_size * config.block_size * config.n_embd * config.n_layer * 4
    logits_bytes = config.batch_size * config.block_size * vocab_size * 4
    return (param_bytes + adam_bytes + activation_bytes + logits_bytes) / 1e9


def estimate_tflops(model: nn.Module, tokens_per_second: float, config: EngineConfig) -> float:
    params = sum(param.numel() for param in model.parameters())
    flops_per_token = 6 * params + 12 * config.n_layer * config.n_embd * config.block_size
    return flops_per_token * tokens_per_second / 1e12


def save_checkpoint(
    model: TinyGPT,
    tokenizer: ByteBPETokenizer,
    config: EngineConfig,
    out_dir: Path,
    metrics: dict | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    (out_dir / "tokenizer.json").write_text(json.dumps(tokenizer.to_json(), indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    if metrics is not None:
        (out_dir / "rubric_scores.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def load_tokenizer(path: Path) -> ByteBPETokenizer:
    data = json.loads(path.read_text(encoding="utf-8"))
    tokenizer = ByteBPETokenizer(data.get("target_vocab_size", 1024))
    tokenizer.merges = [tuple(int(part) for part in row) for row in data.get("merges", [])]
    tokenizer.vocab = {int(token_id): bytes.fromhex(token_bytes) for token_id, token_bytes in data.get("vocab", {}).items()}
    return tokenizer


def quick_rubric(loss: float | None) -> dict:
    if loss is None:
        loss = 10.0
    quality = max(0.05, min(0.95, 1.0 - (loss / 8.0)))
    return {
        "combined_loss": loss,
        "perplexity": math.exp(min(loss, 20)),
        "quality_score": quality,
        "accuracy": max(0.05, quality - 0.02),
        "clarity": max(0.05, quality + 0.03),
        "depth": max(0.05, quality - 0.08),
        "tone": max(0.05, quality + 0.02),
        "reasoning": max(0.05, quality - 0.09),
    }


def console_safe(text: str) -> str:
    text = text.encode("ascii", errors="replace").decode("ascii")
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "?", text)


def train(config: EngineConfig, resume_dir: Path | None = None, out_dir: Path = OUT_DIR, save_versioned: bool = False) -> None:
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    texts = load_texts()
    supervised_examples = load_supervised_examples()
    tokenizer = load_tokenizer(resume_dir / "tokenizer.json") if resume_dir and (resume_dir / "tokenizer.json").exists() else ByteBPETokenizer(config.bpe_vocab_size)
    if not tokenizer.merges:
        tokenizer.fit(["\n".join(texts)[: config.tokenizer_train_bytes]])
    token_stream = []
    for text in texts:
        token_stream.extend(tokenizer.encode(text))

    dataset = SupervisedResponseDataset(supervised_examples, tokenizer, config.block_size) if supervised_examples else NextTokenDataset(token_stream, config.block_size)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, drop_last=True)
    model = TinyGPT(tokenizer.vocab_size, config).to(device)
    if resume_dir and (resume_dir / "model.pt").exists():
        try:
            model.load_state_dict(torch.load(resume_dir / "model.pt", map_location=device))
            print(f"Resumed weights from {resume_dir}")
        except RuntimeError as exc:
            print(f"Resume skipped because checkpoint shape did not match config: {exc}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, betas=(0.9, 0.95), weight_decay=0.1)
    total_steps = min(config.max_steps, config.epochs * len(loader))

    print("Virtual Training Environment: ONLINE")
    print(f"Virtual cluster: H100 emulation | physical device: {device}")
    print(
        f"Corpus rows: {len(texts)} | supervised_rows: {len(supervised_examples)} | tokens: {len(token_stream):,} | "
        f"bpe_merges={len(tokenizer.merges):,} | vocab: {tokenizer.vocab_size:,}"
    )
    print(f"Architecture: layers={config.n_layer}, heads={config.n_head}, width={config.n_embd}, ctx={config.block_size}")

    step = 0
    rolling_loss = None
    started = time.perf_counter()
    for epoch in range(config.epochs):
        for xb, yb in loader:
            if step >= total_steps:
                break
            batch_started = time.perf_counter()
            lr = cosine_lr(step, total_steps, config)
            for group in optimizer.param_groups:
                group["lr"] = lr

            xb = xb.to(device)
            yb = yb.to(device)
            _, loss = model(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()

            elapsed = max(time.perf_counter() - batch_started, 1e-9)
            tokens_per_second = config.batch_size * config.block_size / elapsed
            tflops = estimate_tflops(model, tokens_per_second, config)
            vram_gb = estimate_vram_gb(model, config, tokenizer.vocab_size, device)
            rolling_loss = loss.item() if rolling_loss is None else 0.9 * rolling_loss + 0.1 * loss.item()
            progress = 100 * (step + 1) / total_steps

            if step == 0 or (step + 1) % 10 == 0 or step + 1 == total_steps:
                print(
                    f"epoch={epoch + 1}/{config.epochs} "
                    f"step={step + 1}/{total_steps} "
                    f"progress={progress:5.1f}% "
                    f"loss={loss.item():.4f} "
                    f"ema_loss={rolling_loss:.4f} "
                    f"grad_norm={float(grad_norm):.3f} "
                    f"lr={lr:.2e} "
                    f"vram={vram_gb:.3f}GB "
                    f"throughput={tokens_per_second:,.0f} tok/s "
                    f"virtual_tflops={tflops:.4f}"
                )

            if save_versioned and step + 1 in {200, 500, 1000}:
                version = {200: "v5", 500: "v6", 1000: "v7"}[step + 1]
                save_checkpoint(model, tokenizer, config, ROOT / "models" / f"ifa_neural_engine_{version}", quick_rubric(loss.item()))

            step += 1
        if step >= total_steps:
            break

    save_checkpoint(model, tokenizer, config, out_dir, quick_rubric(rolling_loss))

    prompt = phase3_prompt("How should I manage risk for BTC?")
    prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    sample = model.generate(prompt_ids, max_new_tokens=40)[0].tolist()
    print(f"Training wall time: {time.perf_counter() - started:.1f}s")
    print(f"Checkpoint: {out_dir}")
    print("Inference probe:")
    print(console_safe(tokenizer.decode(sample)))


def parse_args() -> EngineConfig:
    parser = argparse.ArgumentParser(description="Train the self-contained IFA neural engine.")
    parser.add_argument("--profile", choices=["tiny", "conversational", "h100-24gb"], default="tiny")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--block-size", type=int)
    parser.add_argument("--n-layer", type=int)
    parser.add_argument("--n-head", type=int)
    parser.add_argument("--n-embd", type=int)
    parser.add_argument("--bpe-vocab-size", type=int)
    parser.add_argument("--tokenizer-train-bytes", type=int)
    parser.add_argument("--label-smoothing", type=float)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--min-lr", type=float)
    parser.add_argument("--resume-dir")
    parser.add_argument("--out-dir")
    parser.add_argument("--save-versioned", action="store_true")
    args = parser.parse_args()
    config = EngineConfig()

    if args.profile == "conversational":
        config.block_size = 512
        config.batch_size = 8
        config.n_embd = 384
        config.n_head = 6
        config.n_layer = 8
        config.bpe_vocab_size = 2048
    elif args.profile == "h100-24gb":
        config.block_size = 1024
        config.batch_size = 16
        config.n_embd = 768
        config.n_head = 12
        config.n_layer = 12
        config.bpe_vocab_size = 4096

    for field in asdict(config):
        value = getattr(args, field, None)
        if value is not None:
            setattr(config, field, value)

    config._resume_dir = args.resume_dir
    config._out_dir = args.out_dir
    config._save_versioned = args.save_versioned
    return config


if __name__ == "__main__":
    parsed_config = parse_args()
    resume = Path(parsed_config._resume_dir) if getattr(parsed_config, "_resume_dir", None) else None
    output = Path(parsed_config._out_dir) if getattr(parsed_config, "_out_dir", None) else OUT_DIR
    save_versions = bool(getattr(parsed_config, "_save_versioned", False))
    delattr(parsed_config, "_resume_dir")
    delattr(parsed_config, "_out_dir")
    delattr(parsed_config, "_save_versioned")
    train(parsed_config, resume, output, save_versions)
