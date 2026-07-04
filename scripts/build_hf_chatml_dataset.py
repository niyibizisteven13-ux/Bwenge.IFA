"""
Build a free ChatML training dataset from Hugging Face datasets plus local Esoko data.

Examples:
    python scripts/build_hf_chatml_dataset.py --dataset timdettmers/openassistant-guanaco --split train --limit 2000
    python scripts/build_hf_chatml_dataset.py --dataset timdettmers/openassistant-guanaco --include-local
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable


SYSTEM_PROMPT = (
    "You are Esoko AI, a private SelfBrain assistant. "
    "You answer clearly, keep conversation context, use Markdown when useful, "
    "handle code and math carefully, and say when current facts need live verification."
)


def load_env_file(path: Path = Path(".env")) -> None:
    """Load simple KEY=VALUE rows without printing secrets."""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def configure_hf_token() -> bool:
    load_env_file()
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if not token:
        return False
    os.environ.setdefault("HF_TOKEN", token)
    os.environ.setdefault("HUGGINGFACE_HUB_TOKEN", token)
    return True


@dataclass
class DatasetStats:
    dataset: str
    split: str
    written: int = 0
    skipped: int = 0
    local_rows: int = 0
    output: str = ""


def clean_text(value: Any) -> str:
    text = str(value or "").replace("\x00", " ")
    text = re.sub(r"\s+\n", "\n", text)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def chatml(user: str, assistant: str, system: str = SYSTEM_PROMPT) -> str:
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{clean_text(user)}<|im_end|>\n"
        f"<|im_start|>assistant\n{clean_text(assistant)}<|im_end|>"
    )


def passes_quality(text: str, min_chars: int, max_chars: int) -> bool:
    if len(text) < min_chars or len(text) > max_chars:
        return False
    lowered = text.lower()
    if any(bad in lowered for bad in ["lorem ipsum", "as an ai language model, i cannot browse"]):
        return False
    return True


def split_guanaco_text(raw: str) -> tuple[str, str] | None:
    text = clean_text(raw)
    # Guanaco/OpenAssistant style often uses ### Human / ### Assistant.
    parts = re.split(r"###\s*(Human|Assistant)\s*:\s*", text, flags=re.I)
    if len(parts) >= 5:
        user = clean_text(parts[2])
        assistant = clean_text(parts[4])
        if user and assistant:
            return user, assistant

    # Fallback for already-chat-like text.
    match = re.search(r"(?:user|human)\s*:\s*(.+?)(?:assistant)\s*:\s*(.+)", text, flags=re.I | re.S)
    if match:
        return clean_text(match.group(1)), clean_text(match.group(2))
    return None


def messages_to_pair(messages: Any) -> tuple[str, str] | None:
    if not isinstance(messages, list):
        return None
    user = ""
    assistant = ""
    for message in messages:
        role = str(message.get("role", "")).lower() if isinstance(message, dict) else ""
        content = clean_text(message.get("content", "")) if isinstance(message, dict) else ""
        if role in {"user", "human"} and content and not user:
            user = content
        elif role in {"assistant", "gpt"} and content and not assistant:
            assistant = content
        if user and assistant:
            return user, assistant
    return None


def row_to_pair(row: dict[str, Any]) -> tuple[str, str] | None:
    if "messages" in row:
        pair = messages_to_pair(row["messages"])
        if pair:
            return pair

    for user_key, assistant_key in [
        ("prompt", "completion"),
        ("instruction", "output"),
        ("question", "answer"),
        ("input", "output"),
    ]:
        if user_key in row and assistant_key in row:
            user = clean_text(row[user_key])
            assistant = clean_text(row[assistant_key])
            if user and assistant:
                return user, assistant

    if "text" in row:
        return split_guanaco_text(row["text"])
    return None


def iter_local_pairs(root: Path) -> Iterable[tuple[str, str]]:
    for path in [
        root / "training_data" / "ifa_instruction_dataset.jsonl",
        root / "training_data" / "selfbrain_rich_instruction_dataset.jsonl",
        root / "training_data" / "ifa_business_vault.jsonl",
        root / "data" / "raw" / "conversation_learnings.jsonl",
    ]:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                pair = row_to_pair(row)
                if pair:
                    yield pair


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="timdettmers/openassistant-guanaco")
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--output", default="training_data/free_chatml_dataset.jsonl")
    parser.add_argument("--include-local", action="store_true")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--allow-partial", action="store_true", default=True)
    parser.add_argument("--min-chars", type=int, default=80)
    parser.add_argument("--max-chars", type=int, default=12000)
    args = parser.parse_args()
    has_hf_token = configure_hf_token()
    if has_hf_token:
        print("HF token detected from environment/.env; authenticated Hub requests enabled.")

    load_dataset = None
    if not args.local_only:
        try:
            from datasets import load_dataset as hf_load_dataset
            load_dataset = hf_load_dataset
        except ImportError:
            print("Missing optional dependency: datasets")
            print("Install it with: pip install datasets")
            return 2

    root = Path.cwd()
    out_path = root / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats = DatasetStats(dataset=args.dataset, split=args.split, output=str(out_path))

    with out_path.open("w", encoding="utf-8") as out:
        if load_dataset is not None:
            try:
                dataset = load_dataset(args.dataset, split=args.split, streaming=True)
                for row in dataset:
                    if stats.written >= args.limit:
                        break
                    pair = row_to_pair(dict(row))
                    if not pair:
                        stats.skipped += 1
                        continue
                    user, assistant = pair
                    text = chatml(user, assistant)
                    if not passes_quality(text, args.min_chars, args.max_chars):
                        stats.skipped += 1
                        continue
                    out.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                    stats.written += 1
            except Exception as error:
                if not args.allow_partial and not args.include_local:
                    raise
                print(f"Hugging Face stream failed; continuing with local rows. Error: {error}")

        if args.include_local or args.local_only:
            for user, assistant in iter_local_pairs(root):
                text = chatml(user, assistant)
                if passes_quality(text, args.min_chars, args.max_chars):
                    out.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                    stats.local_rows += 1

    meta_path = out_path.with_name(out_path.stem + "_meta.json")
    meta_path.write_text(json.dumps(asdict(stats), indent=2), encoding="utf-8")
    print(json.dumps(asdict(stats), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
