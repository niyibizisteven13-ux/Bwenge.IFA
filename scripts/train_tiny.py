import json
import re
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUTS = [
    ROOT / "training_data" / "ifa_instruction_dataset.jsonl",
    ROOT / "data" / "processed" / "ifa_quant_train.jsonl",
    ROOT / "ifa_brain" / "quant_rules.jsonl",
]
OUT_DIR = ROOT / "models" / "ifa_brain_v1"
OUT_FILE = OUT_DIR / "tiny_brain.json"


def tokens(text):
    return re.findall(r"[A-Za-z0-9$.,:%-]+|[^\sA-Za-z0-9]", text.lower())


def row_text(row):
    if "messages" in row:
        return " ".join(message.get("content", "") for message in row["messages"])
    return f"{row.get('instruction', '')} {row.get('response', '')}"


def load_rows():
    rows = []
    for path in INPUTS:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def train(rows):
    starts = defaultdict(int)
    transitions = defaultdict(lambda: defaultdict(int))
    keyword_index = defaultdict(list)

    for row in rows:
        text = row_text(row)
        words = tokens(text)
        if not words:
            continue
        starts[words[0]] += 1
        for current, nxt in zip(words, words[1:]):
            transitions[current][nxt] += 1

        lowered = text.lower()
        for keyword in ["ema", "sma", "rsi", "btc", "eth", "aapl", "risk", "200-day", "overbought"]:
            if keyword in lowered:
                keyword_index[keyword].append(text[:500])

    return {
        "type": "ifa_cpu_tiny_quant_brain",
        "rows": len(rows),
        "starts": dict(starts),
        "transitions": {word: dict(next_words) for word, next_words in transitions.items()},
        "keyword_index": dict(keyword_index),
    }


def main():
    rows = load_rows()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = train(rows)
    OUT_FILE.write_text(json.dumps(model, indent=2), encoding="utf-8")
    print(f"Trained tiny CPU brain on {len(rows)} rows.")
    print(f"Saved {OUT_FILE}")


if __name__ == "__main__":
    main()
