"""
IFA self-contained starter trainer.

This is not a hosted AI API and it does not download any outside model.
It builds a tiny local word-transition brain from synthetic_financial_cot.jsonl
so you can practice the training loop step by step before moving to a larger
from-scratch neural model.

Run from the ifa_blueprint folder:

    python train_local.py
"""

import json
import os
import random
import re
from collections import defaultdict


DATASET = "synthetic_financial_cot.jsonl"
MODEL_OUT = "ifa_tiny_brain.json"


def tokens(text):
    return re.findall(r"[A-Za-z0-9$.,:%-]+|[^\sA-Za-z0-9]", text.lower())


def read_training_text():
    if not os.path.exists(DATASET):
        raise FileNotFoundError(f"{DATASET} not found. Add examples in the app Training Lab first.")

    rows = []
    with open(DATASET, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            rows.append(item.get("text", ""))
    return rows


def train_bigram_model(rows):
    model = defaultdict(lambda: defaultdict(int))
    starts = defaultdict(int)

    for row in rows:
        words = tokens(row)
        if not words:
            continue
        starts[words[0]] += 1
        for current_word, next_word in zip(words, words[1:]):
            model[current_word][next_word] += 1

    return {
        "type": "ifa_tiny_bigram_brain",
        "description": "Educational from-zero local language model trained only on IFA JSONL examples.",
        "starts": dict(starts),
        "transitions": {word: dict(next_words) for word, next_words in model.items()},
    }


def weighted_choice(weight_map):
    total = sum(weight_map.values())
    pick = random.randint(1, total)
    running = 0
    for word, weight in weight_map.items():
        running += weight
        if running >= pick:
            return word
    return next(iter(weight_map))


def sample(model, max_words=70):
    if not model["starts"]:
        return ""

    word = weighted_choice(model["starts"])
    output = [word]

    for _ in range(max_words - 1):
        choices = model["transitions"].get(word)
        if not choices:
            break
        word = weighted_choice(choices)
        output.append(word)

    return " ".join(output)


def main():
    rows = read_training_text()
    model = train_bigram_model(rows)

    with open(MODEL_OUT, "w", encoding="utf-8") as handle:
        json.dump(model, handle, indent=2)

    print(f"Trained local IFA tiny brain on {len(rows)} examples.")
    print(f"Saved model to {MODEL_OUT}.")
    print("Sample output:")
    print(sample(model))


if __name__ == "__main__":
    main()
