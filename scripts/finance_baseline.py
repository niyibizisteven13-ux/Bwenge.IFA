"""Train and evaluate the IFA Transformer on a small bilingual finance task."""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from neural_engine_train import (
    ROOT, ByteBPETokenizer, EngineConfig, SupervisedResponseDataset,
    TinyGPT, load_tokenizer, save_checkpoint,
)


def examples(split):
    # Hold out entire revenue values across both languages and all tasks.
    revenues = range(10, 31, 2) if split == "train" else (13, 19, 25)
    rows = []
    for revenue in revenues:
        sales = revenue * 1000
        for lang in ("en", "rw"):
            for cost in (3000, 6000, 9000):
                if lang == "en":
                    question = f"Sales {sales} RWF. Costs {cost} RWF. Explain the profit."
                    answer = f"Profit is {sales - cost} RWF because sales minus costs equals profit."
                else:
                    question = f"Nacuruje {sales} RWF. Ikiguzi cyose ni {cost} RWF. Sobanura inyungu."
                    answer = f"Inyungu ni {sales - cost} RWF kuko dukura ikiguzi mu mafaranga yavuye mu bucuruzi."
                rows.append((lang, "profit", question, answer))
            if lang == "en":
                question = f"Sales {sales} RWF. What was my profit?"
                answer = "How much were your costs?"
            else:
                question = f"Nacuruje {sales} RWF. Inyungu ni angahe?"
                answer = "Ikiguzi cyose cyari angahe?"
            rows.append((lang, "missing_cost", question, answer))
    return rows


def train(directory):
    config = EngineConfig(block_size=128, n_layer=2, n_head=4, n_embd=64,
                          batch_size=8, epochs=30, bpe_vocab_size=384, lr=0.002)
    torch.manual_seed(config.seed)
    pairs = [(q, a) for _, _, q, a in examples("train")]
    tokenizer = ByteBPETokenizer(config.bpe_vocab_size)
    tokenizer.fit([text for pair in pairs for text in pair])
    dataset = SupervisedResponseDataset(pairs, tokenizer, config.block_size)
    batches = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    model = TinyGPT(tokenizer.vocab_size, config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    for _ in range(config.epochs):
        for tokens, labels in batches:
            optimizer.zero_grad()
            _, loss = model(tokens, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
    save_checkpoint(model, tokenizer, config, directory)


@torch.inference_mode()
def reply(model, tokenizer, prompt):
    ids = tokenizer.encode(prompt)
    generated = []
    for _ in range(model.config.block_size):
        logits, _ = model(torch.tensor([ids[-model.config.block_size:]]))
        token = logits[0, -1].argmax().item()
        if token == tokenizer.special_tokens["<eos>"]:
            break
        generated.append(token)
        ids.append(token)
    return tokenizer.decode(generated)


@torch.inference_mode()
def evaluate(directory, cases=None, training_examples=None):
    config = EngineConfig(**json.loads((directory / "config.json").read_text()))
    tokenizer = load_tokenizer(directory / "tokenizer.json")
    model = TinyGPT(tokenizer.vocab_size, config)
    model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    results = []
    totals, passed = Counter(), Counter()
    for lang, task, prompt, expected in (examples("test") if cases is None else cases):
        actual = reply(model, tokenizer, prompt)
        correct = actual.strip().casefold() == expected.strip().casefold()
        key = f"{lang}/{task}"
        totals[key] += 1
        passed[key] += correct
        results.append(dict(language=lang, task=task, prompt=prompt, expected=expected,
                            actual=actual, exact_match=correct))
    return {"torch_version": str(torch.__version__), "seed": config.seed,
            "training_examples": len(examples("train")) if training_examples is None else training_examples,
            "scores": {k: {"correct": passed[k], "total": n} for k, n in totals.items()},
            "predictions": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "evaluate"))
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "finance_baseline")
    args = parser.parse_args()
    torch.set_num_threads(1)
    directory = args.checkpoint.resolve()
    if args.mode == "run":
        if directory.exists():
            parser.error("Checkpoint exists. Use evaluate or choose a fresh --checkpoint path.")
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
            staging = Path(tmp) / "checkpoint"
            train(staging)
            report = evaluate(staging)
            (staging / "evaluation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            staging.rename(directory)
    else:
        report = evaluate(directory)
    print(json.dumps(report["scores"], indent=2))


if __name__ == "__main__":
    main()
