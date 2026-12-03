"""Continue bilingual finance training from a baseline checkpoint."""
import argparse
import json
import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from finance_baseline import evaluate, examples
from neural_engine_train import EngineConfig, SupervisedResponseDataset, TinyGPT, load_tokenizer, save_checkpoint


def continuation_rows():
    # Keep every original test revenue outside the training corpus.
    held_out = {13, 19, 25}
    rows = []
    for revenue in range(10, 41):
        if revenue in held_out:
            continue
        for cost in range(1, 10):
            sales, expenses, profit = revenue * 1000, cost * 1000, (revenue - cost) * 1000
            rows.extend([
                (f"Sales {sales} RWF. Costs {expenses} RWF. Explain the profit.",
                 f"Profit is {profit} RWF because sales minus costs equals profit."),
                (f"Nacuruje {sales} RWF. Ikiguzi cyose ni {expenses} RWF. Sobanura inyungu.",
                 f"Inyungu ni {profit} RWF kuko dukura ikiguzi mu mafaranga yavuye mu bucuruzi."),
            ])
        rows.extend([(f"Sales {sales} RWF. What was my profit?", "How much were your costs?"),
                     (f"Nacuruje {sales} RWF. Inyungu ni angahe?", "Ikiguzi cyose cyari angahe?")])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=16)
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1:
        parser.error("Choose a new output directory and a positive epoch count.")
    torch.set_num_threads(2)
    config = EngineConfig(**json.loads((args.source / "config.json").read_text()))
    torch.manual_seed(config.seed)
    tokenizer = load_tokenizer(args.source / "tokenizer.json")
    model = TinyGPT(tokenizer.vocab_size, config)
    model.load_state_dict(torch.load(args.source / "model.pt", map_location="cpu", weights_only=True))
    pairs = continuation_rows()
    assert {q for q, _ in pairs}.isdisjoint(q for _, _, q, _ in examples("test"))
    dataset = SupervisedResponseDataset(pairs, tokenizer, config.block_size)
    batches = DataLoader(dataset, batch_size=16, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0008)
    for epoch in range(args.epochs):
        total_loss = 0
        for x, y in batches:
            # Right padding has no effect on causal attention or response loss.
            length = (y != -100).nonzero()[:, 1].max().item() + 1
            optimizer.zero_grad()
            _, loss = model(x[:, :length], y[:, :length])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}/{args.epochs}   mean batch loss {total_loss / len(batches):.4f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staging = Path(tmp) / "checkpoint"
        save_checkpoint(model, tokenizer, config, staging)
        report = evaluate(staging)
        report.update(training_examples=len(pairs), continuation_epochs=args.epochs,
                      initialization="baseline checkpoint weights; fresh AdamW optimizer")
        (staging / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        staging.rename(args.output)
    print(json.dumps(report["scores"], indent=2))


if __name__ == "__main__":
    main()
