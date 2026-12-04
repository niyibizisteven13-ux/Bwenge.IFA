"""Continue a TinyGPT checkpoint on English, Kinyarwanda and French instructions."""
import argparse
import json
import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from finance_baseline import evaluate
from neural_engine_train import ROOT, EngineConfig, SupervisedResponseDataset, TinyGPT, load_tokenizer, save_checkpoint


def corpus():
    pairs, tests = [], []
    for line in (ROOT / "benchmarks/trilingual/prompts.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        lang, topic, answer, first, second, held_out = line.split("|")
        prefixes = {
            "en": ("", "Please answer: ", "My question is: "),
            "rw": ("", "Nsubiza: ", "Ikibazo cyanjye ni iki: "),
            "fr": ("", "Réponds : ", "Ma question est la suivante : "),
        }
        for prompt in (first, second):
            pairs.extend((prefix + prompt, answer) for prefix in prefixes[lang])
        tests.append((lang, topic, held_out, answer))
    if {q.casefold() for q, _ in pairs} & {q.casefold() for _, _, q, _ in tests}:
        raise ValueError("Test prompt also occurs in training")
    return pairs, tests


def final_probes(tests):
    answers = {(lang, topic): answer for lang, topic, _, answer in tests}
    probes = []
    for line in (ROOT / "benchmarks/trilingual/final_probes.txt").read_text(encoding="utf-8").splitlines():
        lang, topic, prompt = line.split("|")
        probes.append((lang, topic, prompt, answers[lang, topic]))
    return probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    pairs, tests = corpus()
    torch.set_num_threads(2)
    config = EngineConfig(**json.loads((args.source / "config.json").read_text()))
    torch.manual_seed(config.seed)
    tokenizer = load_tokenizer(args.source / "tokenizer.json")
    model = TinyGPT(tokenizer.vocab_size, config)
    model.load_state_dict(torch.load(args.source / "model.pt", map_location="cpu", weights_only=True))
    dataset = SupervisedResponseDataset(pairs, tokenizer, config.block_size)
    batches = DataLoader(dataset, batch_size=12, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for epoch in range(160):
        total = 0.0
        for x, y in batches:
            end = int((y != -100).nonzero()[:, 1].max()) + 1
            optimizer.zero_grad()
            _, loss = model(x[:, :end], y[:, :end])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch + 1}/160, mean batch loss {total / len(batches):.4f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / "checkpoint"
        save_checkpoint(model, tokenizer, config, staged)
        report = evaluate(staged, tests, len(pairs))
        report["final_probes"] = evaluate(staged, final_probes(tests), len(pairs))["predictions"]
        report.update(epochs=160, learning_rate=0.001, batch_size=12)
        for lang in ("en", "rw", "fr"):
            cases = [p for p in report["predictions"] if p["language"] == lang]
            print(lang, sum(p["exact_match"] for p in cases), "/", len(cases))
        (staged / "evaluation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        staged.rename(args.output)


if __name__ == "__main__":
    main()
