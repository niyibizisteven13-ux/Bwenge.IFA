from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FILES = [
    ROOT / "training_data" / "phase3_sft_dataset.jsonl",
]


def main() -> None:
    total = valid = echo = leakage = short = 0
    missing = []
    for path in FILES:
        if not path.exists():
            missing.append(str(path.relative_to(ROOT)))
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            total += 1
            row = json.loads(line)
            inp = str(row.get("input", ""))
            tgt = str(row.get("target", ""))
            answer = tgt.replace("<|assistant|>", "").strip()
            if len(answer) < 8:
                short += 1
                continue
            if tgt[:25].lower() in inp.lower():
                echo += 1
                continue
            if any(token in tgt.lower() for token in ["<|system|>", "<|user|>"]):
                leakage += 1
                continue
            valid += 1
    print(f"Total: {total} | Valid: {valid} | Echo: {echo} | Leakage: {leakage} | Short: {short}")
    if missing:
        print("Missing:", ", ".join(missing))
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "gpt2_dataset_audit.json").write_text(json.dumps({
        "total": total,
        "valid": valid,
        "echo": echo,
        "leakage": leakage,
        "short": short,
        "missing": missing,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
