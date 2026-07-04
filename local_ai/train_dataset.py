from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRAINING_DATA = ROOT / "training_data"
APP_DATASET = ROOT / "ifa_blueprint" / "synthetic_financial_cot.jsonl"


def merge_datasets():
    APP_DATASET.parent.mkdir(exist_ok=True)
    lines = []
    for path in TRAINING_DATA.glob("*.jsonl"):
        lines.extend(path.read_text(encoding="utf-8").splitlines())

    existing = set(APP_DATASET.read_text(encoding="utf-8").splitlines()) if APP_DATASET.exists() else set()
    with APP_DATASET.open("a", encoding="utf-8") as handle:
        for line in lines:
            if line.strip() and line not in existing:
                handle.write(line + "\n")

    return len(lines)


if __name__ == "__main__":
    print(f"Merged {merge_datasets()} local training rows.")
