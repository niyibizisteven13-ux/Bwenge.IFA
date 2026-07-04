import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "training_data" / "ifa_instruction_dataset.jsonl"
QUANT_DATASET = ROOT / "data" / "processed" / "ifa_quant_train.jsonl"


def load_rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    rows = load_rows(DATASET) + load_rows(QUANT_DATASET)
    print("IFA Training Quality Studio")
    print("=" * 32)
    print(f"Total rows: {len(rows)}")
    joined = "\n".join(json.dumps(row) for row in rows).lower()
    for label, keywords in {
        "Risk": ["risk", "1-2%", "position size"],
        "Compliance": ["compliance", "licensed", "legal", "guarantee", "privacy"],
        "Technical": ["ema", "sma", "rsi"],
        "Market 2026": ["btc", "eth", "may 2026"],
        "Business": ["business", "customer", "revenue", "cashflow"],
        "Persona": ["hello", "thanks", "stressed", "worried", "friendly", "coffee"],
    }.items():
        count = sum(joined.count(keyword) for keyword in keywords)
        print(f"{label}: {count}")
    print("\nFor a browser dashboard later, install streamlit and replace this standard-library fallback.")


if __name__ == "__main__":
    main()
