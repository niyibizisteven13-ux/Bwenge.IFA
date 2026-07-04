import json
import os
import subprocess
import sys


def main():
    os.makedirs("data", exist_ok=True)
    sample = {
        "last_updated": "2026-05-21",
        "btc_price": 82400,
        "eth_price": 2450,
        "macro_rsi": 62,
        "200_ema": 72500,
        "current_trend": "Bullish",
    }
    with open("data/local_market.json", "w", encoding="utf-8") as handle:
        json.dump(sample, handle, indent=2)

    subprocess.run([sys.executable, "scripts/market_history.py"], check=True)
    print("Simulation complete. Local market data and history were updated.")


if __name__ == "__main__":
    main()
