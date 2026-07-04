import csv
import json
import os


def log_market_history():
    source_file = "data/local_market.json"
    history_file = "data/market_history.csv"

    if not os.path.exists(source_file):
        print("No market data to log. Run npm run market:update first.")
        return

    with open(source_file, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    os.makedirs("data", exist_ok=True)
    file_exists = os.path.isfile(history_file)

    fieldnames = ["last_updated", "btc_price", "eth_price", "macro_rsi", "200_ema", "current_trend"]
    with open(history_file, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({field: data.get(field, "") for field in fieldnames})

    print(f"History updated: {data.get('last_updated')} logged to {history_file}.")


if __name__ == "__main__":
    log_market_history()
