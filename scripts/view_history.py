import csv
import os


def view_history():
    history_file = "data/market_history.csv"
    if not os.path.exists(history_file):
        print("No market history yet. Run npm run market:history after updating local market data.")
        return

    with open(history_file, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        print("Market history is empty.")
        return

    for row in rows[-10:]:
        print(
            f"{row['last_updated']} | BTC ${row['btc_price']} | ETH ${row['eth_price']} | "
            f"RSI {row['macro_rsi']} | 200 EMA ${row['200_ema']} | {row['current_trend']}"
        )


if __name__ == "__main__":
    view_history()
