import datetime
import json
import os


def update_market_data():
    print("--- IFA Local Market Data Updater ---")
    print("Enter the latest real-world figures below.")

    try:
        btc = float(input("BTC Price ($): "))
        eth = float(input("ETH Price ($): "))
        rsi = float(input("Current RSI (0-100): "))
        ema_200 = float(input("200-Day EMA ($): "))
        trend = input("Market Trend (Bullish/Bearish): ").strip() or "Unknown"

        data = {
            "last_updated": str(datetime.date.today()),
            "btc_price": btc,
            "eth_price": eth,
            "macro_rsi": rsi,
            "200_ema": ema_200,
            "current_trend": trend,
        }

        os.makedirs("data", exist_ok=True)
        with open("data/local_market.json", "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)

        print(f"\nSuccess. Local brain synced to {data['last_updated']}.")
    except ValueError:
        print("\nError: Please enter numbers for prices, RSI, and EMA.")


if __name__ == "__main__":
    update_market_data()
