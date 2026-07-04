import csv
import os


def load_history(path="data/market_history.csv"):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def analyze_market_history(path="data/market_history.csv"):
    rows = load_history(path)
    if len(rows) < 1:
        return "No market history found. Run npm run market:simulate or npm run market:sync first."

    recent = rows[-3:]
    above_ema = []
    rsi_values = []

    for row in recent:
        btc = float(row.get("btc_price", 0) or 0)
        ema = float(row.get("200_ema", 0) or 0)
        rsi = float(row.get("macro_rsi", 0) or 0)
        above_ema.append(btc >= ema)
        rsi_values.append(rsi)

    if all(above_ema):
        stance = "Bullish conviction improves because BTC is above the 200-day EMA across the recent logs."
    elif any(above_ema):
        stance = "Mixed trend. BTC has not stayed consistently above the 200-day EMA."
    else:
        stance = "Defensive trend. BTC is below the 200-day EMA in recent logs."

    rsi_direction = "rising" if len(rsi_values) >= 2 and rsi_values[-1] > rsi_values[0] else "flat or falling"
    return f"{stance} RSI is {rsi_direction}. Keep risk capped at 1-2% and verify cash runway before adding exposure."


if __name__ == "__main__":
    print(analyze_market_history())
