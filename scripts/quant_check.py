def mean(values):
    return sum(values) / len(values)


def ema(values, period):
    if len(values) < period:
        return mean(values)
    alpha = 2 / (period + 1)
    result = values[0]
    for price in values[1:]:
        result = (price * alpha) + (result * (1 - alpha))
    return result


def check_risk_setup(prices, current_rsi):
    if len(prices) < 4:
        return "NO SETUP: Add more price history before evaluating SMA, EMA, or RSI."

    sma_window = prices[-20:] if len(prices) >= 20 else prices
    sma_20 = mean(sma_window)
    ema_9 = ema(prices[-9:], 9)
    ema_21 = ema(prices[-21:] if len(prices) >= 21 else prices, 21)
    latest = prices[-1]

    if current_rsi > 70:
        return "CAUTION: Overbought (RSI > 70). Avoid new long entries or wait for a pullback."

    if latest > sma_20 and ema_9 > ema_21 and 30 < current_rsi < 70:
        return "BULLISH SETUP: Price is above 20-SMA, 9-EMA is above 21-EMA, and RSI is healthy. Limit risk to 1-2%."

    if latest < sma_20 or ema_9 < ema_21:
        return "NO SETUP: Price or EMA structure is bearish. Wait for trend confirmation."

    return "NEUTRAL SETUP: Conditions are mixed. Reduce size or wait for confirmation."


if __name__ == "__main__":
    print(check_risk_setup([78000, 79000, 80000, 81000], 65))
