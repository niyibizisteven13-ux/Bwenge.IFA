import fs from "fs";

const path = "data/market_history.csv";

function analyzeMarketHistory() {
  if (!fs.existsSync(path)) {
    return "No market history found. Run npm run market:simulate or npm run market:sync first.";
  }

  const lines = fs.readFileSync(path, "utf-8").split(/\r?\n/).filter(Boolean);
  if (lines.length < 2) return "Market history is empty.";

  const headers = lines[0].split(",");
  const rows = lines.slice(1).slice(-3).map(line => Object.fromEntries(line.split(",").map((value, index) => [headers[index], value])));
  const aboveEma = rows.map(row => Number(row.btc_price) >= Number(row["200_ema"]));
  const rsiValues = rows.map(row => Number(row.macro_rsi));

  const stance = aboveEma.every(Boolean)
    ? "Bullish conviction improves because BTC is above the 200-day EMA across the recent logs."
    : aboveEma.some(Boolean)
      ? "Mixed trend. BTC has not stayed consistently above the 200-day EMA."
      : "Defensive trend. BTC is below the 200-day EMA in recent logs.";

  const rsiDirection = rsiValues.length >= 2 && rsiValues.at(-1) > rsiValues[0] ? "rising" : "flat or falling";
  return `${stance} RSI is ${rsiDirection}. Keep risk capped at 1-2% and verify cash runway before adding exposure.`;
}

console.log(analyzeMarketHistory());
