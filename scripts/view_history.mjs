import fs from "fs";

const historyFile = "data/market_history.csv";

if (!fs.existsSync(historyFile)) {
  console.log("No market history yet. Run npm run market:history after updating local market data.");
  process.exit(0);
}

const lines = fs.readFileSync(historyFile, "utf-8").split(/\r?\n/).filter(Boolean);
const headers = lines[0].split(",");
const rows = lines.slice(1).slice(-10).map(line => Object.fromEntries(line.split(",").map((value, index) => [headers[index], value])));

for (const row of rows) {
  console.log(`${row.last_updated} | BTC $${row.btc_price} | ETH $${row.eth_price} | RSI ${row.macro_rsi} | 200 EMA $${row["200_ema"]} | ${row.current_trend}`);
}
