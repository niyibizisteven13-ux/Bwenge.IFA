import fs from "fs";

const sample = {
  last_updated: "2026-05-21",
  btc_price: 82400,
  eth_price: 2450,
  macro_rsi: 62,
  "200_ema": 72500,
  current_trend: "Bullish"
};

fs.mkdirSync("data", { recursive: true });
fs.writeFileSync("data/local_market.json", `${JSON.stringify(sample, null, 2)}\n`);

const historyFile = "data/market_history.csv";
const fields = ["last_updated", "btc_price", "eth_price", "macro_rsi", "200_ema", "current_trend"];
const exists = fs.existsSync(historyFile);
const row = fields.map(field => String(sample[field] ?? "")).join(",");
fs.appendFileSync(historyFile, `${exists ? "" : `${fields.join(",")}\n`}${row}\n`);

console.log("Simulation complete. Local market data and history were updated.");
