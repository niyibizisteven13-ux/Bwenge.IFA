import fs from "fs";

const sourceFile = "data/local_market.json";
const historyFile = "data/market_history.csv";
const fields = ["last_updated", "btc_price", "eth_price", "macro_rsi", "200_ema", "current_trend"];

if (!fs.existsSync(sourceFile)) {
  console.log("No market data to log. Run npm run market:update first.");
  process.exit(0);
}

const data = JSON.parse(fs.readFileSync(sourceFile, "utf-8"));
fs.mkdirSync("data", { recursive: true });

const exists = fs.existsSync(historyFile);
const row = fields.map(field => String(data[field] ?? "")).join(",");
fs.appendFileSync(historyFile, `${exists ? "" : `${fields.join(",")}\n`}${row}\n`);
console.log(`History updated: ${data.last_updated} logged to ${historyFile}.`);
