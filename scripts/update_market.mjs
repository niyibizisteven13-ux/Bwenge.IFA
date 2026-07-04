import fs from "fs";
import readline from "readline";

const rl = readline.createInterface({ input: process.stdin, output: process.stdout });

function ask(question) {
  return new Promise(resolve => rl.question(question, resolve));
}

async function main() {
  console.log("--- IFA Local Market Data Updater ---");
  const btc = Number(await ask("BTC Price ($): "));
  const eth = Number(await ask("ETH Price ($): "));
  const rsi = Number(await ask("Current RSI (0-100): "));
  const ema200 = Number(await ask("200-Day EMA ($): "));
  const trend = String(await ask("Market Trend (Bullish/Bearish): ")).trim() || "Unknown";
  rl.close();

  if (![btc, eth, rsi, ema200].every(Number.isFinite)) {
    console.log("Error: Please enter numbers for prices, RSI, and EMA.");
    process.exit(1);
  }

  const data = {
    last_updated: new Date().toISOString().slice(0, 10),
    btc_price: btc,
    eth_price: eth,
    macro_rsi: rsi,
    "200_ema": ema200,
    current_trend: trend
  };

  fs.mkdirSync("data", { recursive: true });
  fs.writeFileSync("data/local_market.json", `${JSON.stringify(data, null, 2)}\n`);
  console.log(`Success. Local brain synced to ${data.last_updated}.`);
}

main();
