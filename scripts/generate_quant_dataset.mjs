import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const outputPath = path.join(root, "data", "processed", "ifa_quant_train.jsonl");

const baseRows = [
  ["What is the primary rule for EMA crossovers?", "Look for the Golden Cross, where the 9-EMA crosses above the 21-EMA, for bullish entries and the Death Cross, where the 9-EMA falls below the 21-EMA, for bearish exits. Always confirm with the 200-period EMA."],
  ["How do I set risk limits for BTC trades?", "Never risk more than 1-2% of total capital on a single BTC trade. Use a stop-loss placed about 1 ATR below entry to protect against May 2026 volatility."],
  ["What does an RSI of 75 indicate for Ethereum?", "An RSI of 75 for ETH indicates overbought territory. Momentum may be strong, but wait for a retracement toward the 20-SMA before entering to preserve reward-to-risk."],
  ["Why is the 200-day EMA critical in May 2026?", "The 200-day EMA near $72,000 is the macro line in the sand for the May 2026 BTC scenario. As long as BTC holds above it, the structural trend remains bullish despite local volatility."],
  ["How should I interpret a flat RSI during a price breakout?", "A flat RSI during a breakout suggests hidden divergence or weak momentum support. Treat this as a higher-risk setup and wait for confirmation from volume or OBV before entry."],
  ["Explain the interaction between RSI and the 9-EMA.", "If price is riding the 9-EMA upward but RSI begins to fall, momentum divergence may be forming. Tighten stops or take partial profits instead of adding risk."],
  ["What is the support level for ETH in late May 2026?", "In the May 2026 scenario, ETH has support between $2,100 and $2,250. A break below the 50-day SMA weakens the short-term bullish thesis."],
  ["How do I calculate a risk-adjusted position size?", "Position size equals Account Risk Amount divided by Entry Price minus Stop Loss Price. This caps the loss at the defined 1-2% risk limit if the stop is hit."],
  ["What is the May 2026 outlook for AAPL based on EMAs?", "In the May 2026 scenario, AAPL requires caution because of seasonal Sell in May behavior. Prefer risk-on setups only after structural resistance breaks and EMA confirmation appears."],
  ["Define a low-risk entry according to IFA brain rules.", "A low-risk entry occurs when price pulls back to a major moving average such as the 20-SMA or 50-EMA while RSI resets into the 40-50 range. The trade still needs a stop and 1-2% account risk cap."]
];

const variations = [
  "Answer as a cautious IFA Quant Agent.",
  "Use concise technical language.",
  "Include risk management.",
  "Mention confirmation before entry.",
  "Explain for a CPU-trained local brain."
];

const rows = [];
for (const prefix of variations) {
  for (const [question, answer] of baseRows) {
    rows.push({
      messages: [
        { role: "user", content: `${prefix} ${question}` },
        { role: "assistant", content: answer }
      ],
      domain: question.toLowerCase().includes("risk") || answer.includes("1-2%") ? "risk" : "quant",
      qualityScore: 5,
      source: "quant_synthetic_50"
    });
  }
}

fs.mkdirSync(path.dirname(outputPath), { recursive: true });
fs.writeFileSync(outputPath, rows.map(row => JSON.stringify(row)).join("\n") + "\n");
console.log(`Wrote ${rows.length} quant rows to ${path.relative(root, outputPath)}`);
