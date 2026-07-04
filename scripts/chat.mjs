import readline from "readline";
import fs from "fs";
import { getBusinessContext } from "./data_bridge.mjs";

const SYSTEM_INSTRUCTION = `You are IFA Quant Agent. You are friendly, professional, casual but direct.
Always connect casual talk back to financial health, runway, risk management, or the May 2026 market scenario.
Never promise returns. Keep trade risk capped at 1-2%.`;

function askIfa(userInput, businessContext = "") {
  const q = userInput.toLowerCase();
  const contextLine = businessContext && !businessContext.startsWith("No local") ? ` Looking at your local numbers: ${businessContext}` : "";
  const marketLine = getMarketContext();

  if (q.includes("hello") || q.includes("hi") || q.includes("good morning") || q.includes("hey")) {
    return `Hey, I'm here and ready. ${marketLine}${contextLine} Want to review market risk, runway, or a business move?`;
  }

  if (q.includes("stressed") || q.includes("worried") || q.includes("bad day")) {
    return `I hear you. Market stress is real, so we slow down and follow the rules. ${marketLine}${contextLine} Let's check RSI, EMA trend, and keep risk at 1-2%.`;
  }

  if (q.includes("all-in")) {
    return `Whoa, no all-in moves. That breaks IFA risk discipline.${contextLine} Let's size it so the worst-case loss stays near 1% of capital.`;
  }

  if (q.includes("rsi") && (q.includes("80") || q.includes("75"))) {
    return `RSI above 70 is overbought. Wait for a pullback or momentum reset.${contextLine} No chasing. Risk stays capped at 1-2%.`;
  }

  if (q.includes("btc") || q.includes("bitcoin")) {
    return `${marketLine}${contextLine} Verify your manually synced numbers before any real action.`;
  }

  if (q.includes("thank")) {
    return `You're welcome. Consistency is the edge.${contextLine} What do we review next: runway, market setup, or compliance?`;
  }

  return `IFA is online locally. ${SYSTEM_INSTRUCTION}${contextLine} Ask me about risk, runway, BTC, ETH, EMA, RSI, or your business plan.`;
}

function getMarketContext(filePath = "data/local_market.json") {
  if (!fs.existsSync(filePath)) return "No local market sync found. Run npm run market:update.";
  try {
    const data = JSON.parse(fs.readFileSync(filePath, "utf-8"));
    const stance = Number(data.btc_price) >= Number(data["200_ema"]) ? "above" : "below";
    return `Local sync ${data.last_updated}: BTC $${Number(data.btc_price).toLocaleString()}, ETH $${Number(data.eth_price).toLocaleString()}, RSI ${data.macro_rsi}, BTC is ${stance} the 200-day EMA $${Number(data["200_ema"]).toLocaleString()}.`;
  } catch {
    return "Local market sync exists but could not be read.";
  }
}

const rl = readline.createInterface({
  input: process.stdin,
  output: process.stdout,
  prompt: "IFA> "
});

console.log("IFA Local Chat active. Type 'exit' to quit.");
console.log(getBusinessContext());
rl.prompt();

rl.on("line", line => {
  const input = line.trim();
  if (input.toLowerCase() === "exit") {
    rl.close();
    return;
  }
  console.log(askIfa(input, getBusinessContext()));
  rl.prompt();
});
