import fs from "fs";

export function getBusinessContext(filePath = "my_finances.csv") {
  if (!fs.existsSync(filePath)) {
    return "No local business data found.";
  }

  const rows = fs.readFileSync(filePath, "utf-8")
    .split(/\r?\n/)
    .filter(Boolean)
    .map(line => line.split(",").map(cell => cell.trim()));

  if (rows.length < 2) return "No local business data found.";

  const headers = rows[0].map(header => header.toLowerCase());
  const latest = rows[rows.length - 1];
  const balance = Number(latest[headers.indexOf("balance")]);
  const expenses = Number(latest[headers.indexOf("expenses")]);

  if (!Number.isFinite(balance) || !Number.isFinite(expenses) || expenses <= 0) {
    return "Local business data found, but balance or expenses are missing.";
  }

  const runway = balance / expenses;
  return `Current Cash: $${balance.toFixed(2)}, Monthly Spend: $${expenses.toFixed(2)}. Runway is ${runway.toFixed(1)} months.`;
}
