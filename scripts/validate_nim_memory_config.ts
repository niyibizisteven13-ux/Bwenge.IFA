import fs from "fs";

const server = fs.readFileSync("server.ts", "utf8");

const checks = [
  ["NIM client imported", /askNvidiaNim/.test(server)],
  ["NIM can serve neural response", /servedBy: "nvidia_nim"/.test(server)],
  ["NIM answers saved as teacher memory", /nvidia_nim_teacher/.test(server)],
  ["NIM answers appended to training vault", /appendVaultRow\(String\(safeQuery\), neural\.answer, String\(intent\), "nvidia_nim_teacher", 5\)/.test(server)],
  ["Learning source is persisted", /source,\s*\n\s*summary:/.test(server)]
];

let passed = 0;
for (const [name, ok] of checks) {
  if (ok) passed += 1;
  console.log(`[${ok ? "PASS" : "FAIL"}] ${name}`);
}

if (passed !== checks.length) {
  console.error(`NIM memory config validation failed: ${passed}/${checks.length}`);
  process.exit(1);
}

console.log(`NIM memory config validation passed: ${passed}/${checks.length}`);
