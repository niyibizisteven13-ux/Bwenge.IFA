const baseUrl = process.env.ESOKO_TEST_URL || "http://localhost:3021";

const forbidden = [
  /topic being asked/i,
  /best answer should/i,
  /cleaned results/i,
  /synthesized signals/i,
  /local memory/i,
  /retrieval process/i,
  /core identity:\s*define what/i,
  /practical relevance:\s*explain where/i
];

const cases = [
  {
    query: "do you know Rwanda?",
    mustInclude: [/## Rwanda/i, /Kigali|Vision 2050|East Africa/i],
    mustNotInclude: [/Do You Know Rwanda/i]
  },
  {
    query: "banana",
    mustInclude: [/## Banana/i, /Direct Answer/i],
    mustNotInclude: [/capital, population, languages/i]
  },
  {
    query: "Should I buy BTC with $6000?",
    mustInclude: [/BTC View/i, /crypto ceiling|Risk Check/i],
    mustNotInclude: [/Sources:/i]
  },
  {
    query: "tell me more",
    mustInclude: [/Direct Answer|Key Takeaways|## .+ View|Business Analysis|Compliance Review/i],
    mustNotInclude: [/This Topic is best explained/i]
  }
];

async function ask(query) {
  const response = await fetch(`${baseUrl}/api/reason`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, agentType: "Quant" })
  });
  if (!response.ok) throw new Error(`${query}: HTTP ${response.status}`);
  return response.json();
}

let failures = 0;
for (const testCase of cases) {
  const result = await ask(testCase.query);
  const text = result.response || "";
  const problems = [];

  for (const pattern of forbidden) {
    if (pattern.test(text)) problems.push(`forbidden ${pattern}`);
  }
  for (const pattern of testCase.mustInclude || []) {
    if (!pattern.test(text)) problems.push(`missing ${pattern}`);
  }
  for (const pattern of testCase.mustNotInclude || []) {
    if (pattern.test(text)) problems.push(`unexpected ${pattern}`);
  }

  if (problems.length) {
    failures += 1;
    console.error(`FAIL: ${testCase.query}`);
    console.error(problems.join("\n"));
    console.error(text.slice(0, 1000));
  } else {
    console.log(`PASS: ${testCase.query}`);
  }
}

if (failures) {
  process.exitCode = 1;
} else {
  console.log("All quality regression checks passed.");
}
