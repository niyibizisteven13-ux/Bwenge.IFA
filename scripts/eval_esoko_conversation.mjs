const BASE_URL = process.env.ESOKO_EVAL_URL || "http://localhost:3000";

const flows = [
  {
    name: "education_university_program",
    turns: [
      {
        user: "what is university of Rwanda",
        must: ["University of Rwanda", "program", "admission"],
        mustNot: ["conversation engine"]
      },
      {
        user: "yes go ahead",
        must: ["Context Comparison", "Programs", "Admissions", "Fees", "Campuses"],
        mustNot: ["Yes Go Ahead Path", "conversation engine"]
      },
      {
        user: "I want medicine",
        must: ["Medicine Path", "Requirements", "Cost", "Outcome"],
        mustNot: ["conversation engine"]
      },
      {
        user: "what about fees?",
        must: ["Medicine", "Fees", "Tuition", "Living costs"],
        mustNot: ["What About Fees Path", "conversation engine"]
      }
    ],
    expectedState: {
      topic: "University Of Rwanda",
      domain: "education",
      selected: "medicine"
    }
  },
  {
    name: "business_bakery_budget",
    turns: [
      {
        user: "tell me about starting a bakery",
        must: ["Business", "Customer", "Revenue", "Next Move"],
        mustNot: ["University of Rwanda"]
      },
      {
        user: "yes go ahead",
        must: ["Context Comparison", "Next Step"],
        mustNot: ["Yes Go Ahead Path"]
      },
      {
        user: "I want small budget",
        must: ["Small Budget Path", "Customer", "Offer", "Cost"],
        mustNot: ["portfolio", "crypto"]
      },
      {
        user: "what about customers?",
        must: ["Small Budget", "customers", "problem", "pay"],
        mustNot: ["conversation engine"]
      }
    ],
    expectedState: {
      topic: "Starting A Bakery",
      domain: "business",
      selected: "small budget"
    }
  },
  {
    name: "coding_react_hooks",
    turns: [
      {
        user: "explain React components",
        must: ["clean way", "input", "testable"],
        mustNot: ["University of Rwanda"]
      },
      {
        user: "yes go ahead",
        must: ["Context Comparison", "Inspect", "Fix"],
        mustNot: ["Yes Go Ahead Path"]
      },
      {
        user: "I want hooks",
        must: ["Hooks Path", "Goal", "Verification"],
        mustNot: ["conversation engine"]
      },
      {
        user: "what about useEffect?",
        must: ["useEffect", "Dependency array", "cleanup", "tsx"],
        mustNot: ["conversation engine"]
      }
    ],
    expectedState: {
      topic: "React Components",
      domain: "coding",
      selected: "hooks"
    }
  },
  {
    name: "casual_nudge_not_selection",
    turns: [
      {
        user: "what is university of Rwanda",
        must: ["University of Rwanda"],
        mustNot: ["conversation engine"]
      },
      {
        user: "hey yo u",
        must: ["Hey", "What"],
        mustNot: ["Hey Yo U Path", "Path", "Good choice"]
      }
    ],
    expectedState: {
      topic: "University Of Rwanda",
      domain: "education",
      selected: ""
    }
  }
];

async function postJson(path, body = {}) {
  const response = await fetch(`${BASE_URL}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });
  if (!response.ok) {
    throw new Error(`${path} failed with ${response.status}`);
  }
  return response.json();
}

async function getJson(path) {
  const response = await fetch(`${BASE_URL}${path}`);
  if (!response.ok) {
    throw new Error(`${path} failed with ${response.status}`);
  }
  return response.json();
}

function includesAll(text, needles) {
  const lower = text.toLowerCase();
  return needles.filter(needle => !lower.includes(String(needle).toLowerCase()));
}

function includesAny(text, needles) {
  const lower = text.toLowerCase();
  return needles.filter(needle => lower.includes(String(needle).toLowerCase()));
}

function checkState(actual, expected) {
  const missing = [];
  for (const [key, value] of Object.entries(expected)) {
    const actualValue = String(actual?.[key] || "").toLowerCase();
    if (!actualValue.includes(String(value).toLowerCase())) {
      missing.push(`${key}=${value}`);
    }
  }
  return missing;
}

async function ensureServer() {
  try {
    await getJson("/api/conversation/state");
  } catch (error) {
    throw new Error(`Esoko server is not reachable at ${BASE_URL}. Start it with: npm run dev`);
  }
}

async function run() {
  await ensureServer();
  const results = [];

  for (const flow of flows) {
    await postJson("/api/conversation/reset");
    const turnResults = [];

    for (const turn of flow.turns) {
      const result = await postJson("/api/reason", {
        query: turn.user,
        agentType: "Research"
      });
      const answer = String(result.response || "");
      const missing = includesAll(answer, turn.must || []);
      const forbidden = includesAny(answer, turn.mustNot || []);
      turnResults.push({
        user: turn.user,
        passed: missing.length === 0 && forbidden.length === 0,
        missing,
        forbidden,
        preview: answer.replace(/\s+/g, " ").slice(0, 180)
      });
    }

    const state = await getJson("/api/conversation/state");
    const stateMissing = checkState(state.conversationFocus, flow.expectedState);
    results.push({
      name: flow.name,
      passed: turnResults.every(turn => turn.passed) && stateMissing.length === 0,
      stateMissing,
      finalState: state.conversationFocus,
      turns: turnResults
    });
  }

  const passed = results.filter(result => result.passed).length;
  const total = results.length;
  const payload = { passed, total, results };
  console.log(JSON.stringify(payload, null, 2));
  process.exitCode = passed === total ? 0 : 1;
}

run().catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
