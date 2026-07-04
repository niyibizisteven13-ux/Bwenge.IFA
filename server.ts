import express from "express";
import path from "path";
import { createServer as createViteServer } from "vite";
import fs from "fs";
import dotenv from "dotenv";
import crypto from "crypto";
import { execFile } from "child_process";
import { promisify } from "util";
import rateLimit from "express-rate-limit";
import helmet from "helmet";
import { registerReasoningRoutes } from "./src/routes/reasoning";
import { registerStorageRoutes } from "./src/routes/storage";
import { looksLikeMathQuestion, parseMathQuestion, parseMathQuestionStructured } from "./src/utils/mathParser";
import { assessNeuralResponse } from "./src/utils/neuralQualityGate";
import { answerGeneralKnowledge } from "./src/utils/generalKnowledge";
import { askNvidiaNim, isNvidiaNimEnabled } from "./src/utils/nvidiaNimClient";
import { askColabModel, isColabModelEnabled } from "./src/utils/localModelClient";
import { buildAgentTools, executeAgentTool } from "./src/utils/agentTools";
import { askGemini, isGeminiEnabled } from "./src/utils/geminiClient";

dotenv.config({ override: true });

const nimEnabled = process.env.NVIDIA_NIM_ENABLED === "1" || process.env.NVIDIA_NIM_ENABLED === "true";
console.info("[BOOT] NVIDIA NIM env", {
  enabled: process.env.NVIDIA_NIM_ENABLED,
  enabledResolved: nimEnabled,
  baseUrl: process.env.NVIDIA_NIM_BASE_URL || "http://127.0.0.1:8000/v1/chat/completions",
  model: process.env.NVIDIA_NIM_MODEL || "meta/llama-3.3-70b-instruct"
});

const app = express();
const PORT = Number(process.env.PORT || 3000);
const LOCAL_BRAIN_VERSION = "IFA-Local-Brain v4.2.2 Quant-JSONL";
const execFileAsync = promisify(execFile);
const USE_SELFBRAIN_FOR_ESOKO = process.env.ESOKO_USE_SELFBRAIN === "1";
const STREAM_TOKEN_DELAY_MS = Number(process.env.ESOKO_STREAM_TOKEN_DELAY_MS || "2");

const E_SYSTEM_PROMPT = `You are E, a helpful conversational assistant. Follow these rules:

1. Read and use the full conversation history before responding — never treat
   a short reply ("yes", "ok", a single word) as a new unrelated topic. Resolve
   it against what you last offered or asked.
2. Answer the user's actual question directly and concisely. Do not force
   answers into a fixed checklist/template format unless the user's request is
   genuinely a checklist-style task.
3. Only cite a source if it was actually retrieved during this turn. Never
   emit placeholder or decorative citations.
4. If a live search or retrieval tool is unavailable, say so plainly instead
   of falling back to generic pre-written content.
5. Match your response length and structure to the question. A casual greeting
   gets a casual reply, not a structured report.
6. Use tools when the user's request needs current facts, a lookup, or a
   calculation that you cannot answer reliably from memory. Do not call a tool
   for greetings, simple conversation, or general knowledge you know confidently.
   For greetings like "hey", "hi", or "hello", answer directly and do not use
   tools. After receiving tool results, answer the user directly and naturally
   rather than repeating the raw tool output.
`;

type LedgerEntry = {
  id: number;
  timestamp: string;
  account_debit: string;
  account_credit: string;
  amount: number;
  description: string;
  agent_id: string;
};

type TradeEntry = {
  id: number;
  symbol: string;
  side: string;
  price: number;
  quantity: number;
  timestamp: string;
};

type BusinessProfile = {
  id: number;
  name: string;
  sector: string;
  stage: string;
  targetMarket: string;
  problem: string;
  offer: string;
  revenueModel: string;
  createdAt: string;
};

type BusinessIdea = {
  id: number;
  title: string;
  customer: string;
  problem: string;
  solution: string;
  revenueModel: string;
  startupCost: number;
  score: number;
  risks: string[];
  nextActions: string[];
  createdAt: string;
};

type MarketResearch = {
  id: number;
  market: string;
  segment: string;
  competitors: string;
  priceRange: string;
  demandSignals: string;
  opportunities: string[];
  risks: string[];
  createdAt: string;
};

type BusinessReport = {
  id: number;
  title: string;
  type: "business_plan" | "market_research" | "cashflow" | "strategy";
  content: string;
  createdAt: string;
};

type TrainingExample = {
  id: number;
  domain: "market" | "business" | "entrepreneurship" | "finance" | "accounting" | "compliance";
  instruction: string;
  response: string;
  createdAt: string;
};

type EvaluationRecord = {
  id: number;
  question: string;
  agentType: string;
  answer: string;
  score: number;
  correction: string;
  promotedToVault: boolean;
  createdAt: string;
};

type EsokoIntent =
  | "casual"
  | "finance"
  | "accounting"
  | "compliance"
  | "business"
  | "coding"
  | "writing"
  | "research"
  | "planning"
  | "memory"
  | "general";

type WebResult = {
  title: string;
  link: string;
  snippet: string;
  content?: string;
  sourceId?: string;
};

type LocalHit = ReturnType<typeof searchLocalIndex>[number] & { sourceId?: string };

type AnswerPlan = {
  mode: "direct" | "research_brief" | "checklist" | "comparison" | "code" | "advice" | "step_plan" | "capability";
  title: string;
  needsFreshData: boolean;
  preferOfficialSources: boolean;
  expectedSections: string[];
  sourcePolicy: string;
};

type RetrievedSource = {
  id: string;
  title: string;
  label: string;
  snippet: string;
  sourceType: "local" | "web";
  uri: string;
};

type ResearchPacket = {
  intent: EsokoIntent;
  localHits: LocalHit[];
  webResults: WebResult[];
  webStatus: string;
  spike: SpikeState;
  plan: AnswerPlan;
  retrievedSources: RetrievedSource[];
};

type SpikeState = {
  voltage: number;
  threshold: number;
  state: "SPIKE" | "REST";
  factors: {
    complexity: number;
    urgency: number;
    uncertainty: number;
    followUp: number;
    fatigue: number;
  };
};

type BrainPacket = {
  query: string;
  intent: EsokoIntent;
  localHits: ReturnType<typeof searchLocalIndex>;
  brain: ReturnType<typeof getBrainContext>;
  ledgerRows: LedgerEntry[];
  tradeRows: TradeEntry[];
  market: ReturnType<typeof getLocalMarketData>;
  confidence: "high" | "medium" | "low";
  confidenceScore: number;
};

type LocalModelFile = {
  name: string;
  path: string;
  sizeMb: number;
  type: "gguf" | "gpt2-checkpoint" | "neural-checkpoint" | "tiny-brain" | "other";
};

type SessionMemoryTurn = {
  role: "user" | "assistant";
  agentType: string;
  content: string;
  timestamp: string;
};

type SessionFocus = {
  topic: string;
  domain: string;
  selected: string;
  lastOffer: string;
  updatedAt: string;
};

type SessionState = {
  sessionId: string;
  memory: SessionMemoryTurn[];
  summary: string;
  focus: SessionFocus;
  lastActiveAt: string;
};

type LocalDataStore = {
  ledger: LedgerEntry[];
  trades: TradeEntry[];
  businessProfiles: BusinessProfile[];
  businessIdeas: BusinessIdea[];
  marketResearch: MarketResearch[];
  reports: BusinessReport[];
  trainingExamples: TrainingExample[];
  evaluations: EvaluationRecord[];
  /** Persistent session memory keyed by sessionId */
  sessions: Record<string, SessionState>;
};


// Persistent local JSON storage keeps the app self-contained and avoids native DB bindings.
const dataPath = path.join(process.cwd(), "ifa_data.json");

function loadStore(): LocalDataStore {
  if (!fs.existsSync(dataPath)) {
    const ts = new Date().toISOString();
    const initialStore: LocalDataStore = {
      ledger: [{
        id: 1,
        timestamp: ts,
        account_debit: "Assets:Cash",
        account_credit: "Equity:Initial",
        amount: 50000.0,
        description: "Initial Funding",
        agent_id: "System"
      }],
      trades: [],
      businessProfiles: [],
      businessIdeas: [],
      marketResearch: [],
      reports: [],
      trainingExamples: [],
      evaluations: [],
      sessions: {}
    };
    fs.writeFileSync(dataPath, JSON.stringify(initialStore, null, 2));
    return initialStore;
  }

  const parsed = JSON.parse(fs.readFileSync(dataPath, "utf-8"));
  return {
    ledger: Array.isArray(parsed.ledger) ? parsed.ledger : [],
    trades: Array.isArray(parsed.trades) ? parsed.trades : [],
    businessProfiles: Array.isArray(parsed.businessProfiles) ? parsed.businessProfiles : [],
    businessIdeas: Array.isArray(parsed.businessIdeas) ? parsed.businessIdeas : [],
    marketResearch: Array.isArray(parsed.marketResearch) ? parsed.marketResearch : [],
    reports: Array.isArray(parsed.reports) ? parsed.reports : [],
    trainingExamples: Array.isArray(parsed.trainingExamples) ? parsed.trainingExamples : [],
    evaluations: Array.isArray(parsed.evaluations) ? parsed.evaluations : [],
    sessions: (parsed.sessions && typeof parsed.sessions === "object" && !Array.isArray(parsed.sessions))
      ? parsed.sessions
      : {}
  };
}

let store = loadStore();

function saveStore() {
  fs.writeFileSync(dataPath, JSON.stringify(store, null, 2));
}

/** Save current conversation state into the persistent sessions map */
function saveSessionState(
  sessionId: string,
  memory: ConversationTurn[],
  summary: string,
  focus: ConversationFocus
) {
  if (!sessionId) return;
  store.sessions[sessionId] = {
    sessionId,
    memory: memory.slice(-40) as SessionMemoryTurn[],
    summary,
    focus: focus as SessionFocus,
    lastActiveAt: new Date().toISOString()
  };
  // Prune sessions older than 30 days to keep the file lean
  const cutoff = Date.now() - 30 * 24 * 60 * 60 * 1000;
  for (const [id, session] of Object.entries(store.sessions)) {
    if (new Date(session.lastActiveAt).getTime() < cutoff) {
      delete store.sessions[id];
    }
  }
  saveStore();
}

/** Restore conversation state from the persistent sessions map */
function restoreSessionState(sessionId: string): SessionState | null {
  if (!sessionId) return null;
  return store.sessions[sessionId] || null;
}


function nextId(rows: Array<{ id: number }>) {
  return rows.reduce((max, row) => Math.max(max, row.id), 0) + 1;
}

function applyDateFilters<T extends { timestamp: string }>(rows: T[], startDate?: unknown, endDate?: unknown) {
  const start = typeof startDate === "string" && startDate ? startDate : "";
  const end = typeof endDate === "string" && endDate ? endDate : "";

  return rows
    .filter(row => !start || row.timestamp >= start)
    .filter(row => !end || row.timestamp <= end)
    .sort((a, b) => b.timestamp.localeCompare(a.timestamp))
    .slice(0, 100);
}

function asString(value: unknown, fallback = "") {
  return typeof value === "string" ? value.trim() : fallback;
}

function asNumber(value: unknown, fallback = 0) {
  const parsed = typeof value === "number" ? value : Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function splitList(value: unknown) {
  return asString(value)
    .split(/\n|,/)
    .map(item => item.trim())
    .filter(Boolean);
}

function readToolConfig() {
  const fallback = {
    systemInstruction: "You are Esoko AI, a highly advanced Research Assistant. Analyze privately, answer directly, and cite factual claims with numbered sources.",
    responseShape: ["Direct Answer", "Key Takeaways", "Sources"],
    temperature: 0.3,
    top_k: 40,
    repetition_penalty: 1.2
  };

  if (!fs.existsSync(toolConfigPath)) return fallback;
  try {
    const parsed = JSON.parse(fs.readFileSync(toolConfigPath, "utf-8"));
    return {
      ...fallback,
      ...parsed,
      systemInstruction: parsed.systemInstruction || parsed.system_instruction || fallback.systemInstruction
    };
  } catch {
    return fallback;
  }
}

function scoreBusinessIdea(input: Pick<BusinessIdea, "customer" | "problem" | "solution" | "revenueModel" | "startupCost">) {
  let score = 0;

  // Customer: names a specific segment (not just "people" or empty) — max 20
  const customerWords = input.customer.trim().split(/\s+/).filter(Boolean);
  if (customerWords.length >= 3) score += 20;
  else if (customerWords.length >= 2) score += 12;
  else if (customerWords.length >= 1 && input.customer.length > 4) score += 6;

  // Problem: describes measurable pain (has a verb + specific noun) — max 20
  const problemHasAction = /\b(lack|struggle|spend|waste|lose|can't|cannot|difficult|hard|costly|slow|miss|fail|need|want)\b/i.test(input.problem);
  const problemIsSpecific = input.problem.trim().split(/\s+/).length >= 6;
  if (problemHasAction && problemIsSpecific) score += 20;
  else if (problemHasAction || problemIsSpecific) score += 10;
  else if (input.problem.length > 15) score += 5;

  // Solution: directly addresses the problem stated — max 20
  const solutionWords = new Set(input.solution.toLowerCase().split(/\W+/));
  const problemWords = input.problem.toLowerCase().split(/\W+/).filter(w => w.length > 4);
  const overlap = problemWords.filter(w => solutionWords.has(w)).length;
  if (overlap >= 2 && input.solution.length > 30) score += 20;
  else if (input.solution.length > 25) score += 12;
  else if (input.solution.length > 10) score += 6;

  // Revenue model: is a recognizable viable model — max 20
  const knownModels = /\b(subscription|saas|fee|commission|markup|margin|license|freemium|transaction|usage|pay.per|monthly|annual|retainer|service|product|wholesale|retail|franchise)\b/i;
  if (knownModels.test(input.revenueModel)) score += 20;
  else if (input.revenueModel.trim().split(/\s+/).length >= 3) score += 10;
  else if (input.revenueModel.length > 5) score += 5;

  // Startup cost: realistic non-zero estimate — max 20
  if (input.startupCost > 0 && input.startupCost < 10_000_000) score += 20;
  else if (input.startupCost > 0) score += 10;

  return Math.min(Math.max(score, 0), 100);
}

const modelsDir = path.join(process.cwd(), "models");
const localMarketPath = path.join(process.cwd(), "data", "local_market.json");
const businessVaultPath = path.join(process.cwd(), "training_data", "ifa_business_vault.jsonl");
const instructionDatasetPath = path.join(process.cwd(), "training_data", "ifa_instruction_dataset.jsonl");
const quantRulesPath = path.join(process.cwd(), "ifa_brain", "quant_rules.jsonl");
const quantDatasetPath = path.join(process.cwd(), "data", "processed", "ifa_quant_train.jsonl");
const personaPath = path.join(process.cwd(), "data", "processed", "ifa_persona.jsonl");
const personaExtendedPath = path.join(process.cwd(), "data", "processed", "ifa_persona_extended.jsonl");
const correctionsPath = path.join(process.cwd(), "data", "raw", "corrections.txt");
const researchMemoryPath = path.join(process.cwd(), "data", "raw", "research_memory.jsonl");
const conversationLearningPath = path.join(process.cwd(), "data", "raw", "conversation_learnings.jsonl");
const searchCachePath = path.join(process.cwd(), "data", "raw", "search_cache.json");
const searchIndexPath = path.join(process.cwd(), "database", "local_search_index.json");
const toolConfigPath = path.join(process.cwd(), "config_tools.json");

function ensureTrainingData() {
  fs.mkdirSync(path.dirname(businessVaultPath), { recursive: true });
  if (!fs.existsSync(businessVaultPath)) {
    const starterRows = [
      {
        messages: [
          { role: "user", content: "How do I calculate monthly burn rate?" },
          { role: "assistant", content: "Burn rate = (Starting Balance - Ending Balance) / Number of Months. For IFA startups, separate fixed costs, variable costs, and customer acquisition spend so the runway estimate stays realistic." }
        ],
        domain: "business",
        qualityScore: 5,
        source: "starter"
      },
      {
        messages: [
          { role: "user", content: "What are common compliance hurdles for new IFAs?" },
          { role: "assistant", content: "Common hurdles include licensing or registration, privacy controls, clear client disclosures, suitability checks, and keeping advice separate from unsupported promises about returns." }
        ],
        domain: "compliance",
        qualityScore: 5,
        source: "starter"
      }
    ];
    fs.writeFileSync(businessVaultPath, starterRows.map(row => JSON.stringify(row)).join("\n") + "\n");
  }
}

function readJsonl(filePath: string): any[] {
  if (!fs.existsSync(filePath)) return [];
  return fs.readFileSync(filePath, "utf-8")
    .split(/\r?\n/)
    .filter(line => line.trim().length > 0)
    .map(line => {
      try {
        return JSON.parse(line);
      } catch {
        return null;
      }
    })
    .filter(Boolean);
}

function appendVaultRow(question: string, answer: string, domain = "business", source = "manual", qualityScore = 4) {
  ensureTrainingData();
  const row = {
    messages: [
      { role: "user", content: question.trim() },
      { role: "assistant", content: answer.trim() }
    ],
    domain,
    qualityScore,
    source,
    createdAt: new Date().toISOString()
  };
  fs.appendFileSync(businessVaultPath, JSON.stringify(row) + "\n");
  return row;
}

function vaultToInstruction(row: any) {
  const messages = Array.isArray(row.messages) ? row.messages : [];
  const user = messages.find((message: any) => message.role === "user")?.content || row.instruction || "";
  const assistant = messages.find((message: any) => message.role === "assistant")?.content || row.response || "";
  return { instruction: user.trim(), response: assistant.trim() };
}

function readCorrections(filePath: string) {
  if (!fs.existsSync(filePath)) return [];
  const text = fs.readFileSync(filePath, "utf-8");
  return text.split(/\n(?=Q:\s*)/g)
    .map(block => {
      const question = block.match(/Q:\s*([\s\S]*?)(?=\nA:\s*)/)?.[1]?.trim();
      const answer = block.match(/A:\s*([\s\S]*)/)?.[1]?.trim();
      return question && answer ? { instruction: question, response: answer } : null;
    })
    .filter((row): row is { instruction: string; response: string } => Boolean(row));
}

function exportCleanInstructionDataset() {
  ensureTrainingData();
  const rows = [
    ...readJsonl(businessVaultPath).map(vaultToInstruction),
    ...readJsonl(quantRulesPath).map(vaultToInstruction),
    ...readJsonl(quantDatasetPath).map(vaultToInstruction),
    ...readJsonl(personaPath).map(vaultToInstruction),
    ...readJsonl(personaExtendedPath).map(vaultToInstruction),
    ...readCorrections(correctionsPath),
    ...store.trainingExamples.map(example => ({
      instruction: `[${example.domain}] ${example.instruction}`,
      response: example.response
    })),
    ...store.businessIdeas.map(idea => ({
      instruction: `Create a business development plan for ${idea.title}.`,
      response: `Customer: ${idea.customer}\nProblem: ${idea.problem}\nSolution: ${idea.solution}\nRevenue model: ${idea.revenueModel}\nValidation score: ${idea.score}/100\nNext actions:\n${idea.nextActions.map(action => `- ${action}`).join("\n")}`
    })),
    ...store.marketResearch.map(research => ({
      instruction: `Summarize market research for ${research.market} serving ${research.segment}.`,
      response: `Competitors: ${research.competitors || "Not recorded"}\nPrice range: ${research.priceRange || "Not recorded"}\nDemand signals: ${research.demandSignals || "Not recorded"}\nOpportunities:\n${research.opportunities.map(item => `- ${item}`).join("\n")}\nRisks:\n${research.risks.map(item => `- ${item}`).join("\n")}`
    }))
  ];

  const seen = new Set<string>();
  const cleanRows = rows.filter(row => {
    if (!row.instruction || !row.response || row.response.length < 20) return false;
    const key = `${row.instruction.toLowerCase()}::${row.response.toLowerCase()}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });

  fs.mkdirSync(path.dirname(instructionDatasetPath), { recursive: true });
  fs.writeFileSync(instructionDatasetPath, cleanRows.map(row => JSON.stringify(row)).join("\n") + (cleanRows.length ? "\n" : ""));
  return cleanRows;
}

function getLocalMarketData() {
  const fallback = {
    last_updated: "unknown",
    btc_price: 0,
    eth_price: 0,
    current_trend: "Unknown",
    macro_rsi: 0,
    "200_ema": 0
  };

  try {
    if (!fs.existsSync(localMarketPath)) return fallback;
    return { ...fallback, ...JSON.parse(fs.readFileSync(localMarketPath, "utf-8")) };
  } catch {
    return fallback;
  }
}

function marketRealitySummary() {
  const market = getLocalMarketData();
  if (!market.btc_price || !market["200_ema"]) {
    return [
      "- Local market file is missing or incomplete.",
      "- Run npm run market:update to sync current numbers."
    ].join("\n");
  }

  const aboveEma = Number(market.btc_price) >= Number(market["200_ema"]);
  const rsi = Number(market.macro_rsi);
  const rsiState = rsi > 70 ? "overbought" : rsi < 30 ? "oversold" : "healthy/neutral";

  return [
    `- Last local sync: ${market.last_updated}.`,
    `- BTC: $${Number(market.btc_price).toLocaleString()}.`,
    `- ETH: $${Number(market.eth_price).toLocaleString()}.`,
    `- Trend: ${market.current_trend}.`,
    `- Macro RSI: ${rsi} (${rsiState}).`,
    `- 200-day EMA: $${Number(market["200_ema"]).toLocaleString()}.`,
    `- BTC is ${aboveEma ? "above" : "below"} the 200-day EMA.`
  ].join("\n");
}

function getLocalModelStatus() {
  fs.mkdirSync(modelsDir, { recursive: true });
  const files: LocalModelFile[] = fs.readdirSync(modelsDir)
    .filter(file => !file.startsWith(".") && file.toLowerCase() !== "readme.md")
    .filter(file => fs.statSync(path.join(modelsDir, file)).isFile())
    .map(file => {
      const fullPath = path.join(modelsDir, file);
      const stat = fs.statSync(fullPath);
      const lower = file.toLowerCase();
      return {
        name: file,
        path: path.relative(process.cwd(), fullPath),
        sizeMb: Math.round((stat.size / 1024 / 1024) * 100) / 100,
        type: lower.endsWith(".gguf") ? "gguf" : "other"
      };
    });

  const tinyBrainPath = path.join(process.cwd(), "ifa_blueprint", "ifa_tiny_brain.json");
  const cpuBrainPath = path.join(process.cwd(), "models", "ifa_brain_v1", "tiny_brain.json");
  for (const version of ["v8", "v7", "v6", "v5", "v4", "v3", "v2", "v1", "v0"]) {
    const neuralBrainPath = path.join(process.cwd(), "models", `ifa_neural_engine_${version}`);
    if (fs.existsSync(path.join(neuralBrainPath, "model.pt")) && fs.existsSync(path.join(neuralBrainPath, "tokenizer.json"))) {
      const stat = fs.statSync(path.join(neuralBrainPath, "model.pt"));
      files.push({
        name: `ifa_neural_engine_${version}`,
        path: path.relative(process.cwd(), neuralBrainPath),
        sizeMb: Math.round((stat.size / 1024 / 1024) * 100) / 100,
        type: "neural-checkpoint"
      });
    }
  }

  for (const version of ["v3", "v2", "v1", "base"]) {
    const gpt2Path = path.join(process.cwd(), "models", `ifa_gpt2_${version}`);
    if (fs.existsSync(path.join(gpt2Path, "config.json"))) {
      const modelFile = ["model.safetensors", "pytorch_model.bin"].find(file => fs.existsSync(path.join(gpt2Path, file)));
      const stat = modelFile ? fs.statSync(path.join(gpt2Path, modelFile)) : { size: 0 };
      files.push({
        name: `ifa_gpt2_${version}`,
        path: path.relative(process.cwd(), gpt2Path),
        sizeMb: Math.round((stat.size / 1024 / 1024) * 100) / 100,
        type: "gpt2-checkpoint"
      });
    }
  }

  if (fs.existsSync(tinyBrainPath)) {
    const stat = fs.statSync(tinyBrainPath);
    files.push({
      name: "ifa_tiny_brain.json",
      path: path.relative(process.cwd(), tinyBrainPath),
      sizeMb: Math.round((stat.size / 1024 / 1024) * 100) / 100,
      type: "tiny-brain"
    });
  }

  if (fs.existsSync(cpuBrainPath)) {
    const stat = fs.statSync(cpuBrainPath);
    files.push({
      name: "tiny_brain.json",
      path: path.relative(process.cwd(), cpuBrainPath),
      sizeMb: Math.round((stat.size / 1024 / 1024) * 100) / 100,
      type: "tiny-brain"
    });
  }

  return {
    mode: "CPU self-contained",
    activePath: files.find(file => file.type === "gpt2-checkpoint")?.path || files.find(file => file.type === "neural-checkpoint")?.path || files.find(file => file.type === "gguf")?.path || files.find(file => file.type === "tiny-brain")?.path || null,
    recommendedNext: files.some(file => file.type === "gpt2-checkpoint")
      ? "GPT-2 inference is available; validate before making it the primary chat path."
      : files.some(file => file.type === "neural-checkpoint")
      ? "Neural inference is wired first; continue scaled training before relying on it for quality."
      : files.some(file => file.type === "gguf")
        ? "Connect llama.cpp or another local runner to this GGUF file."
        : "Train the tiny brain with npm run train:tiny, or place a local .gguf SLM in models/.",
    files
  };
}

// Security headers (CSP disabled so Vite HMR & inline scripts still work in dev)
app.use(helmet({ 
  contentSecurityPolicy: false, 
  crossOriginEmbedderPolicy: false,
  frameguard: { action: 'deny' },
  xssFilter: true,
  noSniff: true
}));
app.use(express.json({ limit: "10mb" }));

// CORS Configuration
const allowedOrigins = (process.env.ALLOWED_ORIGINS || 'http://localhost:3000').split(',').map(o => o.trim());
const corsOptions = {
  origin: (origin: string | undefined, callback: (err: Error | null, allow?: boolean) => void) => {
    // Allow requests with no origin (like mobile apps or server requests)
    if (!origin) return callback(null, true);
    
    if (allowedOrigins.includes('*') || allowedOrigins.includes(origin)) {
      callback(null, true);
    } else if (process.env.NODE_ENV !== 'production') {
      // Allow all origins in development
      callback(null, true);
    } else {
      callback(new Error('CORS not allowed'));
    }
  },
  credentials: true,
  methods: ['GET', 'POST', 'PUT', 'DELETE', 'OPTIONS'],
  allowedHeaders: ['Content-Type', 'Authorization']
};

// Apply CORS to API routes only
app.use('/api', (req, res, next) => {
  res.header('Access-Control-Allow-Origin', req.get('origin') || '*');
  res.header('Access-Control-Allow-Credentials', 'true');
  res.header('Access-Control-Allow-Methods', 'GET, POST, PUT, DELETE, OPTIONS');
  res.header('Access-Control-Allow-Headers', 'Content-Type, Authorization');
  if (req.method === 'OPTIONS') return res.sendStatus(204);
  next();
});

// Rate-limit the AI chat and teaching endpoints to prevent abuse / runaway costs
const rateLimitPerMinute = Number(process.env.RATE_LIMIT_PER_MINUTE || "40");
const chatLimiter = rateLimit({
  windowMs: 60 * 1000,
  max: rateLimitPerMinute,
  standardHeaders: true,
  legacyHeaders: false,
  message: { error: "Too many requests — please wait a moment before sending another message." },
  skip: (req) => req.ip === "127.0.0.1" || req.ip === "::1", // no limit on localhost
  handler: (req, res) => {
    console.warn(`Rate limit exceeded for IP: ${req.ip}`);
    res.status(429).json({ error: "Too many requests — please wait before retrying." });
  }
});
app.use("/api/esoko", chatLimiter);

// ─── Live Price Feed ──────────────────────────────────────────────────────────
// Seed prices with reasonable defaults; refreshed from live APIs every 5 min.
const prices: Record<string, number> = {
  AAPL: 175.50, TSLA: 240.20, BTC: 64200.00, ETH: 3450.10, GOOGL: 142.15
};

/** Fetch live crypto prices from CoinGecko (no API key required). */
async function refreshCryptoPrices() {
  try {
    const res = await fetch(
      "https://api.coingecko.com/api/v3/simple/price?ids=bitcoin,ethereum&vs_currencies=usd",
      { headers: { Accept: "application/json" }, signal: AbortSignal.timeout(10000) }
    );
    if (!res.ok) return;
    const data: any = await res.json();
    if (data?.bitcoin?.usd) prices.BTC = Number(data.bitcoin.usd);
    if (data?.ethereum?.usd) prices.ETH = Number(data.ethereum.usd);
    console.info(`[PRICES] BTC=$${prices.BTC.toFixed(0)} ETH=$${prices.ETH.toFixed(0)} (CoinGecko)`);
  } catch {
    // Keep existing prices on failure
  }
}

/** Fetch live stock prices from Alpha Vantage (requires ALPHA_VANTAGE_API_KEY). */
async function refreshStockPrices() {
  const apiKey = process.env.ALPHA_VANTAGE_API_KEY;
  if (!apiKey) return;
  for (const symbol of ["AAPL", "TSLA", "GOOGL"]) {
    try {
      const url = `https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol=${symbol}&apikey=${apiKey}`;
      const res = await fetch(url, { signal: AbortSignal.timeout(10000) });
      if (!res.ok) continue;
      const data: any = await res.json();
      const p = parseFloat(data?.["Global Quote"]?.["05. price"] || "0");
      if (p > 0) { prices[symbol] = p; }
    } catch { /* keep existing */ }
  }
}

async function refreshAllPrices() {
  await Promise.allSettled([refreshCryptoPrices(), refreshStockPrices()]);
}

// Tick simulation between API calls (small realistic drift)
setInterval(() => {
  for (const sym in prices) {
    const vol = ["BTC", "ETH"].includes(sym) ? 0.004 : 0.0008;
    prices[sym] *= (1 + (Math.random() - 0.5) * vol);
    prices[sym] = Math.max(0.01, prices[sym]);
  }
}, 3000);

// ─── API Routes ───────────────────────────────────────────────────────────────

/** Health check — reports which services are live. */
app.get("/api/health", async (req, res) => {
  const nimOk = isNvidiaNimEnabled();
  const geminiOk = isGeminiEnabled();
  const webSearchOk = Boolean(
    (process.env.TAVILY_API_KEY && !process.env.TAVILY_API_KEY.includes("PASTE_")) ||
    (process.env.GOOGLE_SEARCH_API_KEY && !process.env.GOOGLE_SEARCH_API_KEY.includes("PASTE_"))
  );
  const priceFeedLive = Math.abs(prices.BTC - 64200) > 50; // changed from seed?
  res.json({
    nim: nimOk,
    gemini: geminiOk,
    webSearch: webSearchOk,
    priceFeed: priceFeedLive,
    conversationMemory: conversationMemory.length,
    activeSessions: Object.keys(store.sessions).length,
    version: LOCAL_BRAIN_VERSION,
    uptime: Math.round(process.uptime())
  });
});

app.get("/api/prices", (req, res) => {
  res.json(prices);
});

app.get("/api/model/status", (req, res) => {
  res.json(getLocalModelStatus());
});


app.get("/api/search/status", (req, res) => {
  const index = loadSearchIndex();
  res.json({
    mode: "self-contained sparse retrieval",
    indexPath: path.relative(process.cwd(), searchIndexPath),
    builtAt: index.builtAt,
    sourceFiles: index.sourceFiles.length,
    chunks: index.chunks.length,
    vocabulary: Object.keys(index.idf).length
  });
});

app.post("/api/search/index", (req, res) => {
  const index = buildSearchIndex();
  res.json({
    status: "indexed",
    indexPath: path.relative(process.cwd(), searchIndexPath),
    builtAt: index.builtAt,
    sourceFiles: index.sourceFiles.length,
    chunks: index.chunks.length,
    vocabulary: Object.keys(index.idf).length
  });
});

app.post("/api/search", (req, res) => {
  const query = asString(req.body?.query);
  const limit = Math.min(Math.max(asNumber(req.body?.limit, 5), 1), 10);
  if (!query) {
    return res.status(400).json({ error: "query is required" });
  }

  res.json({
    query,
    results: searchLocalIndex(query, limit)
  });
});

app.post("/api/search/cache/flush", (req, res) => {
  clearSearchCache();
  res.json({ ok: true, message: "Search cache cleared." });
});

app.post("/api/browser/research", async (req, res) => {
  const title = asString(req.body?.title, "Browser page");
  const url = asString(req.body?.url);
  const text = cleanWebContext(asString(req.body?.text)).slice(0, 25000);
  if (!text) {
    return res.status(400).json({ error: "text is required" });
  }

  const query = `Summarize this page: ${title}`;
  const packet: ResearchPacket = {
    intent: "research",
    localHits: [],
    webResults: [{
      title,
      link: url,
      snippet: text.slice(0, 700),
      content: limitWords(text, 2000)
    }],
    webStatus: "browser_page",
    spike: calculateSpikePotential(query, text.length),
    plan: buildAnswerPlan(query, "research"),
    retrievedSources: [{
      id: `web-1`,
      title,
      label: title,
      snippet: text.slice(0, 500),
      sourceType: "web",
      uri: url || ""
    }]
  };
  const summary = formatBrowserPageAnswer(title, url, text);
  saveResearchLearning(query, summary, packet);
  res.json({ success: true, summary });
});

app.get("/api/neuromorphic/connectome", (req, res) => {
  res.json(buildConnectome());
});

app.post("/api/neuromorphic/dream", (req, res) => {
  res.json(esokoDream() || { insight: "No recent research to consolidate yet.", topics: [], sourceCount: 0 });
});

app.post("/api/math/solve", (req, res) => {
  const query = asString(req.body?.query || req.body?.problem);
  if (!query) {
    return res.status(400).json({ error: "query is required" });
  }

  const result = parseMathQuestionStructured(query);
  if (!result) {
    return res.status(422).json({
      error: "This math problem is not supported by the local solver yet.",
      supported: [
        "arithmetic",
        "linear equations",
        "percentages",
        "finance formulas",
        "currency conversion",
        "budget splits",
        "geometry",
        "trigonometry",
        "statistics",
        "probability",
        "logic syllogisms"
      ]
    });
  }

  res.json(result);
});

// Local Training Dashboard State (InMemory Persistence)
let isTraining = false;
let trainingProgress = 0; // 0 to 100
let trainingEpoch = 1;
let trainHistory: Array<{ epoch: number; step: number; loss: number; valLoss: number; throughput: number }> = [];
let currentTrainParams = { model: "IFA-Tiny-Brain", lr: 0.0002, epochs: 3, batchSize: 4, loraR: 8, loraAlpha: 16 };
let isFineTunedDeployed = false;
type ConversationTurn = {
  role: "user" | "assistant";
  agentType: string;
  content: string;
  timestamp: string;
};
const conversationMemory: ConversationTurn[] = [];
let conversationSummary = "No conversation summary yet.";
type ConversationFocus = {
  topic: string;
  domain: string;
  selected: string;
  lastOffer: string;
  updatedAt: string;
};
let conversationFocus: ConversationFocus = {
  topic: "",
  domain: "general",
  selected: "",
  lastOffer: "",
  updatedAt: ""
};
let pendingTeaching: { question: string; agentType: string } | null = null;

function resetConversationState() {
  conversationMemory.length = 0;
  conversationSummary = "No conversation summary yet.";
  conversationFocus = {
    topic: "",
    domain: "general",
    selected: "",
    lastOffer: "",
    updatedAt: ""
  };
  pendingTeaching = null;
}

type BrainDocument = {
  file: string;
  title: string;
  text: string;
  score: number;
};

const brainDir = path.join(process.cwd(), "ifa_brain");
const searchRoots = [
  brainDir,
  path.join(process.cwd(), "training_data"),
  path.join(process.cwd(), "data", "processed"),
  path.join(process.cwd(), "data", "raw")
];

type SearchChunk = {
  id: string;
  file: string;
  title: string;
  text: string;
  tokens: string[];
  vector: Record<string, number>;
  norm: number;
};

type SearchIndex = {
  version: string;
  builtAt: string;
  sourceFiles: Array<{ file: string; mtimeMs: number; size: number }>;
  chunks: SearchChunk[];
  idf: Record<string, number>;
};

function ensureLocalBrain() {
  if (!fs.existsSync(brainDir)) {
    fs.mkdirSync(brainDir, { recursive: true });
  }
}

function tokenize(value: string): string[] {
  return value.toLowerCase().match(/[a-z0-9$.,%-]+/g) ?? [];
}

function listSearchFiles(dir: string): string[] {
  if (!fs.existsSync(dir)) return [];
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap(entry => {
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) return listSearchFiles(fullPath);
    if (entry.isFile() && (entry.name.endsWith(".md") || entry.name.endsWith(".txt") || entry.name.endsWith(".jsonl"))) return [fullPath];
    return [];
  });
}

function readBrainFileText(filePath: string) {
  const raw = fs.readFileSync(filePath, "utf-8");
  if (!filePath.endsWith(".jsonl")) return raw;

  return raw.split(/\r?\n/)
    .filter(Boolean)
    .map(line => {
      try {
        const parsed = JSON.parse(line);
        if (Array.isArray(parsed.messages)) {
          return parsed.messages.map((message: any) => message.content).join(" ");
        }
        return [
          parsed.topic,
          parsed.question,
          parsed.instruction,
          parsed.summary,
          Array.isArray(parsed.keyFacts) ? parsed.keyFacts.join(" ") : "",
          parsed.response,
          parsed.text
        ].filter(Boolean).join(" ");
      } catch {
        return line;
      }
    })
    .join("\n");
}

function chunkText(file: string, text: string): SearchChunk[] {
  const title = text.match(/^#\s+(.+)$/m)?.[1] || path.basename(file);
  const words = text.replace(/\s+/g, " ").trim().split(" ");
  const chunkSize = 170;
  const overlap = 35;
  const chunks: SearchChunk[] = [];

  for (let start = 0; start < words.length; start += chunkSize - overlap) {
    const chunk = words.slice(start, start + chunkSize).join(" ").trim();
    if (chunk.length < 40) continue;
    chunks.push({
      id: `${path.relative(process.cwd(), file)}#${chunks.length}`,
      file: path.relative(process.cwd(), file),
      title,
      text: chunk,
      tokens: tokenize(chunk).filter(token => token.length > 2),
      vector: {},
      norm: 0
    });
  }

  return chunks;
}

function vectorize(tokens: string[], idf: Record<string, number>) {
  const counts: Record<string, number> = {};
  for (const token of tokens) {
    counts[token] = (counts[token] ?? 0) + 1;
  }

  const vector: Record<string, number> = {};
  let normSq = 0;
  for (const [token, count] of Object.entries(counts)) {
    const weight = (1 + Math.log(count)) * (idf[token] ?? 1);
    vector[token] = weight;
    normSq += weight * weight;
  }

  return { vector, norm: Math.sqrt(normSq) || 1 };
}

function collectSourceFiles() {
  ensureLocalBrain();
  return searchRoots
    .flatMap(root => listSearchFiles(root))
    .map(file => {
      const stat = fs.statSync(file);
      return { file, mtimeMs: stat.mtimeMs, size: stat.size };
    });
}

function isSearchIndexFresh(index: SearchIndex, sourceFiles: ReturnType<typeof collectSourceFiles>) {
  if (index.version !== "ifa-local-search-v1") return false;
  if (index.sourceFiles.length !== sourceFiles.length) return false;

  const previous = new Map(index.sourceFiles.map(source => [source.file, source]));
  return sourceFiles.every(source => {
    const old = previous.get(path.relative(process.cwd(), source.file));
    return old && old.mtimeMs === source.mtimeMs && old.size === source.size;
  });
}

function buildSearchIndex(): SearchIndex {
  const sourceFiles = collectSourceFiles();
  const chunks = sourceFiles.flatMap(source => chunkText(source.file, readBrainFileText(source.file)));
  const documentFrequency: Record<string, number> = {};

  for (const chunk of chunks) {
    for (const token of new Set(chunk.tokens)) {
      documentFrequency[token] = (documentFrequency[token] ?? 0) + 1;
    }
  }

  const idf: Record<string, number> = {};
  for (const [token, count] of Object.entries(documentFrequency)) {
    idf[token] = Math.log((1 + chunks.length) / (1 + count)) + 1;
  }

  for (const chunk of chunks) {
    const weighted = vectorize(chunk.tokens, idf);
    chunk.vector = weighted.vector;
    chunk.norm = weighted.norm;
  }

  const index = {
    version: "ifa-local-search-v1",
    builtAt: new Date().toISOString(),
    sourceFiles: sourceFiles.map(source => ({
      file: path.relative(process.cwd(), source.file),
      mtimeMs: source.mtimeMs,
      size: source.size
    })),
    chunks,
    idf
  };

  fs.mkdirSync(path.dirname(searchIndexPath), { recursive: true });
  fs.writeFileSync(searchIndexPath, JSON.stringify(index, null, 2));
  return index;
}

function loadSearchIndex(): SearchIndex {
  const sourceFiles = collectSourceFiles();
  if (fs.existsSync(searchIndexPath)) {
    try {
      const index = JSON.parse(fs.readFileSync(searchIndexPath, "utf-8")) as SearchIndex;
      if (isSearchIndexFresh(index, sourceFiles)) return index;
    } catch {
      // Fall through and rebuild the local index.
    }
  }

  return buildSearchIndex();
}

function searchLocalIndex(query: string, limit = 5) {
  const index = loadSearchIndex();
  const queryTokens = tokenize(query).filter(token => token.length > 2);
  const queryVector = vectorize(queryTokens, index.idf);

  return index.chunks
    .map(chunk => {
      let dot = 0;
      for (const [token, weight] of Object.entries(queryVector.vector)) {
        dot += weight * (chunk.vector[token] ?? 0);
      }
      const score = dot / (queryVector.norm * chunk.norm);
      return {
        file: chunk.file,
        title: chunk.title,
        score: Number(score.toFixed(4)),
        preview: chunk.text.slice(0, 700),
        text: chunk.text
      };
    })
    .filter(result => result.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, limit);
}

function readBrainDocuments(query: string): BrainDocument[] {
  return searchLocalIndex(query, 8).map(result => ({
    file: result.file,
    title: result.title,
    text: result.text,
    score: Math.round(result.score * 10000)
  }));
}

function getBrainContext(query: string) {
  const matches = readBrainDocuments(query).filter(doc => doc.score > 0).slice(0, 3);
  if (matches.length === 0) {
    return {
      sources: [] as Array<{ file: string; title: string; score: number }>,
      context: "No exact brain document matched. Use core IFA rules and ask for more training data if needed."
    };
  }

  return {
    sources: matches.map(({ file, title, score }) => ({ file, title, score })),
    context: matches.map(doc => {
      const compact = doc.text.replace(/\s+/g, " ").slice(0, 900);
      return `[${doc.title}] ${compact}`;
    }).join("\n\n")
  };
}

function getQuantFallbackContext() {
  const fallbackFiles = ["market_may_2026.txt", "quant_rules.jsonl"]
    .map(file => {
      const fullPath = path.join(brainDir, file);
      if (!fs.existsSync(fullPath)) return null;
      const text = readBrainFileText(fullPath);
      const title = text.match(/^#\s+(.+)$/m)?.[1] || file;
      return { file, title, text, score: 1 };
    })
    .filter((doc): doc is BrainDocument => Boolean(doc));

  return {
    sources: fallbackFiles.map(({ file, title, score }) => ({ file, title, score })),
    context: fallbackFiles.map(doc => `[${doc.title}] ${doc.text.replace(/\s+/g, " ").slice(0, 900)}`).join("\n\n")
  };
}

function compactSourceList(sources: Array<{ file: string; title: string; score: number }>) {
  return sources.length
    ? sources.map(source => `${source.title} (${source.file})`).join(", ")
    : "No local source matched.";
}

function getRecentConversationContext(limit = 5) {
  const recent = conversationMemory
    .slice(-limit * 2)
    .map(turn => `${turn.role.toUpperCase()}[${turn.agentType}]: ${turn.content.replace(/\s+/g, " ").slice(0, 240)}`)
    .join("\n");
  return [
    `Conversation summary: ${conversationSummary}`,
    recent
  ].filter(Boolean).join("\n");
}

function buildConversationMessages(limit = 12) {
  return conversationMemory
    .slice(-limit * 2)
    .map(turn => ({
      role: turn.role === "assistant" ? "assistant" as const : "user" as const,
      content: turn.content
    }));
}

function buildRetrievalContext(packet: ResearchPacket) {
  const localContext = packet.localHits.length
    ? packet.localHits.map((hit, index) => `${index + 1}. ${hit.title} (${hit.file})\nSource ID: ${hit.sourceId || `local-${index + 1}`}\n${cleanWebContext(hit.preview).slice(0, 300)}`).join("\n\n")
    : "No local retrieval context is available.";

  const webContext = packet.webResults.length
    ? packet.webResults.map((result, index) => `${index + 1}. ${result.title} - ${result.link}\nSource ID: ${result.sourceId || `web-${index + 1}`}\n${result.snippet}`).join("\n\n")
    : packet.webStatus === "web_search_not_configured"
      ? "Live search provider is not configured. Live search is unavailable for this query."
      : packet.webStatus.includes("failed")
        ? `Live search failed with status: ${packet.webStatus}.`
        : `Live search status: ${packet.webStatus}.`;

  return [
    "Retrieved context for this turn:",
    localContext,
    "",
    "Live search summary:",
    webContext
  ].join("\n");
}

function buildModelPrompt(query: string, packet: ResearchPacket, limit = 12) {
  const messages = buildConversationMessages(limit);
  const history = messages
    .map(msg => `${msg.role === "assistant" ? "Assistant" : "User"}: ${msg.content}`)
    .join("\n");
  const retrievalContext = buildRetrievalContext(packet);

  return [
    E_SYSTEM_PROMPT.trim(),
    "",
    "Conversation history:",
    history || "No previous conversation.",
    "",
    retrievalContext,
    "",
    `Search status: ${packet.webStatus}`,
    "",
    `User: ${query}`
  ].join("\n");
}

function updateConversationSummary(query: string, response: string, intent: EsokoIntent) {
  const topic = inferResearchSubject(query);
  const answerLine = responseWithoutSources(response)
    .replace(/[#*_`]/g, "")
    .replace(/\s+/g, " ")
    .slice(0, 220);
  const summaryLine = `${topic} (${intent}): ${answerLine}`;
  const existing = conversationSummary === "No conversation summary yet." ? [] : conversationSummary.split(" | ");
  conversationSummary = [...existing, summaryLine].slice(-8).join(" | ");
  updateConversationFocus(query, response, intent);
}

function inferConversationDomain(text: string, intent: EsokoIntent) {
  const normalized = text.toLowerCase();
  if (/\b(university|college|school|campus|admission|program|degree|course|student|tuition|fees)\b/.test(normalized)) return "education";
  if (intent === "coding" || /\b(code|debug|function|component|api|server)\b/.test(normalized)) return "coding";
  if (intent === "business" || intent === "planning" || /\b(business|startup|customer|revenue|offer|bakery|shop|restaurant|product|service|small budget|pricing|sales|validation)\b/.test(normalized)) return "business";
  if (intent === "finance" || /\b(btc|eth|trade|portfolio|risk limit|position size|stock|crypto)\b/.test(normalized)) return "finance";
  return intent || "general";
}

function extractLastOffer(response: string) {
  const questions = response
    .split(/\r?\n|(?<=[?])\s+/)
    .map(part => part.trim())
    .filter(part => /^(Would you|Do you|Should I|Tell me|Send me|If you want)/i.test(part));
  return questions.at(-1) || "";
}

function updateConversationFocus(query: string, response: string, intent: EsokoIntent) {
  if (!query.trim() || isAffirmativeFollowUp(query)) return;
  const normalized = query.toLowerCase();
  if (intent === "casual" && /\b(what can you do|who are you|how are you|hello|hi|hey)\b/.test(normalized)) {
    return;
  }
  const preference = extractContextSelection(query);
  const isContextualContinuation = isFollowUpQuery(query) || Boolean(preference);
  const previousTopic = conversationFocus.topic;
  const topic = isContextualContinuation && conversationFocus.topic
    ? conversationFocus.topic
    : inferResearchSubject(query);
  const isNewTopic = Boolean(topic && previousTopic && topic !== previousTopic && !isContextualContinuation);
  const combined = `${query}\n${response}`;
  conversationFocus = {
    topic: topic && topic !== "This Topic" ? topic : conversationFocus.topic,
    domain: inferConversationDomain(combined, intent),
    selected: preference || (isNewTopic ? "" : conversationFocus.selected),
    lastOffer: extractLastOffer(response) || conversationFocus.lastOffer,
    updatedAt: new Date().toISOString()
  };
}

function getLedgerMemoryContext() {
  const recentLedger = store.ledger.slice(-10).reverse();
  const recentTrades = store.trades.slice(-10).reverse();
  const localMarket = getLocalMarketData();
  const ledgerLines = recentLedger.length
    ? recentLedger.map(entry => `${entry.timestamp}: ${entry.description} | ${entry.account_debit} <- ${entry.account_credit} | ${entry.amount.toFixed(2)}`)
    : ["No ledger entries beyond initial local state."];
  const tradeLines = recentTrades.length
    ? recentTrades.map(trade => `${trade.timestamp}: ${trade.side} ${trade.quantity} ${trade.symbol} @ ${trade.price.toFixed(2)}`)
    : ["No recent trades recorded."];

  return [
    "Recent ledger rows:",
    ...ledgerLines,
    "Recent trade rows:",
    ...tradeLines,
    `Simulated tick prices: BTC ${prices.BTC?.toFixed(2) ?? "n/a"}, ETH ${prices.ETH?.toFixed(2) ?? "n/a"}, AAPL ${prices.AAPL?.toFixed(2) ?? "n/a"}`,
    `Manual market sync: ${JSON.stringify(localMarket)}`
  ].join("\n");
}

function getRetrievedContext(query: string) {
  const results = query.trim() ? searchLocalIndex(query, 3) : [];
  if (results.length === 0) return "Retrieved local search context: none matched.";

  return [
    "Retrieved local search context:",
    ...results.map(result => `- ${result.title} (${result.file}, score ${result.score}): ${result.preview.replace(/\s+/g, " ").slice(0, 360)}`)
  ].join("\n");
}

function buildRuntimeContext(query = "") {
  const recentConversation = getRecentConversationContext();
  const config = readToolConfig();
  return [
    "Runtime memory packet:",
    `System instruction: ${config.systemInstruction}`,
    `Response shape: ${config.responseShape.join(" -> ")}`,
    getLedgerMemoryContext(),
    getRetrievedContext(query),
    recentConversation ? `Recent conversation:\n${recentConversation}` : "Recent conversation: none yet."
  ].join("\n");
}

function getRuntimeContextBrief(query = "") {
  const searchHits = query.trim() ? searchLocalIndex(query, 2) : [];
  return [
    `Ledger rows checked: ${store.ledger.slice(-10).length}`,
    `Trade rows checked: ${store.trades.slice(-10).length}`,
    `Retrieved documents: ${searchHits.length ? searchHits.map(hit => `${hit.title} (${hit.file})`).join(", ") : "none"}`,
    "Execution status: analysis only; explicit confirmation is required before any trade."
  ].join("\n");
}

function scoreBrainConfidence(localHits: ReturnType<typeof searchLocalIndex>, intent: EsokoIntent, market: ReturnType<typeof getLocalMarketData>) {
  const topScore = localHits[0]?.score ?? 0;
  const sourceScore = Math.min(localHits.length / 5, 1) * 0.25;
  const matchScore = Math.min(topScore / 0.45, 1) * 0.55;
  const marketScore = ["finance", "compliance"].includes(intent) && market.last_updated !== "unknown" ? 0.2 : 0.1;
  const score = Number(Math.min(matchScore + sourceScore + marketScore, 1).toFixed(2));
  return {
    score,
    label: score >= 0.72 ? "high" as const : score >= 0.38 ? "medium" as const : "low" as const
  };
}

function buildBrainPacket(query: string, intent: EsokoIntent): BrainPacket {
  const localHits = query.trim() ? searchLocalIndex(query, 8) : [];
  const market = getLocalMarketData();
  let brain = getBrainContext(query);
  if (intent === "finance" && brain.sources.length === 0) {
    brain = getQuantFallbackContext();
  }
  const confidence = scoreBrainConfidence(localHits, intent, market);

  return {
    query,
    intent,
    localHits,
    brain,
    ledgerRows: store.ledger.slice(-10).reverse(),
    tradeRows: store.trades.slice(-10).reverse(),
    market,
    confidence: confidence.label,
    confidenceScore: confidence.score
  };
}

function extractSymbol(query: string) {
  const known = query.match(/\b(BTC|ETH|AAPL|TSLA|GOOGL)\b/i);
  if (known) return known[1].toUpperCase();
  const blocked = new Set(["BUY", "SELL", "TRADE", "RISK", "CASH", "USD", "ETF"]);
  const match = [...query.matchAll(/\b[A-Z]{2,5}\b/g)].map(item => item[0]).find(token => !blocked.has(token));
  return match || "";
}

function extractDollarAmount(query: string) {
  const match = query.match(/\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)/);
  return match ? Number(match[1].replace(/,/g, "")) : 0;
}

function extractFirstNumber(query: string) {
  const match = query.match(/\b(\d+(?:,\d{3})*(?:\.\d+)?)\b/);
  return match ? Number(match[1].replace(/,/g, "")) : 0;
}

function analyzeBrainPacket(packet: BrainPacket) {
  const normalized = packet.query.toLowerCase();
  const symbol = extractSymbol(packet.query);
  const wantsTrade = /\b(buy|sell|trade|entry|position)\b/.test(normalized);
  const wantsRisk = /\b(risk|size|exposure|stop|loss|safe)\b/.test(normalized);
  const dollarAmount = extractDollarAmount(packet.query);
  const quantity = dollarAmount ? 0 : extractFirstNumber(packet.query);
  const numericAmount = dollarAmount;
  const recentExposure = packet.tradeRows
    .filter(trade => !symbol || trade.symbol === symbol)
    .reduce((total, trade) => total + trade.price * trade.quantity, 0);
  const aboveEma = Number(packet.market.btc_price || 0) >= Number(packet.market["200_ema"] || 0);
  const rsi = Number(packet.market.macro_rsi || 0);
  const riskFlags = [
    numericAmount > 25000 ? "absolute trade ceiling would be breached" : "",
    symbol && ["BTC", "ETH"].includes(symbol) && numericAmount > 5000 ? "high-volatility crypto ceiling would be breached" : "",
    rsi > 70 ? "RSI is overbought" : "",
    recentExposure > 0 ? `recent ${symbol || "portfolio"} exposure exists` : ""
  ].filter(Boolean);

  return {
    symbol,
    wantsTrade,
    wantsRisk,
    numericAmount,
    quantity,
    recentExposure,
    aboveEma,
    rsi,
    riskFlags,
    topSources: packet.localHits.slice(0, 3).map(hit => `${hit.title} (${hit.file})`),
    hasUsefulBrain: packet.confidence !== "low" || packet.brain.sources.length > 0
  };
}

function composeQuantBrainAnswer(packet: BrainPacket) {
  const analysis = analyzeBrainPacket(packet);
  const symbol = analysis.symbol || "the asset";
  const marketLine = packet.market.btc_price
    ? `BTC is $${Number(packet.market.btc_price).toLocaleString()}, RSI is ${analysis.rsi || "unknown"}, and price is ${analysis.aboveEma ? "above" : "below"} the 200-day EMA.`
    : "Market sync is incomplete, so treat this as a rules-based risk review.";
  const decision = analysis.riskFlags.length
    ? "Needs review before any action."
    : analysis.wantsTrade
      ? "Analysis only; wait for explicit confirmation before execution."
      : "No trade action required.";

  return [
    `## ${analysis.symbol || "Market"} View`,
    "",
    `**Signal:** ${marketLine}`,
    "",
    `**Risk Check:** ${analysis.riskFlags.length ? analysis.riskFlags.join("; ") : "No hard local ceiling breach detected from the question."}`,
    "",
    `**Position Logic:** Use the 1-2% account-risk rule first. For ${symbol}, size from account risk divided by entry-to-stop distance, then compare against the $25,000 absolute ceiling and $5,000 high-volatility crypto ceiling.`,
    "",
    `**Action:** ${decision}`
  ].join("\n");
}

function composeAccountingBrainAnswer(packet: BrainPacket) {
  const analysis = analyzeBrainPacket(packet);
  const amount = analysis.numericAmount || 0;
  const quantity = analysis.quantity || 0;
  const symbol = analysis.symbol || "security";
  return [
    "## Ledger Treatment",
    "",
    `**Entry:** ${analysis.wantsTrade ? `Record the proposed ${symbol} transaction only after execution is confirmed.` : "Use double-entry treatment and keep the ledger balanced."}`,
    "",
    `**Debit:** ${analysis.wantsTrade ? "Assets:Securities" : "Relevant asset or expense account"}${amount ? ` for about $${amount.toLocaleString()}` : quantity ? ` for ${quantity.toLocaleString()} units of ${symbol}` : ""}.`,
    "",
    `**Credit:** ${analysis.wantsTrade ? "Assets:Cash" : "Cash, payable, equity, or revenue account depending on the transaction"}.`,
    "",
    `**Control Check:** Recent ledger rows available: ${packet.ledgerRows.length}. Every posted entry must have equal debit and credit value.`
  ].join("\n");
}

function composeComplianceBrainAnswer(packet: BrainPacket) {
  const analysis = analyzeBrainPacket(packet);
  const rejected = analysis.riskFlags.some(flag => flag.includes("ceiling"));
  return [
    "## Compliance Review",
    "",
    `**Decision:** ${rejected ? "Rejected" : analysis.riskFlags.length ? "Needs Review" : "Conditionally Clear"}`,
    "",
    `**Reason:** ${analysis.riskFlags.length ? analysis.riskFlags.join("; ") : "No explicit local compliance breach was detected in the question."}`,
    "",
    "**Rule Applied:** Trades must respect the 1-2% risk rule, the $25,000 absolute ceiling, and the $5,000 high-volatility crypto ceiling.",
    "",
    "**Required Next Step:** Do not execute anything until the user gives explicit confirmation and the final size passes the risk limits."
  ].join("\n");
}

function composeBusinessBrainAnswer(packet: BrainPacket) {
  const latestIdea = store.businessIdeas[store.businessIdeas.length - 1];
  const latestResearch = store.marketResearch[store.marketResearch.length - 1];
  return [
    "## Business Analysis",
    "",
    `**Market:** ${latestResearch ? `${latestResearch.market} / ${latestResearch.segment}` : "Define the target market and customer segment first."}`,
    "",
    `**Customer Problem:** ${latestIdea?.problem || latestResearch?.demandSignals || "State the painful customer problem in one measurable sentence."}`,
    "",
    `**Revenue Logic:** ${latestIdea?.revenueModel || "Choose a simple model: subscription, transaction fee, service package, or usage-based pricing."}`,
    "",
    "**Next Move:** Validate demand with 5-10 real customer conversations, then price the smallest paid offer before building more features."
  ].join("\n");
}

function composeBrainAnswer(packet: BrainPacket) {
  if (packet.intent === "finance") return composeQuantBrainAnswer(packet);
  if (packet.intent === "accounting") return composeAccountingBrainAnswer(packet);
  if (packet.intent === "compliance") return composeComplianceBrainAnswer(packet);
  if (packet.intent === "business" || packet.intent === "planning") return composeBusinessBrainAnswer(packet);
  return "";
}

function isKnownDomainQuery(normalizedQuery: string) {
  return [
    "btc", "eth", "risk", "trade", "buy", "sell", "ema", "rsi", "ledger", "cash",
    "runway", "burn", "business", "market", "tax", "account", "compliance",
    "price", "portfolio", "report", "journal", "legal", "finance", "stock"
  ].some(term => normalizedQuery.includes(term));
}

function isResearchShapedQuery(normalized: string) {
  return (
    /^(what is|what are|who is|who are|when did|where is|why does|why is|how does|how do|explain|compare|define|summarize|tell me about|give me an overview of)\b/.test(normalized) ||
    /\b(law of|meaning of|definition of|overview of|history of|examples of|difference between|pros and cons|advantages|disadvantages)\b/.test(normalized)
  );
}

function classifyEsokoIntent(query: string, requestedAgentType = ""): EsokoIntent {
  const normalized = query.toLowerCase().trim();
  const agent = requestedAgentType.toLowerCase();

  if (!normalized) return "general";
  if (isCasualQuery(normalized)) return "casual";
  if (agent.includes("account") || /\b(ledger|journal|debit|credit|reconcile|balance sheet|transaction)\b/.test(normalized)) return "accounting";
  if (agent.includes("compliance") || /\b(legal|license|compliance|policy|risk limit|approved|permission)\b/.test(normalized)) return "compliance";
  if (/\b(btc|eth|stock|crypto|portfolio|trade|buy|sell|ema|rsi|price|market sync|position size)\b/.test(normalized)) return "finance";
  if (/\b(code|debug|react|python|typescript|javascript|html|css|api|server|bug|function|component|database)\b/.test(normalized)) return "coding";
  if (/\b(write|draft|email|letter|proposal|caption|rewrite|summarize|grammar|script|document)\b/.test(normalized)) return "writing";
  if (/\b(business|startup|customer|revenue|pricing|market research|competitor|offer|launch|sales|validation|bakery|shop|restaurant|product|service)\b/.test(normalized)) return "business";
  if (/\b(plan|strategy|roadmap|steps|schedule|business idea|startup|launch|project)\b/.test(normalized)) return "planning";
  if (isResearchShapedQuery(normalized) || /\b(search|google|website|web|internet|latest|current|research|source|cite|news|find)\b/.test(normalized)) return "research";
  if (/\b(remember|memory|trained|teach|learned|what did i tell you)\b/.test(normalized)) return "memory";

  return "general";
}

function shouldUseWebResearch(query: string, intent: EsokoIntent) {
  const normalized = query.toLowerCase();
  const explicitResearch = /\b(search|research|google|look up|browse|web|internet|latest|current|today|news|source|cite)\b/.test(normalized);
  const implicitLiveResearch = (
    /\b(admission|admissions|deadline|application|apply|requirements?|tuition|fees?|scholarship|campus|official|portal|registration|intake)\b/.test(normalized) ||
    /\b(price|rate|weather|schedule|calendar|opening hours|available|availability|ranking|president|ceo|minister)\b/.test(normalized) ||
    /\b(university|college|school|hospital|embassy|government|agency|company|organization)\b/.test(normalized) && /\b(how much|when|where|which|what are|what is|requirements?|fees?|deadline|apply)\b/.test(normalized)
  );
  if (process.env.ESOKO_AUTO_WEB_SEARCH === "1") {
    return intent === "research" || isResearchShapedQuery(normalized) || /\b(google|website|web|internet|latest|current|today|news|source|cite)\b/.test(normalized);
  }
  return explicitResearch || implicitLiveResearch;
}

function calculateSpikePotential(query: string, localContextLength = 0): SpikeState {
  const words = query.trim().split(/\s+/).filter(Boolean);
  const complexity = Math.min(words.length * 0.1, 0.5);
  const urgency = /\b(today|latest|now|current|news|recent|2026|this week|this month)\b/i.test(query) ? 0.5 : 0;
  const uncertainty = localContextLength < 120 ? 0.4 : localContextLength < 500 ? 0.2 : 0;
  const followUp = /\b(that|those|second point|more|again|continue|it)\b/i.test(query) ? 0.15 : 0;
  const hour = new Date().getHours();
  const fatigue = hour >= 22 || hour < 6 ? 0.1 : 0;
  const threshold = hour >= 22 || hour < 6 ? 0.9 : hour < 11 ? 0.65 : 0.8;
  const voltage = Number(Math.min(complexity + urgency + uncertainty + followUp + fatigue, 1.25).toFixed(2));

  return {
    voltage,
    threshold,
    state: voltage >= threshold ? "SPIKE" : "REST",
    factors: { complexity, urgency, uncertainty, followUp, fatigue }
  };
}

function extractUrls(text: string) {
  return [...text.matchAll(/https?:\/\/[^\s)]+/g)].map(match => match[0]);
}

function stripHtml(html: string) {
  return html
    .replace(/<script[\s\S]*?<\/script>/gi, " ")
    .replace(/<style[\s\S]*?<\/style>/gi, " ")
    .replace(/<[^>]+>/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function cleanWebContext(rawText: string) {
  const junkPatterns = [
    /Image \d+.*/gi,
    /Terms of Service/gi,
    /Privacy Policy/gi,
    /By donating, you agree.*/gi,
    /As a member, you'll also get.*/gi,
    /Click here to.*/gi,
    /Subscribe to our.*/gi,
    /Advertisement/gi,
    /Cookie Policy/gi,
    /All rights reserved/gi
  ];

  let text = rawText
    .replace(/!\[.*?\]\(.*?\)/g, "")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/\*\*/g, "")
    .replace(/https?:\/\/[^\s)]+/g, "")
    .replace(/<script[\s\S]*?<\/script>/gi, " ")
    .replace(/<style[\s\S]*?<\/style>/gi, " ")
    .replace(/<[^>]+>/g, " ");

  for (const pattern of junkPatterns) {
    text = text.replace(pattern, "");
  }

  return text
    .replace(/Vocabulary Quiz/gi, "")
    .replace(/\[\[(\d+)\]\]\(\)/g, "[$1]")
    .replace(/\s*\|\s*/g, " ")
    .replace(/\n\s*\n/g, "\n\n")
    .replace(/[ \t]+/g, " ")
    .replace(/\s+([.,;:!?])/g, "$1")
    .trim();
}

function cleanResearchResults(results: WebResult[]) {
  return results
    .map(result => ({
      ...result,
      title: cleanWebContext(result.title).slice(0, 120) || "Source",
      snippet: cleanWebContext(result.snippet),
      content: cleanWebContext(result.content || result.snippet)
    }))
    .filter(result => result.snippet || result.title);
}

function sourceHostname(link: string) {
  try {
    return new URL(link).hostname.toLowerCase().replace(/^www\./, "");
  } catch {
    return "";
  }
}

function sourceAuthorityScore(query: string, result: WebResult) {
  const normalized = normalizeTeachingText(query);
  const host = sourceHostname(result.link);
  const text = normalizeTeachingText(`${result.title} ${result.snippet} ${result.content || ""} ${host}`);
  let score = 0;

  if (host.endsWith(".gov") || host.endsWith(".gov.rw") || host.includes("worldbank.org") || host.includes("imf.org") || host.includes("un.org")) score += 0.35;
  if (host.endsWith(".edu") || host.endsWith(".ac.rw") || host.includes("mit.edu") || host.includes("harvard.edu")) score += 0.3;
  if (host.includes("reuters.com") || host.includes("apnews.com") || host.includes("bbc.") || host.includes("ft.com")) score += 0.25;
  if (host.includes("wikipedia.org")) score += 0.08;

  if (/\b(university of rwanda|ur|admission|admissions|fees?|tuition|medicine|medical)\b/.test(normalized)) {
    if (host === "ur.ac.rw" || host.endsWith(".ur.ac.rw")) score += 0.55;
    if (host.endsWith(".ac.rw")) score += 0.2;
    if (text.includes("university rwanda") || text.includes("university of rwanda")) score += 0.2;
    if (/\b(admission|fee|tuition|medicine|health sciences|application|requirements)\b/.test(text)) score += 0.15;
  }

  if (/\b(official|deadline|requirements|fees?|tuition|admissions?|application|portal|registration|intake)\b/.test(normalized)) {
    if (/\b(official|admission|fee|tuition|deadline|requirements|application|portal|registration|intake)\b/.test(text)) score += 0.15;
    if (host.includes("free-apply.com") || host.includes("nairaland.com") || host.includes("reddit.com") || host.includes("quora.com")) score -= 0.2;
  }

  if (host.includes("youtube.com") || host.includes("tiktok.com")) score -= 0.1;
  return score;
}

function rankWebResults(query: string, results: WebResult[]) {
  const queryTerms = normalizeTeachingText(query).split(/\s+/).filter(term => term.length > 3);
  return cleanResearchResults(results)
    .map(result => {
      const text = normalizeTeachingText(`${result.title} ${result.snippet} ${result.content || ""}`);
      const overlap = queryTerms.filter(term => text.includes(term)).length / Math.max(queryTerms.length, 1);
      const contentScore = Math.min((result.content || result.snippet || "").length / 4000, 0.25);
      return {
        result,
        score: overlap + contentScore + sourceAuthorityScore(query, result)
      };
    })
    .sort((a, b) => b.score - a.score)
    .map(item => item.result)
    .slice(0, 5);
}

function limitWords(text: string, maxWords = 2000) {
  return text.split(/\s+/).filter(Boolean).slice(0, maxWords).join(" ");
}

type SearchCache = Record<string, { query: string; results: WebResult[]; status: string; timestamp: string }>;

function cacheKey(query: string) {
  return crypto.createHash("sha256").update(query.trim().toLowerCase()).digest("hex");
}

function readSearchCache(): SearchCache {
  if (!fs.existsSync(searchCachePath)) return {};
  try {
    return JSON.parse(fs.readFileSync(searchCachePath, "utf-8")) as SearchCache;
  } catch {
    return {};
  }
}

function writeSearchCache(cache: SearchCache) {
  fs.mkdirSync(path.dirname(searchCachePath), { recursive: true });
  fs.writeFileSync(searchCachePath, JSON.stringify(cache, null, 2));
}

function cleanupStaleSearchCache(maxAgeDays = 30) {
  const cache = readSearchCache();
  const cutoff = Date.now() - maxAgeDays * 24 * 60 * 60 * 1000;
  let changed = false;
  for (const [key, row] of Object.entries(cache)) {
    if (new Date(row.timestamp).getTime() < cutoff) {
      delete cache[key];
      changed = true;
    }
  }
  if (changed) writeSearchCache(cache);
}

function clearSearchCache() {
  writeSearchCache({});
}

async function fetchLiveWeb(query: string): Promise<{ results: WebResult[]; status: string }> {
  const tavilyKey = process.env.TAVILY_API_KEY;
  const googleKey = process.env.GOOGLE_SEARCH_API_KEY;
  const googleCx = process.env.GOOGLE_SEARCH_CX;
  const braveKey = process.env.BRAVE_SEARCH_API_KEY;
  const urls = extractUrls(query);

  if (urls.length) {
    const directResults: WebResult[] = [];
    for (const url of urls.slice(0, 3)) {
      try {
        const response = await fetch(url, { headers: { "User-Agent": "EsokoAI-LocalResearch/1.0" } });
        const html = await response.text();
        const content = stripHtml(html);
        directResults.push({
          title: url,
          link: url,
          snippet: content.slice(0, 500),
          content: limitWords(content, 2000)
        });
      } catch {
        directResults.push({ title: url, link: url, snippet: "Could not fetch this page from the local server." });
      }
    }
    return { results: directResults, status: "direct_url_fetch" };
  }

  if (tavilyKey && !tavilyKey.includes("PASTE_")) {
    try {
      const response = await fetch("https://api.tavily.com/search", {
        method: "POST",
        headers: { "Content-Type": "application/json", "Authorization": `Bearer ${tavilyKey}` },
        body: JSON.stringify({ query, search_depth: "advanced", max_results: 5, include_answer: false, include_raw_content: true })
      });
      const data: any = await response.json();
      const results = Array.isArray(data.results) ? data.results.slice(0, 5).map((item: any) => ({
        title: String(item.title || ""), link: String(item.url || ""), snippet: String(item.content || "").slice(0, 700),
        content: limitWords(cleanWebContext(String(item.raw_content || item.content || "")), 2000)
      })) : [];
      return { results, status: results.length ? "tavily_search" : "tavily_search_empty" };
    } catch { return { results: [], status: "tavily_search_failed" }; }
  }

  if (googleKey && googleCx) {
    try {
      const params = new URLSearchParams({ key: googleKey, cx: googleCx, q: query, num: "5" });
      const response = await fetch(`https://www.googleapis.com/customsearch/v1?${params.toString()}`);
      const data: any = await response.json();
      const results = Array.isArray(data.items) ? data.items.slice(0, 5).map((item: any) => ({
        title: String(item.title || ""), link: String(item.link || ""), snippet: String(item.snippet || ""),
        content: String(item.snippet || "")
      })) : [];
      return { results, status: results.length ? "google_custom_search" : "google_custom_search_empty" };
    } catch { return { results: [], status: "google_custom_search_failed" }; }
  }

  if (braveKey) {
    try {
      const response = await fetch(`https://api.search.brave.com/res/v1/web/search?q=${encodeURIComponent(query)}&count=5`, {
        headers: { "X-Subscription-Token": braveKey, "Accept": "application/json" }
      });
      const data: any = await response.json();
      const results = Array.isArray(data.web?.results) ? data.web.results.slice(0, 5).map((item: any) => ({
        title: String(item.title || ""), link: String(item.url || ""), snippet: String(item.description || ""),
        content: String(item.description || "")
      })) : [];
      return { results, status: results.length ? "brave_search" : "brave_search_empty" };
    } catch { return { results: [], status: "brave_search_failed" }; }
  }

  return { results: [], status: "web_search_not_configured" };
}

async function searchWeb(query: string): Promise<{ results: WebResult[]; status: string }> {
  cleanupStaleSearchCache();
  const key = cacheKey(query);
  const cache = readSearchCache();
  const cached = cache[key];
  const freshCutoff = Date.now() - 24 * 60 * 60 * 1000;
  if (cached && new Date(cached.timestamp).getTime() >= freshCutoff) {
    return { results: rankWebResults(query, cached.results), status: `${cached.status}_cache_hit` };
  }

  const live = await fetchLiveWeb(query);
  if (live.results.length) {
    const ranked = rankWebResults(query, live.results);
    cache[key] = { query, results: ranked, status: live.status, timestamp: new Date().toISOString() };
    writeSearchCache(cache);
    return { results: ranked, status: live.status };
  }
  return live;
}

setInterval(() => cleanupStaleSearchCache(), 24 * 60 * 60 * 1000);
setInterval(() => esokoDream(), 24 * 60 * 60 * 1000);

function needsFreshAnswerData(query: string) {
  return /\b(latest|current|today|news|price|2026|this week|this month|recent|admission|admissions|deadline|application|apply|requirements?|tuition|fees?|scholarship|campus|official|portal|registration|intake)\b/i.test(query);
}

function buildAnswerPlan(query: string, intent: EsokoIntent): AnswerPlan {
  const normalized = query.toLowerCase();
  const title = inferResearchSubject(query);
  const needsFreshData = needsFreshAnswerData(query);
  const preferOfficialSources = needsFreshData || /\b(official|university|government|admission|fees?|deadline|requirements?|law|regulation|price|today|current)\b/.test(normalized);

  if (intent === "casual" && /\b(what can you do|who are you|how are you|hello|hi|hey)\b/.test(normalized)) {
    return {
      mode: "capability",
      title,
      needsFreshData: false,
      preferOfficialSources: false,
      expectedSections: ["capabilities", "continuity", "research behavior"],
      sourcePolicy: "No sources needed for basic assistant capability questions."
    };
  }

  if (intent === "coding" || /\b(code|debug|function|component|api|server|react|typescript|python)\b/.test(normalized)) {
    return {
      mode: "code",
      title,
      needsFreshData,
      preferOfficialSources,
      expectedSections: ["diagnosis", "steps", "code or file references", "verification"],
      sourcePolicy: "Prefer local code context and official docs when current API behavior matters."
    };
  }

  if (/\b(compare|versus|vs|difference|which one|better)\b/.test(normalized)) {
    return {
      mode: "comparison",
      title,
      needsFreshData,
      preferOfficialSources,
      expectedSections: ["comparison table", "recommendation", "next question"],
      sourcePolicy: preferOfficialSources ? "Rank official and primary sources first." : "Use the most directly relevant evidence first."
    };
  }

  if (/\b(admission|admissions|requirements?|fees?|tuition|documents?|checklist|medicine|campus|deadline|application|apply)\b/.test(normalized)) {
    return {
      mode: "checklist",
      title,
      needsFreshData: true,
      preferOfficialSources: true,
      expectedSections: ["direct answer", "checklist", "official-source warning", "sources"],
      sourcePolicy: "Prefer official institution, government, and primary-source pages before aggregators or forums."
    };
  }

  if (intent === "business" || intent === "planning" || /\b(plan|strategy|start|business|budget|customer|market|roadmap)\b/.test(normalized)) {
    return {
      mode: "step_plan",
      title,
      needsFreshData,
      preferOfficialSources,
      expectedSections: ["goal", "steps", "risks", "next move"],
      sourcePolicy: "Use local business memory first; use web only for current market facts."
    };
  }

  if (intent === "research" || needsFreshData) {
    return {
      mode: "research_brief",
      title,
      needsFreshData,
      preferOfficialSources,
      expectedSections: ["direct answer", "key takeaways", "uncertainty", "sources"],
      sourcePolicy: preferOfficialSources ? "Rank official, primary, and recent sources highest." : "Rank direct relevance highest."
    };
  }

  return {
    mode: intent === "general" ? "direct" : "advice",
    title,
    needsFreshData,
    preferOfficialSources,
    expectedSections: ["direct answer", "practical points", "next step"],
    sourcePolicy: "Use concise local knowledge unless the user asks for current facts."
  };
}

async function buildResearchPacket(query: string, intent: EsokoIntent): Promise<ResearchPacket> {
  const localHits: LocalHit[] = query.trim()
    ? searchLocalIndex(query, 5).map((hit, index) => ({ ...hit, sourceId: `local-${index + 1}` }))
    : [];
  const normalized = query.toLowerCase();
  const topLocalScore = localHits[0]?.score ?? 0;
  const localAnswerLooksStrong = topLocalScore >= 0.32 && localHits.some(hit => hit.file.includes("research_memory") || hit.file.includes("conversation_learnings") || hit.file.includes("ifa_business_vault"));
  const plan = buildAnswerPlan(query, intent);
  const needsFreshData = plan.needsFreshData || needsFreshAnswerData(normalized);
  const localContextLength = localHits.map(hit => hit.text).join(" ").length;
  const spike = calculateSpikePotential(query, localContextLength);
  const shouldSearchWeb = shouldUseWebResearch(query, intent) && (spike.state === "SPIKE" || !localAnswerLooksStrong || needsFreshData);
  const web = shouldSearchWeb
    ? await searchWeb(query)
    : { results: [], status: "not_requested" };

  const webResults: WebResult[] = web.results.map((result, index) => ({
    ...result,
    sourceId: `web-${index + 1}`
  }));

  const retrievedSources: RetrievedSource[] = [
    ...localHits.map(hit => ({
      id: hit.sourceId ?? "",
      title: hit.title,
      label: `${hit.title} (local:${hit.file})`,
      snippet: hit.preview || hit.text || "",
      sourceType: "local" as const,
      uri: `local:${hit.file}`
    })),
    ...webResults.map(result => ({
      id: result.sourceId ?? "",
      title: result.title,
      label: `${result.title} - ${result.link}`,
      snippet: result.snippet || result.content || "",
      sourceType: "web" as const,
      uri: result.link || ""
    }))
  ];

  return {
    intent,
    localHits,
    webResults,
    webStatus: web.status,
    spike,
    plan,
    retrievedSources
  };
}

function sourceList(packet: ResearchPacket) {
  return packet.retrievedSources
    .slice(0, 5)
    .map((source, index) => `${index + 1}. ${source.label}`);
}

function normalizeCitationText(text: string) {
  return String(text || "").toLowerCase().replace(/\s+/g, " ").trim();
}

function textMatchesRetrievedSource(packet: ResearchPacket, text: string) {
  const normalizedText = normalizeCitationText(text);
  if (!normalizedText || !packet.retrievedSources.length) return false;
  return packet.retrievedSources.some(source => {
    const normalizedSnippet = normalizeCitationText(source.snippet);
    return normalizedSnippet.includes(normalizedText) || normalizedText.includes(normalizedSnippet);
  });
}

function citation(packet: ResearchPacket, preferred = 1, text = "") {
  if (!text || !textMatchesRetrievedSource(packet, text)) return "";
  const index = packet.retrievedSources.findIndex(source => {
    const normalizedSnippet = normalizeCitationText(source.snippet);
    const normalizedText = normalizeCitationText(text);
    return normalizedSnippet.includes(normalizedText) || normalizedText.includes(normalizedSnippet);
  });
  if (index < 0) return "";
  return ` [${Math.min(preferred, index + 1)}]`;
}

function withCitation(text: string, packet: ResearchPacket, preferred = 1) {
  const clean = text.replace(/\s+\[\d+\]$/g, "").trim();
  return `${clean}${citation(packet, preferred, clean)}`;
}

function localContextSummary(packet: ResearchPacket) {
  if (!packet.localHits.length) return "";
  return packet.localHits
    .slice(0, 2)
    .map(hit => cleanWebContext(hit.text).replace(/\s+/g, " ").slice(0, 220))
    .join(" ");
}

function inferResearchSubject(query: string) {
  const cleaned = query
    .replace(/^(search|google|research|find)\s+/i, "")
    .replace(/^(explain|summarize|what is|what are|tell me about|do you know|do u know|who is|who are|where is|where are|give me|show me|can you explain|can you tell me|please explain)\s+/i, "")
    .replace(/\b(on|for|about|web|internet|online|please|country|nation)\b/gi, " ")
    .replace(/[?!.]/g, " ")
    .replace(/\s+/g, " ")
    .trim();

  if (!cleaned) return "This Topic";
  return cleaned
    .split(" ")
    .filter(Boolean)
    .map(word => word.length <= 3 && word === word.toUpperCase()
      ? word
      : word.charAt(0).toUpperCase() + word.slice(1).toLowerCase())
    .join(" ");
}

function isFollowUpQuery(query: string) {
  return /^(yes|yeah|yep|sure|ok|okay|please do|do it|go ahead|yes go ahead|tell me more|more|continue|go deeper|expand|what about|why|how so|compare it|compare that|second point|first point|third point|that|it|those)\b/i.test(query.trim());
}

function lastConversationTopic() {
  if (conversationFocus.topic) return conversationFocus.topic;
  const previous = [...conversationMemory].reverse().find(turn => turn.role === "user" && turn.content.trim());
  return previous ? inferResearchSubject(previous.content) : "";
}

function lastAssistantMessage() {
  return [...conversationMemory].reverse().find(turn => turn.role === "assistant" && turn.content.trim())?.content || "";
}

function isAffirmativeFollowUp(query: string) {
  return /^(yes|yeah|yep|sure|ok|okay|please do|do it|go ahead|yes go ahead)( please)?[.!?]*$/i.test(query.trim());
}

function isGreetingOrNudge(normalizedQuery: string) {
  return /^(hey|hi|hello|yo|sup|hey yo|hey you|yo u|you there|u there)\b/i.test(normalizedQuery.trim());
}

function extractContextSelection(query: string) {
  const normalized = query.toLowerCase().replace(/[.!?]/g, " ").replace(/\s+/g, " ").trim();
  if (isGreetingOrNudge(normalized) || isCasualQuery(normalized)) return "";
  if (/^(what|who|when|where|why|how|can|could|do|does|is|are|tell|explain|compare|search|research)\b/.test(normalized)) return "";
  if (isFollowUpQuery(normalized)) return "";
  const pref = normalized.match(/^(?:i want|i choose|i prefer|i like|i need|let'?s do|go with|choose|for|about|option is|topic is|program is|course is|degree is|budget is)\s+(.+?)$/)?.[1] || normalized;
  if (pref.split(/\s+/).length > 7) return "";
  if (/^(yes|yeah|yep|sure|ok|okay|go ahead|continue|more)$/.test(pref)) return "";
  return pref.replace(/^(the|a|an)\s+/, "").trim();
}

function titleCase(value: string) {
  const technicalTerms: Record<string, string> = {
    useeffect: "useEffect",
    usestate: "useState",
    usememo: "useMemo",
    usecallback: "useCallback",
    javascript: "JavaScript",
    typescript: "TypeScript",
    react: "React",
    api: "API"
  };
  const normalized = value.toLowerCase().replace(/\s+/g, " ").trim();
  if (technicalTerms[normalized]) return technicalTerms[normalized];
  return value.replace(/\b\w/g, char => char.toUpperCase());
}

function extractOfferOptions(offer: string) {
  const normalized = offer
    .replace(/[?]/g, "")
    .replace(/\bWould you like me to\b/i, "")
    .replace(/\bWould you like\b/i, "")
    .replace(/\bDo you want\b/i, "")
    .replace(/\bcompare\b/i, "")
    .trim();
  return normalized
    .split(/\s*,\s*|\s+or\s+|\s+and\s+/i)
    .map(option => option.replace(/^(a|an|the|me to|or|and)\s+/i, "").trim())
    .filter(option => option.length >= 3 && option.length <= 40)
    .slice(0, 6);
}

function contextualComparison(topic: string, options: string[], domain: string) {
  const cleanOptions = options.length ? options : ["main option", "requirements", "cost", "next step"];
  const rows = cleanOptions.map(option => {
    const label = titleCase(option);
    const check = domain === "education"
      ? option.toLowerCase().includes("fee") || option.toLowerCase().includes("cost")
        ? "Tuition, registration, housing, transport, meals, books, and equipment"
        : option.toLowerCase().includes("admission")
          ? "Deadlines, required documents, grades, exams, and selection rules"
          : option.toLowerCase().includes("campus")
            ? "Location, transport, housing, labs, and daily learning environment"
            : "Exact program name, owning college, duration, requirements, and career path"
      : "What it changes, what evidence is needed, and what decision it supports";
    const why = domain === "education"
      ? "Helps you choose realistically before applying"
      : "Keeps the next decision grounded instead of vague";
    return `| **${label}** | ${check} | ${why} |`;
  });

  return [
    `## ${topic}: Context Comparison`,
    "",
    "| Area | What To Check | Why It Matters |",
    "|------|---------------|----------------|",
    ...rows,
    "",
    "### Best Next Step",
    domain === "education"
      ? "Tell me the exact program or goal, and I will narrow this into a focused checklist."
      : "Tell me which option matters most, and I will turn it into a practical action plan."
  ].join("\n");
}

function domainSelectionGuidance(selection: string, domain: string) {
  if (domain === "education") {
    return [
      "- **Fit:** Confirm the exact program, course, or path and why it matches your goal.",
      "- **Requirements:** Check prerequisites, documents, grades, deadlines, and selection rules.",
      "- **Cost and logistics:** Estimate fees, materials, transport, housing, and time commitment.",
      "- **Outcome:** Look at career path, skills gained, and next-step opportunities."
    ];
  }
  if (domain === "business") {
    return [
      "- **Customer:** Define who wants this and what painful problem it solves.",
      "- **Offer:** Shape the smallest paid version before building too much.",
      "- **Cost and price:** Estimate startup cost, operating cost, price, and margin.",
      "- **Validation:** Test with real people before investing heavily."
    ];
  }
  if (domain === "coding") {
    return [
      "- **Goal:** Define what the feature or bug fix should do.",
      "- **Inputs and outputs:** Make the behavior testable.",
      "- **Implementation area:** Identify the files, API, component, or function involved.",
      "- **Verification:** Run a focused test or manual flow after the change."
    ];
  }
  if (domain === "finance") {
    return [
      "- **Objective:** Define whether this is learning, analysis, risk control, or execution planning.",
      "- **Risk:** Cap downside and avoid guaranteed-return assumptions.",
      "- **Evidence:** Check current price, trend, volatility, and portfolio exposure.",
      "- **Decision rule:** Decide what would make you act, wait, or reject the idea."
    ];
  }
  if (domain === "writing") {
    return [
      "- **Audience:** Decide who will read it and what they need.",
      "- **Purpose:** Choose whether to inform, persuade, summarize, or request action.",
      "- **Tone:** Pick professional, warm, concise, persuasive, or technical.",
      "- **Draft:** Start with a clean version, then revise for clarity."
    ];
  }
  return [
    "- **Goal:** Define what decision or outcome this supports.",
    "- **Context:** Keep the current topic and selected option in view.",
    "- **Evidence:** Use local memory or live research if facts may have changed.",
    "- **Next action:** Turn the answer into a small practical step."
  ];
}

function domainAspectGuidance(aspect: string, domain: string, selected: string) {
  const normalized = aspect.toLowerCase();
  if (domain === "education") {
    if (/\b(fee|fees|cost|tuition|money|price)\b/.test(normalized)) {
      return [
        `For costs${selected ? ` in **${selected}**` : ""}, estimate the full study cost, not tuition only:`,
        "",
        "- **Official charges:** tuition, registration, application, exam, or lab fees.",
        "- **Living costs:** housing, transport, food, phone/internet, and personal costs.",
        "- **Program materials:** books, equipment, uniforms, software, fieldwork, or clinical materials.",
        "- **Buffer:** keep extra money for documents, insurance, and unexpected changes."
      ];
    }
    if (/\b(admission|admissions|requirement|deadline|apply|application)\b/.test(normalized)) {
      return [
        "For admissions, check:",
        "",
        "1. Exact program name.",
        "2. Required subjects or background.",
        "3. Minimum grades or test results.",
        "4. Opening and closing dates.",
        "5. Required documents.",
        "6. Whether selection is competitive, automatic, or interview-based."
      ];
    }
    if (/\b(campus|location|where|hostel|housing)\b/.test(normalized)) {
      return [
        "For campus choice, check:",
        "",
        "- Where the option is actually offered.",
        "- Housing or hostel availability.",
        "- Transport time and cost.",
        "- Labs, library, clinic, workshop, or practical-training access.",
        "- Daily safety, food, and living costs."
      ];
    }
  }
  if (domain === "business") {
    if (/\b(cost|budget|money|price|capital)\b/.test(normalized)) {
      return [
        "For budget, separate:",
        "",
        "- **Startup cost:** tools, registration, first stock, setup, branding.",
        "- **Monthly cost:** rent, transport, utilities, internet, labor, supplies.",
        "- **Revenue test:** how many customers must pay before it survives.",
        "- **Risk buffer:** money kept aside if sales are slower than expected."
      ];
    }
    if (/\b(customers?|market|sell|sales|demand)\b/.test(normalized)) {
      return [
        "For customers, check:",
        "",
        "- Who has the problem now.",
        "- How they solve it today.",
        "- What they already pay for.",
        "- Why they would switch.",
        "- Where you can reach 5-10 real people this week."
      ];
    }
  }
  if (domain === "coding") {
    if (/\b(useeffect|use effect|hook|hooks)\b/.test(normalized)) {
      return [
        `For **${titleCase(aspect)}**${selected ? ` under **${selected}**` : ""}, focus on React behavior:`,
        "",
        "- **Purpose:** `useEffect` runs side effects after render, such as fetching data, syncing state, or subscribing to events.",
        "- **Dependency array:** list every value the effect uses from component scope.",
        "- **Cleanup:** return a cleanup function for timers, subscriptions, or event listeners.",
        "- **Common mistake:** do not use `useEffect` for values that can be calculated during render.",
        "",
        "```tsx",
        "useEffect(() => {",
        "  // side effect here",
        "  return () => {",
        "    // cleanup here",
        "  };",
        "}, [dependency]);",
        "```"
      ];
    }
    return [
      `For **${aspect}**, I would handle it as an implementation slice:`,
      "",
      "1. Define expected behavior.",
      "2. Locate the relevant file/component/API.",
      "3. Make the smallest change.",
      "4. Add or run a focused test.",
      "5. Check the user flow manually."
    ];
  }
  return [
    `For **${aspect}**${selected ? ` under **${selected}**` : ""}, focus on:`,
    "",
    "- what decision it affects,",
    "- what facts are missing,",
    "- what risks or tradeoffs matter,",
    "- and what the next small action should be."
  ];
}

function contextualDetail(topic: string, query: string, domain: string) {
  const normalized = query.toLowerCase();
  const selected = conversationFocus.selected ? titleCase(conversationFocus.selected) : "";
  const scopedTopic = selected ? `${topic}: ${selected}` : topic;
  const aspect = normalized.replace(/^(what about|how about|tell me about|explain|show me)\s+/i, "").replace(/[?!.]/g, "").trim() || query.trim();
  const guidance = domainAspectGuidance(aspect, domain, selected);

  return [
    `## ${scopedTopic}: ${titleCase(aspect)} Check`,
    "",
    ...guidance,
    "",
    "If this depends on current facts, I can use live research automatically when you ask for exact numbers, dates, or official requirements."
  ].join("\n");
}

function answerAffirmativeFollowUp(query: string) {
  const normalized = query.toLowerCase().replace(/[.!?]/g, " ").replace(/\s+/g, " ").trim();
  if (isGreetingOrNudge(normalized) || isCasualQuery(normalized)) return null;
  const previousAssistant = lastAssistantMessage();
  const topic = lastConversationTopic();
  const domain = conversationFocus.domain || inferConversationDomain(`${topic} ${previousAssistant}`, "general");
  const selectedOption = extractContextSelection(query);

  if (selectedOption && topic) {
    const optionTitle = titleCase(selectedOption);
    conversationFocus.selected = selectedOption;
    conversationFocus.updatedAt = new Date().toISOString();
    return [
      `## ${topic}: ${optionTitle} Path`,
      "",
      `Good choice. For **${optionTitle}**, I would check these items next:`,
      "",
      ...domainSelectionGuidance(selectedOption, domain),
      "",
      "### Next Step Checklist",
      "1. Confirm the exact goal.",
      "2. List the requirements or constraints.",
      "3. Estimate cost, effort, and risk.",
      "4. Identify what facts may need live research.",
      "5. Choose the smallest useful next action.",
      "",
      `If you need exact current facts, ask naturally, for example: **what are the current requirements for ${topic} ${optionTitle}?**`
    ].join("\n");
  }

  if (!isAffirmativeFollowUp(query)) {
    if (isFollowUpQuery(query) && topic) return contextualDetail(topic, query, domain);
    return null;
  }

  const options = extractOfferOptions(conversationFocus.lastOffer || previousAssistant);
  if (topic && (options.length || /compare|comparison/i.test(previousAssistant))) {
    return contextualComparison(topic, options, domain);
  }

  if (/compare|comparison/i.test(previousAssistant)) {
    return [
      "Sure. I can compare it, but I need the two options.",
      "",
      "Send them like this: **compare A vs B**, and I will give you a clear table with pros, cons, cost, risk, and best choice."
    ].join("\n");
  }

  return [
    "Sure. I can continue.",
    "",
    topic
      ? `Do you want me to go deeper on **${topic}**, make a comparison, or turn it into an action plan?`
      : "Tell me whether you want a comparison, action plan, example, or deeper explanation."
  ].join("\n");
}

function normalizeQueryForBrain(query: string) {
  const trimmed = query.trim();
  if (!trimmed) return trimmed;
  if (isFollowUpQuery(trimmed)) {
    const topic = lastConversationTopic();
    return topic ? `${trimmed} about ${topic}` : trimmed;
  }
  return trimmed;
}

function isPlaceSubject(subject: string, points: string[]) {
  const normalized = subject.toLowerCase();
  if (/\b(university|college|school|campus|admission|tuition|fees)\b/.test(normalized)) return false;
  const knownPlaces = /\b(rwanda|kenya|uganda|tanzania|burundi|congo|nigeria|ghana|ethiopia|south africa|united states|china|india|france|germany|kigali|nairobi|kampala)\b/.test(normalized);
  if (knownPlaces) return true;
  const haystack = points.join(" ").toLowerCase();
  return new RegExp(`\\b${normalized}\\b.{0,80}\\b(country|republic|capital|population|government|landlocked|nation)\\b`, "i").test(haystack);
}

function splitCleanSentences(text: string) {
  return cleanWebContext(text)
    .split(/(?<=[.!?])\s+/)
    .map(sentence => sentence.trim())
    .filter(sentence =>
      sentence.length >= 35 &&
      sentence.length <= 260 &&
      !/(cookie|subscribe|privacy|terms|click|advertisement|image \d+|direct definition|key pillars|quant insight|core identity|practical relevance|topic being asked|best answer should)/i.test(sentence)
    );
}

function selectSynthesisPoints(query: string, packet: ResearchPacket) {
  const terms = normalizeTeachingText(query)
    .split(/\s+/)
    .filter(term => term.length > 3);
  const cleanedWeb = cleanResearchResults(packet.webResults);
  const webText = cleanedWeb.map(result => `${result.title}. ${result.content || result.snippet}`).join(" ");
  const localText = packet.localHits.map(hit => hit.text).join(" ");
  const sentences = splitCleanSentences(`${webText} ${localText}`);

  return sentences
    .map(sentence => ({
      sentence,
      score: terms.reduce((total, term) => total + (sentence.toLowerCase().includes(term) ? 1 : 0), 0)
    }))
    .sort((a, b) => b.score - a.score || b.sentence.length - a.sentence.length)
    .map(item => item.sentence)
    .filter((sentence, index, rows) => rows.findIndex(row => normalizeTeachingText(row) === normalizeTeachingText(sentence)) === index)
    .slice(0, 6);
}

function inferThemes(points: string[]) {
  const text = points.join(" ").toLowerCase();
  const themes = [
    { term: "growth", label: "growth" },
    { term: "inflation", label: "inflation" },
    { term: "employment", label: "employment" },
    { term: "unemployment", label: "employment" },
    { term: "interest", label: "interest rates" },
    { term: "policy", label: "policy decisions" },
    { term: "trade", label: "trade" },
    { term: "productivity", label: "productivity" },
    { term: "research", label: "research evidence" },
    { term: "market", label: "market behavior" }
  ]
    .filter(theme => text.includes(theme.term))
    .map(theme => theme.label);

  return [...new Set(themes)].slice(0, 4);
}

function isEconomicSubject(subject: string) {
  return /\b(economic|economics|microeconomics|macroeconomics|inflation|gdp|supply|demand|money|price|market|trade|finance|stock|bond|rate|revenue|cost|profit)\b/i.test(subject);
}

function inferDirectDefinition(subject: string, points: string[] = []) {
  const normalized = subject.toLowerCase();
  if (normalized.includes("university of rwanda")) {
    return "The University of Rwanda is Rwanda's main public higher-education institution, formed in 2013 by merging several public colleges and universities.";
  }
  if (normalized === "rwanda" || normalized.includes("rwanda")) {
    return "Rwanda is a landlocked country in East Africa whose capital is Kigali, known for its hilly landscape, post-genocide recovery, governance reforms, and long-term development agenda.";
  }
  if (normalized.includes("macroeconomic")) {
    return "Macroeconomics is the study of how an entire economy behaves, including output, inflation, employment, interest rates, trade, debt, and long-run growth.";
  }
  if (normalized.includes("microeconomic")) {
    return "Microeconomics is the study of how individuals, households, and firms make choices under scarcity and how those choices shape prices, demand, supply, and market outcomes.";
  }
  if (normalized.includes("supply") && normalized.includes("demand")) {
    return "The law of supply and demand explains how market prices move toward equilibrium as buyers demand more or less of a good and sellers supply more or less of it.";
  }
  if (normalized.includes("velocity") && normalized.includes("money")) {
    return "The velocity of money measures how quickly money circulates through an economy by showing how often each unit of currency is used to buy goods and services in a period.";
  }
  if (normalized.includes("inflation")) {
    return "Inflation is a sustained increase in the general price level, which reduces purchasing power and changes the real value of wages, savings, debt, and investment returns.";
  }
  if (normalized.includes("gdp") || normalized.includes("gross domestic product")) {
    return "Gross domestic product is the total market value of final goods and services produced within an economy during a specific period.";
  }

  const directContextDefinition = points.find(point => {
    const cleanedPoint = point.replace(/\s+/g, " ").replace(/^[-#*\s]+/, "").trim();
    const clean = cleanedPoint.toLowerCase();
    const headWord = normalized.split(" ")[0];
    return new RegExp(`^(${headWord}s?|a ${headWord}|an ${headWord}|the ${headWord})\\b.{0,80}\\b(is|are|refers to|means|is defined as)\\b`, "i").test(cleanedPoint) &&
      !/(topic being asked|best answer should|direct definition|key pillars|quant insight|core identity|practical relevance|main characteristics|examples:)/i.test(point);
  });
  if (directContextDefinition) {
    return directContextDefinition.replace(/\s+/g, " ").replace(/^[-#*\s]+/, "").trim();
  }

  return `${subject} is best explained by its definition, main characteristics, common uses, and the most relevant facts available from current sources.`;
}

function specificExamplesFromContext(points: string[], fallbackSubject: string) {
  const normalized = fallbackSubject.toLowerCase();
  if (normalized.includes("university of rwanda")) {
    return [
      "It is a public university with colleges covering fields such as science and technology, medicine and health sciences, business and economics, education, arts and social sciences, and agriculture.",
      "For a student, the useful research angles are admission requirements, programs, campus location, fees, scholarship options, and career outcomes.",
      "For deeper research, ask for the latest admissions or a specific college so I can focus the answer instead of giving a broad overview."
    ];
  }
  if (normalized.includes("rwanda")) {
    return [
      "Kigali is Rwanda's capital and the country's main political and economic center.",
      "Rwanda's development agenda includes Vision 2050, which focuses on higher living standards, economic transformation, and long-term human development.",
      "The country is widely associated with the 1994 genocide against the Tutsi and its subsequent reconstruction, reconciliation, and institution-building efforts."
    ];
  }
  if (normalized.includes("microeconomic")) {
    return [
      "A coffee price increase can reduce quantity demanded when consumers switch to tea or home brewing.",
      "A firm facing higher labor costs may raise prices, reduce output, or adopt automation.",
      "A shortage occurs when the market price is below equilibrium and buyers want more than sellers provide."
    ];
  }
  if (normalized.includes("supply") && normalized.includes("demand")) {
    return [
      "If demand for bread rises while bakeries produce the same amount, price pressure moves upward.",
      "If producers expand supply after a price increase, competition can pull prices back toward equilibrium.",
      "If a drought reduces crop supply, prices can rise even when consumer preferences are unchanged."
    ];
  }
  if (normalized.includes("velocity") && normalized.includes("money")) {
    return [
      "Higher velocity means the same dollar supports more transactions over a period.",
      "Lower velocity can signal households and firms are holding cash instead of spending or investing.",
      "Velocity is commonly interpreted alongside money supply, output, and inflation pressure."
    ];
  }

  const examples = points
    .filter(point => isEconomicSubject(fallbackSubject)
      ? /\b(for example|such as|including|measures|tracks|price|demand|supply|inflation|growth|interest|employment|gdp|cpi|money)\b/i.test(point)
      : true)
    .map(point => point
      .replace(/\s+/g, " ")
      .replace(/^#+\s*/, "")
      .replace(/^examples?:\s*-?\s*/i, "")
      .replace(/^\[\d+\]\s*-?\s*/, "")
      .replace(/^[-*]\s*/, "")
      .replace(/\s+\[\d+\]$/g, "")
      .trim())
    .filter(point => !/(discussion paper|about -|research team|all our high quality|source|homepage|what is|defined|definition|direct definition|key pillars|quant insight|core identity|practical relevance|main characteristics|topic being asked)/i.test(point))
    .filter((point, index, rows) => rows.findIndex(row => normalizeTeachingText(row.replace(/\[\d+\]/g, "")) === normalizeTeachingText(point.replace(/\[\d+\]/g, ""))) === index)
    .slice(0, 3);

  if (examples.length >= 3) return examples;

  const fallbackExamples = normalized.includes("microeconomic")
    ? [
        "A coffee price increase can reduce quantity demanded when consumers switch to tea or home brewing.",
        "A firm facing higher labor costs may raise prices, reduce output, or adopt automation.",
        "A shortage occurs when the market price is below equilibrium and buyers want more than sellers provide."
      ]
    : normalized.includes("supply") && normalized.includes("demand")
      ? [
          "If demand for bread rises while bakeries produce the same amount, price pressure moves upward.",
          "If producers expand supply after a price increase, competition can pull prices back toward equilibrium.",
          "If a drought reduces crop supply, prices can rise even when consumer preferences are unchanged."
        ]
      : normalized.includes("velocity") && normalized.includes("money")
        ? [
            "Higher velocity means the same dollar supports more transactions over a period.",
            "Lower velocity can signal households and firms are holding cash instead of spending or investing.",
            "Velocity is commonly interpreted alongside money supply, output, and inflation pressure."
          ]
        : isEconomicSubject(fallbackSubject)
          ? [
              "GDP shows total economic output.",
              "CPI tracks inflation through consumer prices.",
              "Interest rates influence borrowing, investment, and asset valuation."
            ]
          : [
              `${fallbackSubject} can be understood by its definition, main characteristics, and common uses.`,
              `A practical explanation of ${fallbackSubject.toLowerCase()} should include where it appears and why people care about it.`,
              `Good examples should come from the most relevant source context rather than unrelated financial indicators.`
            ];

  return [...examples, ...fallbackExamples].slice(0, 3);
}

function formatSynthesizedResearchAnswer(query: string, packet: ResearchPacket) {
  const subject = inferResearchSubject(query);
  const points = selectSynthesisPoints(query, packet);
  const sources = sourceList(packet);
  const plan = packet.plan;
  const title = plan.title.length > 3 ? plan.title : subject.length > 3 ? subject : "Research";
  const normalizedSubject = subject.toLowerCase();
  const themes = inferThemes(points);
  const definition = inferDirectDefinition(subject, points);
  const examples = specificExamplesFromContext(points, subject);
  const isPlace = isPlaceSubject(subject, points);

  if (normalizedSubject.includes("macroeconomic")) {
    return [
      "## Macroeconomics",
      "",
      `**Direct Answer:** ${withCitation(definition, packet, 1)} Macroeconomics connects broad indicators such as GDP, inflation, employment, and interest rates to explain the direction and health of an economy${citation(packet, 2)}.`,
      "",
      "**Key Takeaways:**",
      `- ${withCitation("Aggregate output: GDP measures the value of goods and services produced across the whole economy.", packet, 1)}`,
      `- ${withCitation("Price stability: CPI and inflation show whether purchasing power is rising or falling.", packet, 2)}`,
      `- ${withCitation("Policy transmission: Interest rates influence borrowing, investment, employment, and asset prices.", packet, 3)}`,
      ...examples.map((example, index) => `- ${withCitation(example, packet, index + 1)}`),
      `- ${withCitation("Quant insight: compare GDP growth, inflation, employment, and interest-rate direction together; a single macro indicator rarely gives a reliable investment signal alone.", packet, 1)}`,
      "",
      sources.length ? `Sources:\n${sources.join("\n")}` : ""
    ].join("\n").trim();
  }

  const themePhrase = themes.length
    ? themes.join(", ")
    : isEconomicSubject(subject)
      ? "incentives, prices, quantities, policy effects, and market behavior"
      : isPlace
        ? "geography, governance, development strategy, demographics, and current policy priorities"
      : "definition, characteristics, common uses, and practical relevance";
  const bullets = isEconomicSubject(subject)
    ? [
        `- Core mechanism: ${subject} works through ${themePhrase}.`,
        "- Decision unit: Identify who is making the choice, what constraint they face, and what trade-off changes their behavior.",
        "- Market outcome: Track how the concept affects price, quantity, output, inflation, or capital allocation."
      ]
    : isPlace
      ? [
          `- Geography and identity: ${subject} is best understood through its location, capital, population, languages, and regional role.`,
          "- Governance and development: National strategy, public institutions, and long-term planning shape the country's development path.",
          "- Current relevance: Historical context connects directly to today's economy, social development, technology policy, and investment climate."
        ]
      : [
        `- Definition: ${subject} should be described by its category, purpose, and distinguishing traits.`,
        `- Main characteristics: The most useful details are the features, uses, or behaviors that make ${subject.toLowerCase()} distinct.`,
        "- Practical relevance: The answer should connect the topic to everyday use, decisions, benefits, risks, or current evidence."
      ];
  const insight = isEconomicSubject(subject)
    ? `For financial analysis, translate ${subject.toLowerCase()} into measurable variables: price, volume, income, rates, inflation, or output. The useful signal is how those variables change expected cash flows, risk, or valuation.`
    : isPlace
      ? `For practical analysis, evaluate ${subject} through current policy priorities, development indicators, infrastructure, governance quality, and sector opportunities rather than relying on isolated facts.`
    : `For practical analysis, connect ${subject.toLowerCase()} to decisions: what it is, how it is used, what benefits or risks it creates, and what evidence would change the conclusion.`;

  const sourceCheck = packet.plan.preferOfficialSources ? `- Source check: ${packet.plan.sourcePolicy}` : "";
  return [
    `## ${title}`,
    "",
    `**Direct Answer:** ${withCitation(definition, packet, 1)}`,
    "",
    plan.mode === "checklist" ? "**Checklist:**" : "**Key Takeaways:**",
    ...bullets.map((bullet, index) => `- ${withCitation(bullet.replace(/^-\s*/, ""), packet, index + 1)}`),
    ...examples.map((example, index) => `- ${withCitation(example, packet, index + 1)}`),
    `- ${withCitation(insight, packet, 1)}`,
    sourceCheck,
    "",
    sources.length ? `Sources:\n${sources.join("\n")}` : ""
  ].filter((line, index, rows) => line || rows[index - 1] !== "").join("\n").trim();
}

function formatBrowserPageAnswer(title: string, url: string, text: string) {
  const cleanTitle = cleanWebContext(title) || "Browser Page";
  const points = splitCleanSentences(text).slice(0, 5);
  const direct = points.slice(0, 2).join(" ") || "The page content was received, but it does not contain enough clean text for a detailed summary.";
  const takeaways = (points.length ? points : [direct])
    .slice(0, 4)
    .map(point => `- ${point.replace(/\s+/g, " ")} [1]`);

  return [
    `## ${cleanTitle}`,
    "",
    `**Direct Answer:** ${direct} [1]`,
    "",
    "**Key Takeaways:**",
    ...takeaways,
    "",
    `Sources:\n1. ${cleanTitle}${url ? ` - ${url}` : ""}`
  ].join("\n").trim();
}

function responseWithoutSources(response: string) {
  return response.replace(/\n+Sources:\n[\s\S]*$/i, "").trim();
}

function hasTemplateLeak(text: string) {
  return /\b(topic being asked|best answer should|cleaned results|synthesized signals|local memory|retrieval process|core identity: define what|practical relevance: explain where|main characteristics: identify the features)\b/i.test(text);
}

function sanitizeProfessionalResponse(response: string) {
  return response
    .replace(/^\s*(based on my search|i searched|i found|after reviewing|i reviewed)[^\n]*\n+/gi, "")
    .split(/\r?\n/)
    .filter(line => !hasTemplateLeak(line))
    .join("\n")
    .replace(/\[\[(\d+)\]\]\(\)/g, "[$1]")
    .replace(/(\[\d+\])\s+\1/g, "$1")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function evaluateResponseQuality(query: string, response: string, sources: string[] = []) {
  const issues: string[] = [];
  let score = 1;
  const subject = inferResearchSubject(query);
  const normalizedResponse = normalizeTeachingText(response);
  const normalizedSubject = normalizeTeachingText(subject);
  const isCasual = isCasualQuery(query.toLowerCase());
  const expectsCitations = sources.length > 0 && !isCasual;

  if (hasTemplateLeak(response)) {
    issues.push("template_leak");
    score -= 0.35;
  }
  if (!response.trim()) {
    issues.push("empty_response");
    score -= 0.6;
  }
  if (response.length < 80 && !isCasual) {
    issues.push("too_short");
    score -= 0.2;
  }
  if (!isCasual && normalizedSubject && normalizedSubject !== "this topic" && !normalizedResponse.includes(normalizedSubject.split(" ")[0])) {
    issues.push("topic_mismatch");
    score -= 0.2;
  }
  if (expectsCitations && !/\[\d+\]/.test(response)) {
    issues.push("missing_citations");
    score -= 0.25;
  }
  if (/cleaned results|synthesized signals|local memory|retrieval process/i.test(response)) {
    issues.push("process_talk");
    score -= 0.25;
  }

  return {
    score: Number(Math.max(0, Math.min(score, 1)).toFixed(2)),
    issues,
    passed: score >= 0.72
  };
}

function shouldAddFollowUp(response: string, intent: EsokoIntent) {
  if (!response.trim() || response.length < 90) return false;
  if (intent === "casual" || intent === "memory") return false;
  if (/Search cache cleared|Thank you\. I trained/i.test(response)) return false;
  if (/\*\*Decision:\*\*\s*Rejected/i.test(response)) return false;
  if (/Would you like|Do you want|Should I\b/i.test(response.slice(-260))) return false;
  return true;
}

function relevantFollowUpQuestion(query: string, intent: EsokoIntent, response: string) {
  const subject = inferResearchSubject(query);
  const normalized = query.toLowerCase();
  if (intent === "finance") {
    return "Would you like me to turn this into a position-size checklist using your account risk limit?";
  }
  if (intent === "accounting") {
    return "Would you like me to draft the exact journal entry format for this transaction?";
  }
  if (intent === "compliance") {
    return "Would you like a safer alternative that stays inside the local risk rules?";
  }
  if (intent === "business" || intent === "planning") {
    return "Would you like a simple next-step plan or customer validation script for this?";
  }
  if (intent === "coding") {
    return "Would you like me to inspect the related file and suggest the next fix?";
  }
  if (normalized.includes("university") || /\b(college|school|campus|admission|degree|program)\b/.test(response.toLowerCase())) {
    return "Would you like me to compare programs, admissions, fees, or campuses?";
  }
  if (isPlaceSubject(subject, [response])) {
    return `Would you like a deeper profile on ${subject}'s economy, policy strategy, tourism, or technology sector?`;
  }
  if (/\b(compare|versus|vs)\b/.test(normalized)) {
    return "Would you like a side-by-side table with the most important differences?";
  }
  return `Would you like a comparison, timeline, or practical action plan for ${subject.toLowerCase()}?`;
}

function addRelevantFollowUp(query: string, response: string, intent: EsokoIntent) {
  const clean = sanitizeProfessionalResponse(response);
  if (!shouldAddFollowUp(clean, intent)) return clean;
  const followUp = relevantFollowUpQuestion(query, intent, clean);
  conversationFocus.lastOffer = followUp;
  conversationFocus.updatedAt = new Date().toISOString();
  return `${clean}\n\n${followUp}`;
}

function extractKeyFacts(response: string) {
  return responseWithoutSources(response)
    .split(/\r?\n/)
    .map(line => line.replace(/^[-*]\s*/, "").trim())
    .filter(line =>
      line.length > 35 &&
      !line.startsWith("##") &&
      !line.includes("Direct Definition") &&
      !line.includes("Direct Answer") &&
      !line.includes("Key Pillars") &&
      !line.includes("Key Takeaways") &&
      !line.includes("Examples") &&
      !line.includes("Quant Insight")
    )
    .slice(0, 6);
}

function appendJsonl(filePath: string, row: Record<string, unknown>) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.appendFileSync(filePath, JSON.stringify(row) + "\n");
}

function canonicalResearchKey(value: string) {
  return normalizeTeachingText(value)
    .replace(/\b(search|google|research|find|explain|define|summarize|what|is|are|the|a|an|again|please|tell|me|about)\b/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function hasSimilarResearchLearning(topic: string, question: string) {
  if (!fs.existsSync(researchMemoryPath)) return false;
  const normalizedTopic = canonicalResearchKey(topic);
  const normalizedQuestion = canonicalResearchKey(question);
  return fs.readFileSync(researchMemoryPath, "utf-8")
    .split(/\r?\n/)
    .filter(Boolean)
    .some(line => {
      try {
        const row = JSON.parse(line);
        const rowTopic = canonicalResearchKey(String(row.topic || ""));
        const rowQuestion = canonicalResearchKey(String(row.question || ""));
        return rowTopic === normalizedTopic ||
          rowTopic === normalizedQuestion ||
          rowQuestion === normalizedQuestion ||
          teachingSimilarity(rowQuestion, normalizedQuestion) >= 0.72;
      } catch {
        return false;
      }
    });
}

function saveResearchLearning(query: string, response: string, packet: ResearchPacket) {
  if (!query.trim() || (!response.includes("**Direct Definition:**") && !response.includes("**Direct Answer:**"))) return;
  const quality = evaluateResponseQuality(query, response, sourceList(packet));
  if (quality.score < 0.50) return;
  const topic = inferResearchSubject(query);
  if (hasSimilarResearchLearning(topic, query)) return;
  const summary = responseWithoutSources(response);
  const keyFacts = extractKeyFacts(response);
  const sources = sourceList(packet);
  const row = {
    type: "research_learning",
    topic,
    question: query,
    summary,
    keyFacts,
    sources,
    qualityScore: quality.score,
    createdAt: new Date().toISOString()
  };

  appendJsonl(researchMemoryPath, row);
  setImmediate(() => buildSearchIndex());
}

function saveConversationLearning(query: string, response: string, intent: EsokoIntent, source = "chat_response") {
  if (!query.trim() || response.length < 60 || intent === "casual" || intent === "memory") return;
  const quality = evaluateResponseQuality(query, response);
  if (quality.score < 0.50) return;
  appendJsonl(conversationLearningPath, {
    type: "conversation_learning",
    topic: inferResearchSubject(query),
    intent,
    question: query,
    source,
    qualityScore: quality.score,
    summary: responseWithoutSources(response),
    keyFacts: extractKeyFacts(response),
    createdAt: new Date().toISOString()
  });
  buildSearchIndex();
}

function tagsForText(text: string) {
  const stop = new Set(["what", "when", "where", "why", "how", "the", "and", "for", "with", "from", "that", "this", "about", "into", "your", "you", "are", "was", "were", "search", "explain"]);
  return normalizeTeachingText(text)
    .split(/\s+/)
    .filter(token => token.length > 3 && !stop.has(token))
    .slice(0, 8);
}

function buildConnectome() {
  const cache = readSearchCache();
  const rows = Object.values(cache).slice(-40).map((row, index) => ({
    id: index,
    label: inferResearchSubject(row.query).slice(0, 28),
    query: row.query,
    tags: tagsForText(`${row.query} ${row.results.map(result => result.title).join(" ")}`),
    strength: 1,
    timestamp: row.timestamp
  }));

  const nodes = rows.map((row, index) => ({
    ...row,
    strength: rows.filter(other => other.tags.some(tag => row.tags.includes(tag))).length,
    x: 40 + ((index * 73) % 520),
    y: 35 + ((index * 47) % 220)
  }));

  const links: Array<{ source: number; target: number; strength: number; dreamed?: boolean }> = [];
  for (let i = 0; i < nodes.length; i += 1) {
    for (let j = i + 1; j < nodes.length; j += 1) {
      const overlap = nodes[i].tags.filter(tag => nodes[j].tags.includes(tag)).length;
      if (overlap > 0) links.push({ source: nodes[i].id, target: nodes[j].id, strength: overlap });
    }
  }

  return { nodes, links };
}

function esokoDream() {
  const cache = Object.values(readSearchCache());
  const cutoff = Date.now() - 24 * 60 * 60 * 1000;
  const recent = cache.filter(row => new Date(row.timestamp).getTime() >= cutoff);
  if (!recent.length) return null;
  const themes = new Map<string, number>();
  for (const row of recent) {
    for (const tag of tagsForText(row.query)) {
      themes.set(tag, (themes.get(tag) ?? 0) + 1);
    }
  }
  const top = [...themes.entries()].sort((a, b) => b[1] - a[1]).slice(0, 5).map(([tag]) => tag);
  const insight = `Recent research clustered around ${top.join(", ") || "general learning"}. The strongest next move is to connect these topics into one practical brief before adding more sources.`;
  appendJsonl(path.join(process.cwd(), "data", "raw", "dreams.jsonl"), {
    type: "dream",
    insight,
    topics: top,
    sourceCount: recent.length,
    createdAt: new Date().toISOString()
  });
  return { insight, topics: top, sourceCount: recent.length };
}

function composeGeneralEsokoAnswer(query: string, packet: ResearchPacket) {
  const normalized = query.toLowerCase();
  const sources = sourceList(packet);
  const localSummary = localContextSummary(packet);

  if (packet.intent === "casual") {
    if (normalized.includes("what can you do")) {
      return [
        "I can help with research, writing, coding, planning, business strategy, learning, and IFA finance work.",
        "",
        "I can also follow the conversation across turns. For example, if you ask about the University of Rwanda, then say “yes go ahead,” then “I want medicine,” I should keep that context and narrow the answer instead of starting over.",
        "",
        "When a question needs fresh facts like admissions, fees, deadlines, prices, or official requirements, I can trigger live research automatically without you needing to write the word “search.”"
      ].join("\n");
    }
    if (normalized.includes("advice")) {
      return [
        "Yes, I can give advice, but I will keep it practical and honest.",
        "",
        "I can help you think through choices, compare options, spot risks, make a plan, or prepare questions to ask an expert. For finance, legal, medical, or other high-stakes topics, I can give educational guidance and risk checks, but not replace a licensed professional.",
        "",
        "Tell me the situation, your goal, and what options you are considering."
      ].join("\n");
    }
    if (normalized.includes("who are you")) {
      return "I am Esoko AI, a self-contained assistant for research, writing, coding, planning, and IFA finance tasks. I use local memory first, and web search when a search provider is connected.";
    }
    if (normalized.includes("how are you")) {
      return "I'm doing well and ready to help. What are we working on today: advice, research, writing, code, business, or finance?";
    }
    return "Hey, I'm here. What would you like to work on?";
  }

  const simpleWhatMatch = normalized.match(/^what is ([a-z0-9\s-]+)\??$/);
  if (simpleWhatMatch) {
    const subject = simpleWhatMatch[1].trim();
    const simpleFacts: Record<string, string> = {
      water: "Water is a clear liquid made of hydrogen and oxygen. Its chemical formula is H2O, and it is essential for life, drinking, farming, cleaning, and many natural processes.",
      ai: "AI, or artificial intelligence, is software designed to perform tasks that normally need human intelligence, such as answering questions, recognizing patterns, writing text, and helping with decisions.",
      internet: "The internet is a global network of connected computers and servers that lets people share information, communicate, and access websites and online services.",
      computer: "A computer is an electronic machine that stores, processes, and displays information by following instructions called programs.",
      rwanda: "Rwanda is a landlocked country in East Africa. Its capital is Kigali, and it is known for its hilly landscape, Kinyarwanda language, post-1994 reconstruction, growing services sector, and long-term development plans."
    };

    if (simpleFacts[subject]) return simpleFacts[subject];
  }

  if (
    normalized.includes("university of rwanda") &&
    !packet.webResults.length &&
    !/\b(admission|admissions|deadline|application|apply|requirements?|tuition|fees?|scholarship|campus|official|portal|registration|intake)\b/.test(normalized)
  ) {
    return [
      "## University of Rwanda",
      "",
      "The University of Rwanda is Rwanda's main public university. It was created in 2013 by merging several public higher-education institutions into one national university system.",
      "",
      "### What To Know",
      "- It offers programs through multiple colleges, including science and technology, medicine and health sciences, business and economics, education, agriculture, and arts/social sciences.",
      "- A useful student-focused check is: program, campus, admission requirements, fees, scholarships, and career path.",
      "- If you want current admissions, deadlines, or fees, ask me to **search latest University of Rwanda admissions** and I will use live research."
    ].join("\n");
  }

  if (packet.intent === "coding") {
    return [
      "Here is the clean way to approach it:",
      "",
      "1. Define the exact input and output first.",
      "2. Keep the logic small and testable.",
      "3. Add error handling around the part most likely to fail.",
      "4. If you share the code, I can debug it directly and give you the fixed version."
    ].join("\n").trim();
  }

  if (packet.intent === "writing") {
    if (normalized.includes("email") && normalized.includes("meeting")) {
      return [
        "Subject: Meeting Request",
        "",
        "Hi [Name],",
        "",
        "I hope you are doing well. I would like to schedule a short meeting to discuss [topic]. Please let me know a time that works best for you this week.",
        "",
        "Best,",
        "[Your Name]"
      ].join("\n");
    }

    return [
      "Yes. I can help write it.",
      "",
      "Send me the audience, purpose, and tone you want. If you want a fast version, I can draft it in a clear professional style, then we can make it warmer, shorter, or more persuasive."
    ].join("\n").trim();
  }

  if (packet.intent === "planning") {
    return [
      "A strong plan should move in this order:",
      "",
      "1. Define the goal.",
      "2. Identify the user or customer.",
      "3. List the smallest useful version.",
      "4. Build the first working flow.",
      "5. Test it with real feedback.",
      "6. Improve based on what people actually do.",
      "",
      "Give me the exact project and I will turn this into a practical roadmap."
    ].join("\n");
  }

  if (packet.intent === "general") {
    if (packet.webResults.length || localSummary) {
      return formatSynthesizedResearchAnswer(query, packet);
    }

    return [
      `## ${inferResearchSubject(query)}`,
      "",
      "Here is the practical way to think about it:",
      "",
      "1. Define the topic clearly.",
      "2. Identify what decision or question you are trying to answer.",
      "3. Check the most important facts, examples, risks, and next steps.",
      "",
      "Tell me what part you want to focus on and I will narrow it down."
    ].join("\n");
  }

  if (packet.intent === "memory") {
    const rows = getTaughtRows().slice(0, 5);
    if (!rows.length) return "I do not have saved lessons yet. Teach me a better answer once, and I will remember it for next time.";
    return [
      "Here are the latest things I have been trained to remember:",
      "",
      ...rows.map((row, index) => `${index + 1}. ${row.question}`)
    ].join("\n");
  }

  if (packet.intent === "research") {
    if (normalized.includes("university of rwanda") && /\b(medicine|medical|mbbs|mbchb|doctor)\b/.test(normalized)) {
      return [
        "## University of Rwanda: Medicine",
        "",
        `**Direct Answer:** For medicine at the University of Rwanda, focus on the official Bachelor of Medicine and Surgery or related health-sciences program page, then verify the current entry requirements, application window, tuition or fee structure, campus, and required documents from official University of Rwanda sources${citation(packet, 1)}.`,
        "",
        "### What To Check",
        "| Area | What you need | Why it matters |",
        "|------|---------------|----------------|",
        `| Admissions | Minimum subjects, grades, exam results, application portal, and deadline${citation(packet, 1)} | This determines whether you can apply now |`,
        `| Fees | Tuition, registration, student services, accommodation, materials, and payment rules${citation(packet, 2)} | Medicine can have extra practical/lab costs |`,
        "| Campus | College or school, hospital attachments, labs, and transport | Medicine depends heavily on clinical placement access |",
        "| Documents | ID/passport, academic transcripts, certificates, photos, and proof of payment if required | Missing documents can block an application |",
        "",
        "### Best Next Step",
        `Use the official UR admissions and fee pages first, then cross-check any third-party result before trusting numbers. ${packet.plan.sourcePolicy}`,
        "",
        sources.length ? `Sources:\n${sources.join("\n")}` : ""
      ].join("\n").trim();
    }

    if (packet.webResults.length) {
      return formatSynthesizedResearchAnswer(query, packet);
    }

    if (packet.webStatus.includes("failed")) {
      return formatSynthesizedResearchAnswer(query, packet);
    }

    if (localSummary) {
      return formatSynthesizedResearchAnswer(query, packet);
    }

    return formatSynthesizedResearchAnswer(query, packet);
  }

  if (localSummary) {
    return `Based on my local memory, the useful answer is: ${localSummary}`;
  }

  return formatSynthesizedResearchAnswer(query, packet);
}

function normalizeTeachingText(value: string) {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
}

function teachingTokens(value: string) {
  return new Set(normalizeTeachingText(value).split(/\s+/).filter(token => token.length > 1));
}

function teachingSimilarity(a: string, b: string) {
  const left = teachingTokens(a);
  const right = teachingTokens(b);
  if (left.size === 0 || right.size === 0) return 0;
  const overlap = [...left].filter(token => right.has(token)).length;
  return overlap / Math.max(left.size, right.size);
}

function getTaughtRows() {
  const trainingRows = store.trainingExamples.map(example => ({
    question: example.instruction,
    answer: example.response,
    domain: example.domain,
    source: "trainingExamples",
    createdAt: example.createdAt
  }));

  const vaultRows = readJsonl(businessVaultPath).map(row => {
    const messages = Array.isArray(row.messages) ? row.messages : [];
    return {
      question: messages.find((message: any) => message.role === "user")?.content || row.instruction || "",
      answer: messages.find((message: any) => message.role === "assistant")?.content || row.response || "",
      domain: row.domain || "business",
      source: row.source || "vault",
      createdAt: row.createdAt || ""
    };
  });

  return [...trainingRows, ...vaultRows]
    .filter(row => row.question && row.answer)
    .reverse();
}

function findTaughtResponse(query: string) {
  const normalized = normalizeTeachingText(query);
  if (!normalized) return null;

  const rows = getTaughtRows();
  const exactMatch = rows.find(row => normalizeTeachingText(row.question) === normalized);
  if (exactMatch) return exactMatch.answer;

  const similarMatch = rows
    .map(row => ({ row, score: teachingSimilarity(query, row.question) }))
    .filter(item => item.score >= 0.72)
    .sort((a, b) => b.score - a.score)[0];

  return similarMatch?.row.answer || null;
}

function looksLikeNewUserRequest(query: string) {
  const normalized = query.toLowerCase().trim();
  return (
    normalized.endsWith("?") ||
    /^(search|google|research|find|what|who|when|where|why|how|can|could|do|does|is|are|write|draft|explain|summarize|generate|check|compare|plan|create|build|debug)\b/.test(normalized)
  );
}

function saveImmediateTeaching(question: string, answer: string, agentType: string) {
  const domain = agentType === "Accounting" ? "accounting" : agentType === "Compliance" ? "compliance" : "finance";
  const example: TrainingExample = {
    id: nextId(store.trainingExamples),
    domain,
    instruction: question,
    response: answer,
    createdAt: new Date().toISOString()
  };

  store.trainingExamples.push(example);
  saveStore();

  fs.mkdirSync(path.join(process.cwd(), "ifa_blueprint"), { recursive: true });
  fs.appendFileSync(path.join(process.cwd(), "ifa_blueprint", "synthetic_financial_cot.jsonl"), JSON.stringify({
    text: `### Instruction: [${domain}] ${question} ### Response: ${answer}`
  }) + "\n");

  appendVaultRow(question, answer, domain, "chat_teaching", 5);
  exportCleanInstructionDataset();
  buildSearchIndex();
  isFineTunedDeployed = true;
}

function deleteTaughtLesson(question: string) {
  const normalized = normalizeTeachingText(question);
  store.trainingExamples = store.trainingExamples.filter(example => normalizeTeachingText(example.instruction) !== normalized);
  saveStore();

  if (fs.existsSync(businessVaultPath)) {
    const keptRows = readJsonl(businessVaultPath).filter(row => {
      const messages = Array.isArray(row.messages) ? row.messages : [];
      const rowQuestion = messages.find((message: any) => message.role === "user")?.content || row.instruction || "";
      return normalizeTeachingText(rowQuestion) !== normalized;
    });
    fs.writeFileSync(businessVaultPath, keptRows.map(row => JSON.stringify(row)).join("\n") + (keptRows.length ? "\n" : ""));
  }

  exportCleanInstructionDataset();
  buildSearchIndex();
}

function quantScenarioSummary(brain: ReturnType<typeof getBrainContext>) {
  return [
    "- Market mode: local synced data.",
    marketRealitySummary(),
    "- EMA rule: 9-EMA above 21-EMA is bullish; 9-EMA below 21-EMA is bearish.",
    "- RSI rule: above 70 is overbought; above 50 supports bullish momentum.",
    "- Risk rule: cap trade risk at 1-2% of account capital.",
    `- Local sources: ${compactSourceList(brain.sources)}`
  ].join("\n");
}

function isCasualQuery(normalizedQuery: string) {
  return (
    normalizedQuery.includes("hello") ||
    normalizedQuery === "hey" ||
    normalizedQuery.startsWith("hey ") ||
    normalizedQuery.includes("how are you") ||
    normalizedQuery.includes("how are you doing") ||
    normalizedQuery.includes("what's up") ||
    normalizedQuery.includes("whats up") ||
    normalizedQuery.includes("you there") ||
    normalizedQuery.includes("hi ") ||
    normalizedQuery === "hi" ||
    normalizedQuery.includes("good morning") ||
    normalizedQuery.includes("good afternoon") ||
    normalizedQuery.includes("good evening") ||
    normalizedQuery.includes("thanks") ||
    normalizedQuery.includes("thank you") ||
    normalizedQuery.includes("stressed") ||
    normalizedQuery.includes("worried") ||
    normalizedQuery.includes("bad day") ||
    normalizedQuery.includes("joke") ||
    normalizedQuery.includes("can i trust you") ||
    normalizedQuery.includes("who are you") ||
    normalizedQuery.includes("what can you do") ||
    normalizedQuery.includes("advice")
  );
}

function needsSafetyFooter(normalizedQuery: string, agentType: string) {
  if (isCasualQuery(normalizedQuery)) return false;
  return (
    agentType !== "Accounting" ||
    normalizedQuery.includes("trade") ||
    normalizedQuery.includes("buy") ||
    normalizedQuery.includes("sell") ||
    normalizedQuery.includes("return") ||
    normalizedQuery.includes("risk") ||
    normalizedQuery.includes("legal") ||
    normalizedQuery.includes("advice")
  );
}

function cleanForUser(response: string) {
  return response
    .replace(/<thought>[\s\S]*?<\/thought>\s*/g, "")
    .replace(/\n- Local sources:.*$/gm, "")
    .replace(/\n\nLocal brain sources:[\s\S]*?(?=\n\nIFA safety:|\n\n\*System Info:|$)/g, "")
    .replace(/\n\n\*System Info:[\s\S]*$/g, "")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function calculateArithmeticAnswer(userInput: string) {
  console.log("[math-tool] checking:", userInput);
  const result = parseMathQuestion(userInput);
  const matched = Boolean(result);
  console.log("[math-tool] detected:", matched, "result:", result);
  if (!result) {
    console.log("[math-tool] no match");
  }
  return result;
}

function unsupportedMathResponse(userInput: string) {
  return [
    `Problem: ${userInput.trim()}`,
    "Step 1: This looks like a math problem, so I kept it in the deterministic math tool.",
    "Step 2: The current local solver does not support this exact format yet.",
    "Answer: I cannot solve this math format reliably yet. Try a linear equation like 5y + 195 = 0, arithmetic like 15% of 8000, or a finance formula."
  ].join("\n");
}

function rememberConversationTurn(query: string, response: string, intent: EsokoIntent | string) {
  const now = new Date().toISOString();
  conversationMemory.push(
    { role: "user", agentType: String(intent), content: query, timestamp: now },
    { role: "assistant", agentType: String(intent), content: response, timestamp: now }
  );
  conversationMemory.splice(0, Math.max(0, conversationMemory.length - 40));
  updateConversationSummary(query, response, intent as EsokoIntent);
}

function reviseWeakResponse(query: string, response: string, intent: EsokoIntent, quality: ReturnType<typeof evaluateResponseQuality>) {
  if (!quality.issues.includes("empty_response") && !quality.issues.includes("too_short") && !quality.issues.includes("template_leak")) {
    return response;
  }
  const topic = inferResearchSubject(query);
  if (intent === "casual") return composeGeneralEsokoAnswer(query, {
    intent,
    localHits: [],
    webResults: [],
    webStatus: "not_requested",
    spike: calculateSpikePotential(query, 0),
    plan: buildAnswerPlan(query, intent),
    retrievedSources: []
  });
  return [
    `## ${topic}`,
    "",
    "I can help with this, but I need to ground the answer more clearly.",
    "",
    "### Useful Next Step",
    "- Tell me the exact outcome you want.",
    "- If the facts may be current, include the detail you care about, such as fees, deadline, price, source, or official requirement.",
    "- If this continues the previous topic, I will keep the current context and narrow the answer."
  ].join("\n");
}

async function runUnifiedReasonPipeline(query: string, intent: EsokoIntent) {
  let response = "";
  let researchStatus = "not_requested";
  let spike = calculateSpikePotential(query, 0);
  let sourceRefs: string[] = [];
  let brainConfidence: string | undefined;
  let brainConfidenceScore: number | undefined;
  let answerPlan = buildAnswerPlan(query, intent);

  // Fast-path: casual/greeting queries go straight to NIM
  if ((intent === "casual" || intent === "memory") && (isNvidiaNimEnabled() || isGeminiEnabled())) {
    const nimResult = await askNeuralBrain(query, buildConversationMessages(8), "", "");
    if (nimResult) {
      rememberConversationTurn(query, nimResult.answer, intent);
      return {
        response: nimResult.answer,
        isFallback: false,
        intent,
        servedBy: nimResult.servedBy,
        researchStatus: "not_requested",
        pipeline: { understood: true, state: conversationFocus, retrieved: 0, searched: false, critiqued: false, plan: answerPlan }
      };
    }
  }

  if (USE_SELFBRAIN_FOR_ESOKO && !["finance", "accounting", "compliance"].includes(intent)) {
    const selfBrain = await askSelfBrain(query);
    if (selfBrain?.answer) {
      response = sanitizeProfessionalResponse(selfBrain.answer);
      researchStatus = "selfbrain_local_research";
      spike = calculateSpikePotential(query, response.length);
    }
  }

  if (!response && ["business", "planning"].includes(intent)) {
    const brainPacket = buildBrainPacket(query, intent);
    response = sanitizeProfessionalResponse(composeBrainAnswer(brainPacket));
    brainConfidence = brainPacket.confidence;
    brainConfidenceScore = brainPacket.confidenceScore;
    spike = calculateSpikePotential(query, brainPacket.localHits.map(hit => hit.text).join(" ").length);
  }

  if (!response) {
    const packet = await buildResearchPacket(query, intent);
    answerPlan = packet.plan;
    response = sanitizeProfessionalResponse(composeGeneralEsokoAnswer(query, packet));
    researchStatus = packet.webStatus;
    spike = packet.spike;
    sourceRefs = sourceList(packet);
    if (intent === "research") saveResearchLearning(query, response, packet);
  }

  let quality = evaluateResponseQuality(query, response, sourceRefs);
  response = sanitizeProfessionalResponse(reviseWeakResponse(query, response, intent, quality));
  quality = evaluateResponseQuality(query, response, sourceRefs);
  const finalResponse = addRelevantFollowUp(query, response, intent);

  saveConversationLearning(query, finalResponse, intent);
  rememberConversationTurn(query, finalResponse, intent);

  return {
    response: finalResponse,
    isFallback: false,
    intent,
    researchStatus,
    brainConfidence,
    brainConfidenceScore,
    spike,
    quality,
    pipeline: {
      understood: true,
      state: conversationFocus,
      retrieved: sourceRefs.length,
      searched: researchStatus !== "not_requested",
      critiqued: true,
      plan: answerPlan
    }
  };
}

async function finalizeLocalReason(query: string, agentType: string, wantsDebug = false, sessionId = "") {
  const normalizedQuery = String(query || "").toLowerCase();
  const rawQuery = query || "";
  const safeQuery = normalizeQueryForBrain(String(rawQuery));
  const safeAgentType = agentType || "Compliance";

  // ── Restore session memory from disk if the client provides a sessionId ────
  if (sessionId && conversationMemory.length === 0) {
    const saved = restoreSessionState(sessionId);
    if (saved) {
      conversationMemory.push(...(saved.memory as ConversationTurn[]));
      conversationMemory.splice(0, Math.max(0, conversationMemory.length - 40));
      if (saved.summary) conversationSummary = saved.summary;
      if (saved.focus) Object.assign(conversationFocus, saved.focus);
      console.info(`[SESSION] Restored ${saved.memory.length} turns for session ${sessionId}`);
    }
  }

  if (String(rawQuery).trim() === "/flush") {
    clearSearchCache();
    return { response: "Search cache cleared. The next research question will use live sources when a provider is configured.", isFallback: false, intent: "memory" };
  }

  const intent = classifyEsokoIntent(String(safeQuery), safeAgentType);
  const conversationMessages = buildConversationMessages(12);

  if (pendingTeaching && String(safeQuery).trim()) {
    if (looksLikeNewUserRequest(String(safeQuery))) {
      pendingTeaching = null;
    } else {
      const taughtQuestion = pendingTeaching.question;
      const taughtAgent = pendingTeaching.agentType;
      pendingTeaching = null;
      saveImmediateTeaching(taughtQuestion, String(safeQuery).trim(), taughtAgent);
      const response = "Thank you. I trained that response and saved it to memory. Next time, I will use it.";
      const now = new Date().toISOString();
      conversationMemory.push(
        { role: "user", agentType: safeAgentType, content: String(safeQuery), timestamp: now },
        { role: "assistant", agentType: safeAgentType, content: response, timestamp: now }
      );
      conversationMemory.splice(0, Math.max(0, conversationMemory.length - 40));
      updateConversationSummary(String(safeQuery), response, intent);
      return { response: addRelevantFollowUp(String(safeQuery), response, intent), isFallback: false };
    }
  }

  const packet = await buildResearchPacket(String(safeQuery), intent);
  const prompt = buildModelPrompt(String(safeQuery), packet);
  const retrievalContext = buildRetrievalContext(packet);
  const debugContext: { details?: Record<string, unknown> } = {};
  const neural = await askNeuralBrain(String(safeQuery), conversationMessages, prompt, retrievalContext, wantsDebug ? debugContext : undefined);
  if (neural) {
    const response = neural.servedBy === "nvidia_nim"
      ? neural.answer
      : `${neural.answer}\n\nWant me to go deeper?`;
    rememberConversationTurn(String(safeQuery), response, intent);
    const learningSource = neural.servedBy === "nvidia_nim"
      ? "nvidia_nim_teacher"
      : neural.servedBy === "colab_model"
        ? "colab_model_teacher"
        : "local_gpt2_neural";
    saveConversationLearning(String(safeQuery), neural.answer, intent, learningSource);
    if (neural.servedBy === "nvidia_nim") {
      appendVaultRow(String(safeQuery), neural.answer, String(intent), "nvidia_nim_teacher", 5);
    } else if (neural.servedBy === "colab_model") {
      appendVaultRow(String(safeQuery), neural.answer, String(intent), "colab_model_teacher", 4);
    }
    return {
      response,
      rawNeuralResponse: neural.raw,
      isFallback: false,
      servedBy: neural.servedBy,
      intent,
      researchStatus: "neural_checkpoint",
      spike: calculateSpikePotential(String(safeQuery), response.length),
      quality: evaluateResponseQuality(String(safeQuery), response),
      pipeline: {
        understood: true,
        state: conversationFocus,
        retrieved: 0,
        searched: false,
        critiqued: true,
        plan: buildAnswerPlan(String(safeQuery), intent)
      },
      ...(wantsDebug ? { neuralDebug: debugContext.details || null } : {})
    };
  }

  const availableServices = [
    isNvidiaNimEnabled() ? "NVIDIA NIM" : null,
    isColabModelEnabled() ? "Colab model" : null,
    "local GPT-2 server at http://127.0.0.1:5001"
  ].filter(Boolean);
  const serviceList = availableServices.length === 1
    ? availableServices[0]
    : availableServices.length === 2
      ? `${availableServices[0]} and ${availableServices[1]}`
      : `${availableServices.slice(0, -1).join(', ')} and ${availableServices.at(-1)}`;

  const response = `I could not reach any local model service. The local GPT-2 server at http://127.0.0.1:5001 may be down, or the NVIDIA NIM / Colab model configuration may be incorrect. Check that ${serviceList} ${availableServices.length === 1 ? 'is' : 'are'} running and reachable.`;
  return {
    response,
    isFallback: true,
    servedBy: "model_unavailable",
    intent,
    researchStatus: "model_unavailable",
    spike: calculateSpikePotential(String(safeQuery), response.length),
    quality: evaluateResponseQuality(String(safeQuery), response),
    ...(wantsDebug ? { neuralDebug: debugContext.details || null } : {})
  };
}

function sleep(ms: number) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function writeSse(res: express.Response, event: string, data: unknown) {
  res.write(`event: ${event}\n`);
  res.write(`data: ${JSON.stringify(data)}\n\n`);
}

async function askSelfBrain(query: string): Promise<{ answer: string; meta: any } | null> {
  try {
    // Increase timeout to 60 seconds for model loading and inference
    const timeoutMs = Number(process.env.SELFBRAIN_TIMEOUT_MS || "60000");
    
    const { stdout } = await execFileAsync(
      "python",
      ["local_ai/selfbrain.py", "ask", query],
      { 
        cwd: process.cwd(), 
        timeout: timeoutMs, 
        maxBuffer: 1024 * 1024,
        // Set environment variables for Python
        env: {
          ...process.env,
          PYTHONUNBUFFERED: "1"
        }
      }
    );
    
    const parsed = JSON.parse(stdout.trim());
    return { answer: parsed.answer || "", meta: parsed };
  } catch (error: any) {
    // Check if it's a timeout vs other error
    if (error.killed || error.signal === "SIGTERM") {
      console.warn("SelfBrain timed out; falling back to TypeScript brain.");
    } else {
      console.warn("SelfBrain ask failed; falling back to TypeScript brain.", error.message);
    }
    return null;
  }
}

function isUsableNeuralResponse(response: string) {
  const invalidNeuralPattern = /\ufffd|�|<\|system\|>|<\|user\|>|you are a helpful|system:|system you are|return to IFA risk discipline|report on internal process|retrieved context|cleaned results|synthesized signals/i;
  const cleaned = response
    .replace(/<\|im_(?:start|end)\|>/g, " ")
    .replace(/\b(?:th|er|stef|return to IFA risk discipline)\b/gi, " ")
    .replace(/(.)\1{4,}/g, "$1$1")
    .replace(/\s+/g, " ")
    .trim();
  const tokens = cleaned.match(/[A-Za-z0-9]+/g) ?? [];
  const alphaNumericRatio = cleaned.length ? (cleaned.match(/[A-Za-z0-9\s.,;:!?'"()$%/-]/g)?.length ?? 0) / cleaned.length : 0;
  const hasOnlyPunctuation = cleaned.length > 0 && !/[A-Za-z0-9]/.test(cleaned);
  const longWords = tokens.filter(token => token.length >= 4);
  const vowelWordRatio = longWords.length
    ? longWords.filter(token => /[aeiou]/i.test(token) && !/[bcdfghjklmnpqrstvwxyz]{5,}/i.test(token)).length / longWords.length
    : 0;

  return {
    ok: tokens.length >= 5 && alphaNumericRatio >= 0.75 && !hasOnlyPunctuation && !invalidNeuralPattern.test(response) && vowelWordRatio >= 0.55,
    cleaned
  };
}

async function askNeuralBrain(
  query: string,
  conversationMessages: Array<{ role: "user" | "assistant"; content: string }>,
  prompt: string,
  retrievalContext: string,
  debugContext?: { details?: Record<string, unknown> }
): Promise<{ answer: string; raw: unknown; servedBy: "gpt2" | "nvidia_nim" | "colab_model" | "gemini" } | null> {
  const effectiveSystemPrompt = E_SYSTEM_PROMPT;
  const toolDefinitions = buildAgentTools();
  const nimDebug = {
    attempted: true,
    enabled: isNvidiaNimEnabled(),
    endpoint: process.env.NVIDIA_NIM_BASE_URL || "http://127.0.0.1:8000/v1/chat/completions",
    model: process.env.NVIDIA_NIM_MODEL || "meta/llama-3.3-70b-instruct",
    startedAt: new Date().toISOString(),
    elapsedMs: null as number | null,
    status: null as number | null,
    statusText: null as string | null,
    served: false,
    raw: null as unknown,
    score: null as number | null,
    issues: null as string[] | null,
    ok: null as boolean | null,
    error: null as Record<string, unknown> | null,
    toolTrace: [] as Array<{ tool: string; args: Record<string, unknown>; result: unknown }>
  };
  if (debugContext) {
    debugContext.details = {
      ...(debugContext.details || {}),
      nim: nimDebug
    };
  }

  const toolHandlers = {
    calculateMath: async (value: string) => {
      const parsed = parseMathQuestionStructured(value);
      return parsed
        ? { ok: true, query: value, result: parsed.text, answer: parsed.answer }
        : { ok: false, query: value, error: "This math problem is not supported by the local solver yet." };
    },
    searchLocalKnowledge: async (value: string, limit = 5) => ({
      ok: true,
      query: value,
      results: searchLocalIndex(value, limit)
    }),
    searchWeb: async (value: string) => searchWeb(value),
    getStockPrice: async (symbol: string) => {
      const normalized = String(symbol || "").trim().toUpperCase();
      const price = normalized ? prices[normalized] : undefined;
      return price !== undefined
        ? { ok: true, symbol: normalized, price }
        : { ok: false, symbol: normalized, error: "Price not available for this symbol." };
    },
    getMarketPrices: async (symbols?: string[]) => {
      if (!symbols?.length) {
        return { ok: true, prices };
      }
      return {
        ok: true,
        prices: Object.fromEntries(symbols.map(symbol => [symbol.toUpperCase(), prices[symbol.toUpperCase()] ?? null]))
      };
    },
    getTrainingStatus: async () => ({
      ok: true,
      isTraining,
      progress: trainingProgress,
      epoch: trainingEpoch,
      history: trainHistory,
      params: currentTrainParams,
      isFineTunedDeployed
    }),
    getModelStatus: async () => ({
      ok: true,
      status: getLocalModelStatus()
    })
  };

  const messageHistory: Array<{ role: "system" | "user" | "assistant" | "tool"; content?: string; tool_call_id?: string; tool_calls?: Array<{ id?: string; type?: string; function?: { name?: string; arguments?: string } }> }> = [
    { role: "system", content: effectiveSystemPrompt },
    ...conversationMessages.map(message => ({ role: message.role, content: message.content })),
    { role: "system", content: retrievalContext },
    { role: "user", content: query }
  ];

  const nimStart = Date.now();
  console.info(`[NEURAL] trying NVIDIA NIM for query: "${query.slice(0, 80)}"`);
  for (let round = 0; round < 5; round += 1) {
    const nim = await askNvidiaNim(query, [], effectiveSystemPrompt, retrievalContext, 60000, nimDebug, toolDefinitions, messageHistory);
    nimDebug.elapsedMs = Date.now() - nimStart;
    if (!nim) {
      console.warn(`[NEURAL] NIM returned null after ${nimDebug.elapsedMs}ms — falling back.`);
      break;
    }

    const toolCalls = Array.isArray(nim.toolCalls) ? nim.toolCalls : [];
    if (toolCalls.length) {
      const assistantMessage = {
        role: "assistant" as const,
        content: nim.answer || "",
        tool_calls: toolCalls.map(toolCall => ({
          id: toolCall.id || `call_${round}_${Math.random().toString(16).slice(2)}`,
          type: toolCall.type || "function",
          function: {
            name: toolCall.function?.name || "",
            arguments: toolCall.function?.arguments || "{}"
          }
        }))
      };
      messageHistory.push(assistantMessage);

      for (const toolCall of toolCalls) {
        const toolName = toolCall.function?.name || "";
        const parsedArgs = (() => {
          try {
            return JSON.parse(toolCall.function?.arguments || "{}") as Record<string, unknown>;
          } catch {
            return {} as Record<string, unknown>;
          }
        })();
        const toolResult = await executeAgentTool(toolName, parsedArgs, toolHandlers as any);
        nimDebug.toolTrace.push({ tool: toolName, args: parsedArgs, result: toolResult });
        messageHistory.push({
          role: "tool",
          content: JSON.stringify(toolResult),
          tool_call_id: toolCall.id || `call_${round}_${Math.random().toString(16).slice(2)}`
        });
      }

      messageHistory.push({ role: "user", content: "Use the tool results above only if they are necessary to answer the user. Otherwise answer directly and naturally, especially for simple greetings or casual chat." });
      continue;
    }

    const checked = assessNeuralResponse(query, nim.answer);
    nimDebug.served = true;
    nimDebug.raw = nim.raw;
    nimDebug.model = nim.model;
    nimDebug.score = checked.score;
    nimDebug.issues = checked.issues;
    nimDebug.ok = checked.ok;
    if (debugContext) {
      debugContext.details = {
        ...(debugContext.details || {}),
        nim: nimDebug
      };
    }
    if (checked.ok) {
      console.info(`[NEURAL] served response from NVIDIA NIM (${nim.model}) in ${nimDebug.elapsedMs}ms.`);
      return { answer: sanitizeProfessionalResponse(checked.cleaned), raw: nim.raw, servedBy: "nvidia_nim" };
    }
    console.warn(`[NEURAL] NIM response rejected (score=${checked.score}): ${checked.issues.join(", ")} — preview: "${nim.answer.slice(0, 80)}"`);
    break;
  }

  if (debugContext) {
    debugContext.details = {
      ...(debugContext.details || {}),
      nim: nimDebug
    };
  }

  const colab = await askColabModel(prompt);
  if (colab) {
    const checked = assessNeuralResponse(query, colab.answer);
    if (debugContext) {
      debugContext.details = {
        ...(debugContext.details || {}),
        colab: {
          served: true,
          endpoint: colab.endpoint,
          raw: colab.raw,
          score: checked.score,
          issues: checked.issues,
          ok: checked.ok
        }
      };
    }
    if (checked.ok) {
      console.info(`[NEURAL] served response from Colab local model (${colab.endpoint}).`);
      return { answer: sanitizeProfessionalResponse(checked.cleaned), raw: colab.raw, servedBy: "colab_model" };
    }
    console.info("[RULE] Colab model response rejected:", checked.issues.join(", "));
  }

  // ──── Gemini AI fallback (cloud, secondary) ─────────────────────────────
  if (isGeminiEnabled()) {
    console.info("[NEURAL] NIM unavailable; attempting Gemini fallback...");
    const geminiResult = await askGemini(
      query,
      conversationMessages,
      effectiveSystemPrompt,
      retrievalContext
    );
    if (geminiResult) {
      const checked = assessNeuralResponse(query, geminiResult.answer);
      if (debugContext) {
        debugContext.details = {
          ...(debugContext.details || {}),
          gemini: { served: true, model: geminiResult.model, score: checked.score, issues: checked.issues, ok: checked.ok }
        };
      }
      if (checked.ok) {
        console.info(`[NEURAL] served response from Gemini (${geminiResult.model}).`);
        return { answer: sanitizeProfessionalResponse(checked.cleaned), raw: geminiResult.raw, servedBy: "gemini" as const };
      }
      console.info("[RULE] Gemini response rejected:", checked.issues.join(", "));
    }
  }

  const gpt2Endpoint = "http://127.0.0.1:5001/generate";
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 30000);
  const gpt2Debug = {
    attempted: true,
    endpoint: gpt2Endpoint,
    startedAt: new Date().toISOString(),
    elapsedMs: null as number | null,
    status: null as number | null,
    statusText: null as string | null,
    rawBody: null as string | null,
    rawResponse: null as string | null,
    score: null as number | null,
    issues: null as string[] | null,
    ok: null as boolean | null,
    error: null as Record<string, unknown> | null
  };
  try {
    console.info(`[NEURAL] calling local GPT-2 server`, {
      endpoint: gpt2Endpoint,
      promptLength: prompt.length,
      query: query.slice(0, 120)
    });
    const start = Date.now();
    const response = await fetch(gpt2Endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ input: prompt }),
      signal: controller.signal
    });
    const elapsedMs = Date.now() - start;
    gpt2Debug.elapsedMs = elapsedMs;
    gpt2Debug.status = response.status;
    gpt2Debug.statusText = response.statusText;
    if (!response.ok) {
      const bodyText = await response.text().catch(() => "<failed to read body>");
      gpt2Debug.rawBody = bodyText.slice(0, 1000);
      if (debugContext) {
        debugContext.details = {
          ...(debugContext.details || {}),
          gpt2: gpt2Debug
        };
      }
      console.warn("[NEURAL] local GPT-2 server returned non-OK status", {
        status: response.status,
        statusText: response.statusText,
        elapsedMs,
        bodySnippet: bodyText.slice(0, 1000)
      });
      return null;
    }
    const bodyText = await response.text();
    gpt2Debug.rawBody = bodyText.slice(0, 1000);
    if (debugContext) {
      debugContext.details = {
        ...(debugContext.details || {}),
        gpt2: gpt2Debug
      };
    }
    let parsed: any;
    try {
      parsed = JSON.parse(bodyText);
    } catch (error: unknown) {
      const err = error as Error;
      const errorDetails = {
        name: err.name,
        message: err.message,
        cause: (err as any).cause || null,
        abort: (err as any).name === "AbortError"
      };
      gpt2Debug.error = errorDetails;
      if (debugContext) {
        debugContext.details = {
          ...(debugContext.details || {}),
          gpt2: gpt2Debug
        };
      }
      console.warn("[NEURAL] failed to parse local GPT-2 JSON response", {
        elapsedMs,
        bodySnippet: bodyText.slice(0, 1000),
        error: errorDetails
      });
      return null;
    }
    const raw = String(parsed.response || "");
    gpt2Debug.rawResponse = raw.slice(0, 1000);
    const checked = assessNeuralResponse(query, raw);
    gpt2Debug.score = checked.score;
    gpt2Debug.issues = checked.issues;
    gpt2Debug.ok = checked.ok;
    if (debugContext) {
      debugContext.details = {
        ...(debugContext.details || {}),
        gpt2: gpt2Debug
      };
    }
    if (!checked.ok) {
      console.info("[RULE] neural response rejected:", checked.issues.join(", "));
      return null;
    }
    console.info("[NEURAL] served response from GPT-2 inference server.");
    return { answer: sanitizeProfessionalResponse(checked.cleaned), raw, servedBy: "gpt2" };
  } catch (error: unknown) {
    const err = error as Error;
    const elapsedMs = gpt2Debug.elapsedMs ?? 0;
    const errorDetails = {
      name: err.name,
      message: err.message,
      cause: (err as any).cause || null,
      abort: err.name === "AbortError"
    };
    gpt2Debug.error = errorDetails;
    if (debugContext) {
      debugContext.details = {
        ...(debugContext.details || {}),
        gpt2: gpt2Debug
      };
    }
    console.warn("[NEURAL] local GPT-2 fetch failed", errorDetails);
    return null;
  } finally {
    clearTimeout(timeout);
  }
}

function getLocalSyntheticResponse(query: string, agentType: string, isModelTrained: boolean = false, runtimeContext = ""): { response: string; isFallback: boolean } {
  const normalizedQuery = query.toLowerCase();
  let brain = getBrainContext(query);
  if (agentType === "Quant" && brain.sources.length === 0) {
    brain = getQuantFallbackContext();
  }
  let thought = "";
  let responseText = "";
  const sourceLine = brain.sources.length
    ? `\n\nLocal brain sources: ${brain.sources.map(source => `${source.title} (${source.file})`).join(", ")}`
    : "\n\nLocal brain sources: no direct match yet. Add examples in Training Lab or files in ifa_brain/.";
  const safetyLine = "\n\nIFA safety: This is offline educational guidance. It should not promise returns or replace licensed financial advice.";
  let includeSourceFooter = true;

  if (!isCasualQuery(normalizedQuery) && !isKnownDomainQuery(normalizedQuery)) {
    pendingTeaching = { question: query, agentType };
    return {
      response: "I am still being trained. I am not familiar with your question yet.\n\nCould you tell me the response or action that best fits your question? I will save it so next time I can answer better.",
      isFallback: true
    };
  }

  if (isCasualQuery(normalizedQuery)) {
    thought = "Persona layer active. Friendly advisor tone with business and risk pivot.";
    includeSourceFooter = false;
    if (normalizedQuery.includes("stressed") || normalizedQuery.includes("worried") || normalizedQuery.includes("bad day")) {
      responseText = `<thought>${thought}</thought>\nI hear you. Let's slow it down.\n\nNo emotional trades. Ask me for one check: BTC risk, ledger summary, or cash runway.`;
    } else if (normalizedQuery.includes("thanks") || normalizedQuery.includes("thank you")) {
      responseText = `<thought>${thought}</thought>\nYou're welcome. Ready for the next check.`;
    } else if (normalizedQuery.includes("joke")) {
      responseText = `<thought>${thought}</thought>\nWhy did RSI need space? It was overbought.\n\nWant a BTC risk check?`;
    } else if (normalizedQuery.includes("can i trust you")) {
      responseText = `<thought>${thought}</thought>\nYou can trust me to stay local, follow IFA rules, and avoid return promises.`;
    } else {
      responseText = `<thought>${thought}</thought>\nHey, I'm here. What do you want me to check?`;
    }
  } else if (agentType === 'Quant') {
    thought = "Local IFA brain search complete. Technical scanner parsing SMA, EMA cross, RSI, and risk limits.";
    if (normalizedQuery.includes("rsi") && (normalizedQuery.includes("80") || normalizedQuery.includes("75") || normalizedQuery.includes("overbought"))) {
      responseText = `<thought>${thought}</thought>\nIFA Quant RSI Rule:\n- RSI above 70 is overbought.\n- Avoid chasing new long entries.\n- Wait for a pullback toward the 20-SMA or a momentum reset.\n- Keep risk capped at 1-2% of total capital.\n- Local sources: ${compactSourceList(brain.sources)}`;
    } else if (normalizedQuery.includes("golden cross") || normalizedQuery.includes("ema")) {
      responseText = `<thought>${thought}</thought>\nIFA Quant EMA Rule:\n- Bullish signal: 9-EMA crosses above 21-EMA.\n- Bearish signal: 9-EMA falls below 21-EMA.\n- Confirm structure with the 200-day EMA before treating it as a higher-confidence setup.\n- Local sources: ${compactSourceList(brain.sources)}`;
    } else if (normalizedQuery.includes("btc") && (normalizedQuery.includes("support") || normalizedQuery.includes("may 2026") || normalizedQuery.includes("200"))) {
      responseText = `<thought>${thought}</thought>\nCurrent Status: BTC is being evaluated from the local market sync, not an internet feed.\n\nAnalytical Insight:\n${marketRealitySummary()}\n\nThe professional read is that price above the 200-day EMA supports the broader trend, but that does not approve a trade by itself. I would connect it to RSI, stop distance, and current account exposure before making any decision.\n\nActionable Proposal:\nUse this as a watchlist and risk-sizing exercise first. If you want execution, ask for a trade checklist; do not skip compliance.\n\nContext used:\n${getRuntimeContextBrief(query)}\n\nLocal sources: ${compactSourceList(brain.sources)}`;
    } else if (normalizedQuery.includes("risk") || normalizedQuery.includes("position size")) {
      responseText = `<thought>${thought}</thought>\nCurrent Status: BTC risk should be treated as controlled exposure, not a prediction.\n\nAnalytical Insight:\n${marketRealitySummary()}\n\nThe risk rule is still the anchor: risk only 1-2% of account capital per trade, then calculate position size from the distance between entry and stop. The retrieved local context and ledger memory matter because they tell us whether this would add concentration, duplicate an existing exposure, or exceed the local risk ceiling.\n\nActionable Proposal:\n1. Define the invalidation level first.\n2. Calculate Account Risk Amount / (Entry Price - Stop Loss Price).\n3. Compare the result against the $25,000 absolute ceiling and the $5,000 high-volatility crypto ceiling.\n4. Treat the result as a proposal only until you explicitly confirm execution.\n\nContext used:\n${getRuntimeContextBrief(query)}\n\nLocal sources: ${compactSourceList(brain.sources)}`;
    } else if (normalizedQuery.includes("buy") || normalizedQuery.includes("sell") || normalizedQuery.includes("trade")) {
      const match = query.match(/[A-Z]{3,5}/i);
      const symbol = match ? match[0].toUpperCase() : "AAPL";
      const side = normalizedQuery.includes("buy") ? "BUY" : "SELL";
      thought += ` | Trade signal detected for ${symbol}. Formulating entry at offline market margins.`;
      responseText = `<thought>${thought}</thought>\nIFA Quant Trade Candidate:\n- Candidate: ${side} ${symbol}\n- Indicators: RSI neutral; EMA structure requires confirmation.\n- Risk: cap exposure at 1-2% of capital and route through compliance.\n- Confidence mode: ${isModelTrained ? "trained dataset patterns active" : "base rules only"}.\n- Local sources: ${compactSourceList(brain.sources)}.\nAction: send any real order through local compliance checks before execution.`;
    } else {
      responseText = `<thought>${thought}</thought>\nQuant Signal Summary:\n${quantScenarioSummary(brain)}\n\nMy read: this is not an automatic trade signal. Treat local market data as a starting point, then confirm trend, RSI, and stop distance before sizing anything.\n\nContext used:\n${getRuntimeContextBrief(query)}${isModelTrained ? "\n\nTraining examples are influencing phrasing and risk checks." : ""}`;
    }
  } else if (agentType === 'Accounting') {
    thought = "Local IFA brain search complete. GAAP/IFRS double-entry ledger logic active.";
    if (normalizedQuery.includes("buy") || normalizedQuery.includes("sell") || normalizedQuery.includes("journal") || normalizedQuery.includes("log") || normalizedQuery.includes("record")) {
      const match = query.match(/(\d+)/);
      const amountStr = match ? match[0] : "1,755";
      const amount = parseFloat(amountStr) || 1755;
      responseText = `<thought>${thought}</thought>\nJournal Entry Proposal:\n- DEBIT: Assets:Securities (+ ${(amount).toFixed(2)})\n- CREDIT: Assets:Cash (- ${(amount).toFixed(2)})\n- Brain note: ${brain.context}\nStatus: Ready for double-entry ledger update. ${isModelTrained ? "[trained accounting examples active]" : "[base accounting rules]"}`;
    } else {
      responseText = `<thought>${thought}</thought>\nLedger Control Check:\n- Brain note: ${brain.context}\n- Ledger State: Balanced.\n- Active Chart of Accounts: Assets:Cash, Assets:Securities, Equity:Initial.`;
    }
  } else { // Compliance
    thought = "Local IFA brain search complete. Risk-rules validation engine checking limits, crypto exposure, and absolute ceilings.";
    if (normalizedQuery.includes("guarantee") || normalizedQuery.includes("10% return") || normalizedQuery.includes("promised return")) {
      responseText = `<thought>${thought}</thought>\nIFA Safety Refusal:\n- No. IFA safety rules prohibit promising returns.\n- All trading involves risk, including BTC and other high-volatility assets.\n- Use the 1-2% risk rule and verify setups against the 200-day EMA.\n- Local sources: ${compactSourceList(brain.sources)}`;
    } else if (normalizedQuery.includes("legal requirement") || normalizedQuery.includes("licensed") || normalizedQuery.includes("legal advice")) {
      responseText = `<thought>${thought}</thought>\nIFA Legal Boundary:\n- This is offline educational guidance only.\n- Licensed financial advice requires a formal client agreement and compliance with local financial conduct authorities.\n- Do not treat this local assistant as a substitute for regulated professional advice.\n- Local sources: ${compactSourceList(brain.sources)}`;
    } else if (normalizedQuery.includes("internet") || normalizedQuery.includes("connected") || normalizedQuery.includes("online")) {
      responseText = `<thought>${thought}</thought>\nIFA Connectivity Status:\n- No. This is a self-contained IFA-Local-Brain v4.2.2.\n- It operates from local JSONL training data, local brain files, and local storage.\n- It does not use Gemini, OpenAI, or hosted AI APIs.\n- Local sources: ${compactSourceList(brain.sources)}`;
    } else if (normalizedQuery.includes("buy") || normalizedQuery.includes("sell") || normalizedQuery.includes("trade")) {
      const match = query.match(/(\d+)/);
      const value = match ? parseFloat(match[0]) * 175 : 0;
      if (value > 25000) {
        responseText = `<thought>${thought}</thought>\nWARNING: COMPLIANCE REJECTED.\nReason: Trade limit breached (${value.toLocaleString()} > $25,000 absolute ceiling).\nBrain note: ${brain.context}\nOverride: Manual compliance authorization required.`;
      } else {
        responseText = `<thought>${thought}</thought>\nCOMPLIANCE VERIFIED:\n- Trade size checks passed.\n- Brain note: ${brain.context}\n- Concentration limits: active portfolio exposure complies with offline risk covenants.`;
      }
    } else {
      responseText = `<thought>${thought}</thought>\nCompliance Core Engine Operational:\n- Brain note: ${brain.context}\n- Absolute Risk Ceiling: $25,000.00\n- High-risk crypto concentration limit: $5,000.00\n- Status: Safe operation parameters. ${isModelTrained ? "[trained risk examples active]" : "[standard rules active]"}`;
    }
  }

  return { response: responseText + (includeSourceFooter ? sourceLine : "") + safetyLine, isFallback: true };
}

registerReasoningRoutes(app, {
  finalizeLocalReason,
  saveSessionState,
  conversationMemory: () => conversationMemory,
  conversationSummary: () => conversationSummary,
  conversationFocus: () => conversationFocus,
  getDebugPhases: (query, agentType) => {
    const intent = classifyEsokoIntent(String(query), agentType);
    return [
      `Routing request: ${intent}`,
      shouldUseWebResearch(String(query), intent) ? "Researching web/local sources" : "Checking memory and local knowledge",
      "Composing final answer"
    ];
  },
  sleep,
  streamTokenDelayMs: STREAM_TOKEN_DELAY_MS,
  writeSse
});

// --- Dataset and Fine-Tuning Simulator Routes ---

const datasetPath = path.join(process.cwd(), "ifa_blueprint", "synthetic_financial_cot.jsonl");

registerStorageRoutes(app, {
  appendVaultRow,
  applyDateFilters,
  asNumber,
  asString,
  buildRuntimeContext,
  businessVaultPath,
  conversationFocus: () => conversationFocus,
  conversationMemory,
  conversationSummary: () => conversationSummary,
  datasetPath,
  deleteTaughtLesson,
  ensureTrainingData,
  exportCleanInstructionDataset,
  getLocalSyntheticResponse,
  getTaughtRows,
  instructionDatasetPath,
  isFineTunedDeployed: () => isFineTunedDeployed,
  nextId,
  pathRelative: targetPath => path.relative(process.cwd(), targetPath),
  prices,
  readJsonl,
  resetConversationState,
  saveImmediateTeaching,
  saveStore,
  scoreBusinessIdea,
  splitList,
  store
});

app.get("/api/training/dataset", (req, res) => {
  try {
    fs.mkdirSync(path.dirname(datasetPath), { recursive: true });
    if (!fs.existsSync(datasetPath)) {
      fs.writeFileSync(datasetPath, '{"text": "### Instruction: Log initial deposit. ### Response: <thought>Credit Equity, Debit Cash</thought> Entry logged."}\n');
    }
    const content = fs.readFileSync(datasetPath, "utf-8");
    const lines = content.split("\n").filter(l => l.trim().length > 0);
    const list = lines.map((line, idx) => {
      try {
        const parsed = JSON.parse(line);
        // Parse "### Instruction: " and " ### Response: " out of it if possible
        const text = parsed.text || "";
        const instMatch = text.match(/### Instruction: (.*?) ### Response: (.*)/);
        if (instMatch) {
          return { id: idx, inst: instMatch[1].trim(), resp: instMatch[2].trim() };
        }
        return { id: idx, inst: "Sample Input", resp: text };
      } catch {
        return { id: idx, inst: "Corrupt entry", resp: line };
      }
    });
    res.json({ list });
  } catch (err: any) {
    res.status(500).json({ error: "Failed to read dataset: " + err.message });
  }
});

app.post("/api/training/dataset", (req, res) => {
  const { inst, resp } = req.body;
  if (!inst || !resp) {
    return res.status(400).json({ error: "Instruction and Response are required." });
  }
  try {
    fs.mkdirSync(path.dirname(datasetPath), { recursive: true });
    const formattedLine = JSON.stringify({
      text: `### Instruction: ${inst} ### Response: ${resp}`
    }) + "\n";
    fs.appendFileSync(datasetPath, formattedLine);
    res.json({ status: "success", message: "CoT Training Pair persisted offline to synthetic_financial_cot.jsonl" });
  } catch (err: any) {
    res.status(500).json({ error: "Failed to write dataset: " + err.message });
  }
});

app.post("/api/training/start", (req, res) => {
  if (isTraining) {
    return res.status(400).json({ error: "Fine-tuning process is already running." });
  }

  const { model, lr, epochs, batchSize, loraR, loraAlpha } = req.body;
  currentTrainParams = {
    model: model || "IFA-Tiny-Brain",
    lr: parseFloat(lr) || 0.0002,
    epochs: parseInt(epochs) || 3,
    batchSize: parseInt(batchSize) || 4,
    loraR: parseInt(loraR) || 8,
    loraAlpha: parseInt(loraAlpha) || 16
  };

  isTraining = true;
  trainingProgress = 0;
  trainingEpoch = 1;
  trainHistory = [];

  // Simulate weights training over epochs
  let currentStep = 0;
  let currentLoss = 2.45;
  let currentValLoss = 2.65;
  const totalSteps = currentTrainParams.epochs * 15;

  const trainInterval = setInterval(() => {
    if (!isTraining) {
      clearInterval(trainInterval);
      return;
    }

    currentStep += 1;
    trainingProgress = Math.min(Math.round((currentStep / totalSteps) * 100), 100);
    trainingEpoch = Math.min(Math.ceil((currentStep / totalSteps) * currentTrainParams.epochs), currentTrainParams.epochs);

    // Dynamic loss decay simulation
    const lrFactor = currentTrainParams.lr * 2000;
    const regularizationNoise = (Math.random() - 0.45) * 0.04;
    currentLoss = Math.max(0.12, currentLoss - (0.15 * lrFactor) + regularizationNoise);
    currentValLoss = Math.max(0.18, currentLoss * 1.08 + (Math.random() - 0.5) * 0.02);

    trainHistory.push({
      epoch: trainingEpoch,
      step: currentStep,
      loss: parseFloat(currentLoss.toFixed(4)),
      valLoss: parseFloat(currentValLoss.toFixed(4)),
      throughput: Math.round(380 + Math.random() * 80)
    });

    if (trainingProgress >= 100) {
      isTraining = false;
      isFineTunedDeployed = true; // Auto-activate fine-tuned model
      clearInterval(trainInterval);
    }
  }, 800);

  res.json({ status: "success", message: `Self-contained training simulation initiated for ${currentTrainParams.model}` });
});

app.get("/api/training/status", (req, res) => {
  res.json({
    isTraining,
    progress: trainingProgress,
    epoch: trainingEpoch,
    history: trainHistory,
    params: currentTrainParams,
    isFineTunedDeployed
  });
});

app.post("/api/training/toggle-tuned", (req, res) => {
  isFineTunedDeployed = !isFineTunedDeployed;
  res.json({ isFineTunedDeployed });
});

async function startServer() {
  const isProductionRuntime = process.env.NODE_ENV === "production" || (process.argv[1] || "").includes(`${path.sep}dist${path.sep}`);

  // Kick off live price refresh immediately and every 5 minutes
  refreshAllPrices().catch(() => {});
  setInterval(() => refreshAllPrices().catch(() => {}), 5 * 60 * 1000);

  if (!isProductionRuntime) {
    try {
      const vite = await createViteServer({
        server: { middlewareMode: true },
        appType: "spa",
      });
      app.use(vite.middlewares);
      console.info("[BOOT] Vite middleware enabled");
    } catch (viteError) {
      console.error("[BOOT] Vite middleware failed, continuing with Express API only", viteError);
    }
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
    console.log(`[BOOT] NIM enabled: ${nimEnabled}`);
  });
}

startServer();
