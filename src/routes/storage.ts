import fs from "fs";
import path from "path";
import type express from "express";

type StorageDeps = {
  appendVaultRow: (question: string, answer: string, domain?: string, source?: string, qualityScore?: number) => unknown;
  applyDateFilters: <T extends { timestamp: string }>(rows: T[], startDate?: unknown, endDate?: unknown) => T[];
  asNumber: (value: unknown, fallback?: number) => number;
  asString: (value: unknown, fallback?: string) => string;
  buildRuntimeContext: (query: string) => string;
  businessVaultPath: string;
  conversationFocus: () => unknown;
  conversationMemory: unknown[];
  conversationSummary: () => string;
  datasetPath: string;
  deleteTaughtLesson: (question: string) => void;
  ensureTrainingData: () => void;
  exportCleanInstructionDataset: () => unknown[];
  getLocalSyntheticResponse: (query: string, agentType: string, isModelTrained?: boolean) => { response: string };
  getTaughtRows: () => unknown[];
  instructionDatasetPath: string;
  isFineTunedDeployed: () => boolean;
  nextId: (rows: Array<{ id: number }>) => number;
  pathRelative: (targetPath: string) => string;
  prices: Record<string, number>;
  readJsonl: (filePath: string) => unknown[];
  resetConversationState: () => void;
  saveImmediateTeaching: (question: string, answer: string, agentType: string) => void;
  saveStore: () => void;
  scoreBusinessIdea: (input: any) => number;
  splitList: (value: unknown) => string[];
  store: any;
};

export function registerStorageRoutes(app: express.Express, deps: StorageDeps) {
  app.get("/api/data", (req, res) => {
    const { symbol, startDate, endDate } = req.query;
    const symbolFilter = typeof symbol === "string" ? symbol.trim().toUpperCase() : "";
    const trades = deps.applyDateFilters(deps.store.trades, startDate, endDate)
      .filter((trade: any) => !symbolFilter || trade.symbol.includes(symbolFilter));
    const ledger = deps.applyDateFilters(deps.store.ledger, startDate, endDate)
      .filter((entry: any) => !symbolFilter || entry.description.toUpperCase().includes(symbolFilter));

    res.json({ ledger, trades });
  });

  app.post("/api/action", async (req, res) => {
    const { action, params } = req.body;
    const ts = new Date().toISOString();

    if (action === "trade") {
      const { symbol, side, qty } = params;
      const price = deps.prices[symbol.toUpperCase()] || (Math.random() * 100 + 50);
      const totalCost = qty * price;

      if (totalCost > 25000) {
        return res.status(400).json({ error: "COMPLIANCE BREACH: Trade size exceeds absolute risk ceiling ($25,000)." });
      }

      if ((symbol === "BTC" || symbol === "ETH") && totalCost > 5000) {
        return res.status(400).json({ error: "COMPLIANCE BREACH: Excessive concentration in high-volatility digital assets." });
      }

      deps.store.trades.push({
        id: deps.nextId(deps.store.trades),
        symbol: symbol.toUpperCase(),
        side,
        price,
        quantity: qty,
        timestamp: ts
      });
      deps.store.ledger.push({
        id: deps.nextId(deps.store.ledger),
        timestamp: ts,
        account_debit: side === "BUY" ? "Assets:Securities" : "Assets:Cash",
        account_credit: side === "BUY" ? "Assets:Cash" : "Assets:Securities",
        amount: totalCost,
        description: `${side} ${qty} ${symbol.toUpperCase()} @ ${price.toFixed(2)}`,
        agent_id: "Quant-Agent"
      });
      deps.saveStore();

      res.json({ status: "success", message: `Executed ${side} ${qty} ${symbol.toUpperCase()} at market price $${price.toFixed(2)}` });
    } else {
      res.status(400).json({ error: "Unknown action" });
    }
  });

  app.get("/api/business/overview", (req, res) => {
    res.json({
      profiles: deps.store.businessProfiles.slice(-10).reverse(),
      ideas: deps.store.businessIdeas.slice(-10).reverse(),
      marketResearch: deps.store.marketResearch.slice(-10).reverse(),
      reports: deps.store.reports.slice(-10).reverse(),
      trainingExamples: deps.store.trainingExamples.slice(-10).reverse(),
      counts: {
        profiles: deps.store.businessProfiles.length,
        ideas: deps.store.businessIdeas.length,
        marketResearch: deps.store.marketResearch.length,
        reports: deps.store.reports.length,
        trainingExamples: deps.store.trainingExamples.length
      }
    });
  });

  app.get("/api/memory/context", (req, res) => {
    const query = deps.asString(req.query.query);
    res.json({
      turns: deps.conversationMemory.slice(-10),
      conversationSummary: deps.conversationSummary(),
      conversationFocus: deps.conversationFocus(),
      ledgerRows: deps.store.ledger.slice(-10).reverse(),
      tradeRows: deps.store.trades.slice(-10).reverse(),
      runtimeContext: deps.buildRuntimeContext(query)
    });
  });

  app.get("/api/conversation/state", (req, res) => {
    res.json({
      turns: deps.conversationMemory.slice(-10),
      conversationSummary: deps.conversationSummary(),
      conversationFocus: deps.conversationFocus()
    });
  });

  app.post("/api/conversation/reset", (req, res) => {
    deps.resetConversationState();
    res.json({
      ok: true,
      conversationSummary: deps.conversationSummary(),
      conversationFocus: deps.conversationFocus()
    });
  });

  app.post("/api/training/export-instructions", (req, res) => {
    const rows = deps.exportCleanInstructionDataset();
    res.json({ path: deps.pathRelative(deps.instructionDatasetPath), rows: rows.length });
  });

  app.get("/api/training/vault", (req, res) => {
    deps.ensureTrainingData();
    const rows = deps.readJsonl(deps.businessVaultPath);
    res.json({
      path: deps.pathRelative(deps.businessVaultPath),
      rows,
      count: rows.length,
      exportPath: deps.pathRelative(deps.instructionDatasetPath)
    });
  });

  app.post("/api/training/vault", (req, res) => {
    const { question, answer, domain = "business", source = "manual", qualityScore = 4 } = req.body || {};
    if (!deps.asString(question) || !deps.asString(answer) || deps.asString(answer).length < 20) {
      return res.status(400).json({ error: "Question and a useful answer of at least 20 characters are required." });
    }

    const row = deps.appendVaultRow(deps.asString(question), deps.asString(answer), deps.asString(domain, "business"), deps.asString(source, "manual"), deps.asNumber(qualityScore, 4));
    res.json({ row });
  });

  app.get("/api/memory/lessons", (req, res) => {
    res.json({ lessons: deps.getTaughtRows().slice(0, 200) });
  });

  app.post("/api/memory/teach", (req, res) => {
    const question = deps.asString(req.body?.question);
    const answer = deps.asString(req.body?.answer);
    const agentType = deps.asString(req.body?.agentType, "Quant");

    if (!question || answer.length < 3) {
      return res.status(400).json({ error: "Question and answer are required." });
    }

    deps.saveImmediateTeaching(question, answer, agentType);
    res.json({ status: "trained", question, answer });
  });

  app.delete("/api/memory/lessons", (req, res) => {
    const question = deps.asString(req.body?.question);
    if (!question) return res.status(400).json({ error: "question is required" });
    deps.deleteTaughtLesson(question);
    res.json({ status: "deleted", question });
  });

  app.get("/api/evaluations", (req, res) => {
    const weak = deps.store.evaluations.filter((item: any) => item.score < 3);
    res.json({
      list: deps.store.evaluations.slice(-25).reverse(),
      weak,
      averageScore: deps.store.evaluations.length
        ? Math.round((deps.store.evaluations.reduce((sum: number, item: any) => sum + item.score, 0) / deps.store.evaluations.length) * 100) / 100
        : 0
    });
  });

  app.post("/api/evaluations", (req, res) => {
    const payload = req.body || {};
    const question = deps.asString(payload.question);
    const agentType = deps.asString(payload.agentType, "Business");
    const correction = deps.asString(payload.correction);
    const score = Math.max(1, Math.min(5, deps.asNumber(payload.score, 3)));
    const answer = deps.asString(payload.answer) || deps.getLocalSyntheticResponse(question, agentType, deps.isFineTunedDeployed()).response;

    if (!question) {
      return res.status(400).json({ error: "Question is required." });
    }

    const record = {
      id: deps.nextId(deps.store.evaluations),
      question,
      agentType,
      answer,
      score,
      correction,
      promotedToVault: false,
      createdAt: new Date().toISOString()
    };

    if (score < 3 && correction.length >= 20) {
      deps.appendVaultRow(question, correction, "business", "weakness-correction", 5);
      record.promotedToVault = true;
    }

    deps.store.evaluations.push(record);
    deps.saveStore();
    res.json({ record });
  });

  app.post("/api/business/ideas", (req, res) => {
    const payload = req.body || {};
    const base = {
      title: deps.asString(payload.title, "Untitled business idea"),
      customer: deps.asString(payload.customer),
      problem: deps.asString(payload.problem),
      solution: deps.asString(payload.solution),
      revenueModel: deps.asString(payload.revenueModel),
      startupCost: deps.asNumber(payload.startupCost)
    };

    if (!base.title || !base.customer || !base.problem || !base.solution) {
      return res.status(400).json({ error: "Title, customer, problem, and solution are required." });
    }

    const score = deps.scoreBusinessIdea(base);
    const idea = {
      id: deps.nextId(deps.store.businessIdeas),
      ...base,
      score,
      risks: [
        "Validate customer willingness to pay before scaling.",
        "Track startup cost against available cashflow.",
        "Check local licensing, tax, and compliance requirements."
      ],
      nextActions: [
        "Interview 10 target customers.",
        "Create a one-page offer and pricing test.",
        "Record expected revenue, fixed costs, and variable costs.",
        "Add 3 strong training examples for this business domain."
      ],
      createdAt: new Date().toISOString()
    };

    deps.store.businessIdeas.push(idea);
    deps.saveStore();
    res.json({ idea });
  });

  app.post("/api/business/market-research", (req, res) => {
    const payload = req.body || {};
    const research = {
      id: deps.nextId(deps.store.marketResearch),
      market: deps.asString(payload.market),
      segment: deps.asString(payload.segment),
      competitors: deps.asString(payload.competitors),
      priceRange: deps.asString(payload.priceRange),
      demandSignals: deps.asString(payload.demandSignals),
      opportunities: deps.splitList(payload.opportunities),
      risks: deps.splitList(payload.risks),
      createdAt: new Date().toISOString()
    };

    if (!research.market || !research.segment) {
      return res.status(400).json({ error: "Market and segment are required." });
    }

    deps.store.marketResearch.push(research);
    deps.saveStore();
    res.json({ research });
  });

  app.post("/api/business/reports", (req, res) => {
    const { type = "business_plan" } = req.body || {};
    const latestIdea = deps.store.businessIdeas[deps.store.businessIdeas.length - 1];
    const latestResearch = deps.store.marketResearch[deps.store.marketResearch.length - 1];

    const title = latestIdea ? `${latestIdea.title} Development Report` : "IFA Business Development Report";
    const content = [
      `# ${title}`,
      "",
      "## Business Idea",
      latestIdea
        ? `Customer: ${latestIdea.customer}\nProblem: ${latestIdea.problem}\nSolution: ${latestIdea.solution}\nRevenue Model: ${latestIdea.revenueModel}\nValidation Score: ${latestIdea.score}/100`
        : "No business idea recorded yet.",
      "",
      "## Market Notes",
      latestResearch
        ? `Market: ${latestResearch.market}\nSegment: ${latestResearch.segment}\nCompetitors: ${latestResearch.competitors || "Not recorded"}\nPrice Range: ${latestResearch.priceRange || "Not recorded"}\nDemand Signals: ${latestResearch.demandSignals || "Not recorded"}`
        : "No market research recorded yet.",
      "",
      "## Next Actions",
      latestIdea ? latestIdea.nextActions.map((action: string) => `- ${action}`).join("\n") : "- Add a business idea.\n- Add market research.\n- Add training examples."
    ].join("\n");

    const report = {
      id: deps.nextId(deps.store.reports),
      title,
      type: type === "market_research" || type === "cashflow" || type === "strategy" ? type : "business_plan",
      content,
      createdAt: new Date().toISOString()
    };

    deps.store.reports.push(report);
    deps.saveStore();
    res.json({ report });
  });

  app.post("/api/business/training-examples", (req, res) => {
    const payload = req.body || {};
    const domain = deps.asString(payload.domain, "business");
    const example = {
      id: deps.nextId(deps.store.trainingExamples),
      domain,
      instruction: deps.asString(payload.instruction),
      response: deps.asString(payload.response),
      createdAt: new Date().toISOString()
    };

    if (!example.instruction || !example.response) {
      return res.status(400).json({ error: "Instruction and response are required." });
    }

    deps.store.trainingExamples.push(example);
    fs.mkdirSync(path.dirname(deps.datasetPath), { recursive: true });
    fs.appendFileSync(deps.datasetPath, JSON.stringify({
      text: `### Instruction: [${example.domain}] ${example.instruction} ### Response: ${example.response}`
    }) + "\n");
    deps.saveStore();
    res.json({ example });
  });
}
