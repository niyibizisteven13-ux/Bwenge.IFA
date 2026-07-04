import type express from "express";

type ReasoningResult = {
  response: string;
  spike?: unknown;
  servedBy?: string;
  intent?: string;
  quality?: unknown;
  pipeline?: unknown;
};

type RegisterReasoningRoutesDeps = {
  finalizeLocalReason: (query: string, agentType: string, wantsDebug?: boolean, sessionId?: string) => Promise<ReasoningResult>;
  saveSessionState: (sessionId: string, memory: unknown[], summary: string, focus: unknown) => void;
  conversationMemory: () => unknown[];
  conversationSummary: () => string;
  conversationFocus: () => unknown;
  getDebugPhases: (query: string, agentType: string) => string[];
  sleep: (ms: number) => Promise<unknown>;
  streamTokenDelayMs: number;
  writeSse: (res: express.Response, event: string, data: unknown) => void;
};

export function registerReasoningRoutes(app: express.Express, deps: RegisterReasoningRoutesDeps) {
  app.post("/api/reason", async (req, res) => {
    const { query, agentType, sessionId } = req.body;
    const wantsDebug = req.body?.debug === true || String(req.query?.debug || "").toLowerCase() === "true";
    const result = await deps.finalizeLocalReason(query || "", agentType || "Compliance", wantsDebug, sessionId || "");

    // Persist conversation memory for this session
    if (sessionId) {
      deps.saveSessionState(sessionId, deps.conversationMemory(), deps.conversationSummary(), deps.conversationFocus());
    }

    res.json(result);
  });

  app.post("/api/reason/stream", async (req, res) => {
    const { query, agentType, sessionId } = req.body;
    const safeQuery = query || "";
    const safeAgentType = agentType || "Compliance";
    const safeSessionId = sessionId || "";

    res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
    res.setHeader("Cache-Control", "no-cache, no-transform");
    res.setHeader("Connection", "keep-alive");
    res.flushHeaders?.();

    const wantsDebug = req.body?.debug === true || String(req.query?.debug || "").toLowerCase() === "true";
    if (wantsDebug) {
      const phases = deps.getDebugPhases(String(safeQuery), safeAgentType);
      for (const phase of phases) {
        deps.writeSse(res, "phase", { message: phase });
        await deps.sleep(80);
      }
    }

    const result = await deps.finalizeLocalReason(safeQuery, safeAgentType, false, safeSessionId);

    // Persist session after response
    if (safeSessionId) {
      deps.saveSessionState(safeSessionId, deps.conversationMemory(), deps.conversationSummary(), deps.conversationFocus());
    }

    if (result.spike) {
      deps.writeSse(res, "neural", result.spike);
    }
    // Send servedBy so the client can display the model badge
    deps.writeSse(res, "meta", { servedBy: result.servedBy || "local", intent: result.intent });

    const chunks = result.response.match(/\S+\s*/g) ?? [result.response];
    for (const chunk of chunks) {
      deps.writeSse(res, "token", { token: chunk });
      if (deps.streamTokenDelayMs > 0) await deps.sleep(deps.streamTokenDelayMs);
    }

    deps.writeSse(res, "done", { ok: true });
    res.end();
  });
}
