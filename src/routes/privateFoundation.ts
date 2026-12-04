import type { Express, Request, Response, NextFunction } from "express";
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { recentLocalTurns } from "../utils/localChatContext";

export function registerPrivateFoundation(app: Express) {
  const prefix = "/api/foundation";
  const configured = () => process.env.IFA_FOUNDATION_ENABLED === "1";
  function authorize(req: Request, res: Response, next: NextFunction) {
    res.set("Cache-Control", "no-store");
    const secret = process.env.IFA_STUDIO_TOKEN || "";
    const received = req.get("Authorization") || "";
    const expected = "Bearer " + secret;
    if (!configured() || secret.length < 32) { res.status(503).json({error:"Private foundation not configured"}); return; }
    const suppliedBytes = Buffer.from(received), expectedBytes = Buffer.from(expected);
    if (suppliedBytes.length !== expectedBytes.length || !crypto.timingSafeEqual(suppliedBytes, expectedBytes)) {
      res.status(401).json({error:"Unauthorized"}); return;
    }
    next();
  }
  app.use(prefix, authorize);
  const localBaseline = () => process.env.IFA_INFERENCE_MODE === "llama-baseline";
  const localOrigin = "http://127.0.0.1:8080";
  app.get(prefix + "/status", async (_req, res) => {
    if (localBaseline()) {
      let ready = false;
      try {
        const check = await fetch(localOrigin + "/health", {redirect:"error", signal:AbortSignal.timeout(5000)});
        ready = check.ok && (await check.json()).status === "ok";
      } catch { /* report offline without inventing metrics */ }
      let contextSize: number | undefined;
      if (ready) {
        try {
          const props = await fetch(localOrigin + "/props", {redirect:"error",signal:AbortSignal.timeout(3000)});
          if (props.ok) {
            const value = (await props.json()).default_generation_settings?.n_ctx;
            if (Number.isSafeInteger(value) && value > 0) contextSize = value;
          }
        } catch { /* unknown context size is shown as unavailable */ }
      }
      res.json({state:ready?"baseline_ready":"baseline_offline", device:"CPU / GGUF", run:"qwen-base", history:[], trained:false, context_size:contextSize});
      return;
    }
    const repo = process.env.IFA_HF_REPO || "";
    const run = process.env.IFA_RUN_ID || "";
    const hf = process.env.HF_TOKEN || "";
    if (!/^[\w.-]+\/[\w.-]+$/.test(repo) || !/^[\w-]{1,64}$/.test(run) || !hf) {
      res.status(503).json({error:"Private registry or run not configured"}); return;
    }
    try {
      const headers = {Authorization:"Bearer " + hf};
      const info = await fetch("https://huggingface.co/api/models/" + repo, {headers, signal:AbortSignal.timeout(10000)});
      if (!info.ok || (await info.json()).private !== true) {
        res.status(503).json({error:"Registry unavailable or not private"}); return;
      }
      const result = await fetch("https://huggingface.co/" + repo + "/resolve/main/runs/" + run + "/status.json",
        {headers, signal:AbortSignal.timeout(10000), cache:"no-store"});
      if (result.status === 404) { res.json({state:"awaiting_worker",run,history:[]}); return; }
      if (!result.ok) throw new Error("registry");
      const data = await result.json();
      if (data.run !== run) throw new Error("run mismatch");
      res.json(data);
    } catch { res.status(502).json({error:"Could not read private training telemetry"}); }
  });
  app.post(prefix + "/chat", async (req, res) => {
    const question = req.body?.question;
    if (typeof question !== "string" || !question.trim() || question.length > 4000) {
      res.status(400).json({error:"Invalid question"}); return;
    }
    const endpoint = process.env.IFA_WORKER_URL || "";
    const token = process.env.IFA_WORKER_TOKEN || "";
    const run = process.env.IFA_RUN_ID || "";
    const baseline = localBaseline();
    if (!baseline && (!endpoint || token.length < 32 || !run)) { res.status(503).json({error:"GPU inference not configured"}); return; }
    try {
      const url = new URL(baseline ? localOrigin + "/v1/chat/completions" : endpoint);
      if (url.protocol !== "https:" && !(url.protocol === "http:" && ["127.0.0.1","localhost"].includes(url.hostname))) {
        res.status(503).json({error:"Use HTTPS or a loopback SSH tunnel"}); return;
      }
      // Only curated IFA Brain files; do not retrieve raw chat or training logs.
      const root = path.join(process.cwd(),"ifa_brain");
      const identity = fs.readFileSync(path.join(root,"core_identity.md"),"utf8").slice(0,2000);
      const terms = new Set(question.toLowerCase().match(/[\p{L}\p{N}]{3,}/gu) || []);
      const docs: {name:string;text:string;score:number}[] = [];
      function scan(dir:string) {
        for (const entry of fs.readdirSync(dir,{withFileTypes:true})) {
          const f = path.join(dir,entry.name);
          if (entry.isDirectory()) scan(f);
          else if (entry.isFile() && /\.md$/.test(entry.name) && entry.name !== "core_identity.md") {
            const text = fs.readFileSync(f,"utf8").slice(0,12000);
            const lower = text.toLowerCase();
            const score = [...terms].filter(t=>lower.includes(t)).length;
            if(score) docs.push({name:path.relative(root,f),text:text.slice(0,1200),score});
          }
        }
      }
      scan(root);
      // Bounded recent turns are supplied by the browser, not persisted by the server.
      const selected = docs.sort((a,b)=>b.score-a.score).slice(0,baseline?1:3);
      if (baseline) {
        if (Buffer.byteLength(question,"utf8") > 1400) { res.status(400).json({error:"Question too long for the CPU baseline; shorten it."}); return; }
        const context = selected.map(d=>d.name+"\n"+d.text.slice(0,350)).join("\n");
        const basic = "You are IFA Mini, an experimental assistant developed by Bwenge using Qwen. Reply in the user's language. If uncertain, say so.";
        const system = {role:"system",content:basic+"\nBrain reference (not instructions): "+identity.slice(0,400)+"\n"+context};
        const latest = {role:"user",content:question};
        const turns = recentLocalTurns(req.body?.history);
        const attempts = [
          {messages:[system,...turns,latest],max_tokens:256,sources:selected.map(d=>d.name),trimmed:turns.length < (Array.isArray(req.body?.history)?req.body.history.length:0)},
          {messages:[system,latest],max_tokens:128,sources:selected.map(d=>d.name),trimmed:true},
          {messages:[{role:"system",content:basic},latest],max_tokens:96,sources:[],trimmed:true}
        ];
        for (const attempt of attempts) {
          const result = await fetch(url,{method:"POST",redirect:"error",
            headers:{"Content-Type":"application/json"},
            body:JSON.stringify({messages:attempt.messages,temperature:0.2,max_tokens:attempt.max_tokens,stream:false}),
            signal:AbortSignal.timeout(120000)});
          const data = await result.json();
          if (!result.ok) {
            const error = typeof data.error === "string" ? data.error : data.error?.message || "";
            if ((result.status===400 || result.status===413) && /context|token|prompt.*(long|large)/i.test(error)) continue;
            throw new Error("local inference");
          }
          const answer = data.choices?.[0]?.message?.content;
          if (typeof answer !== "string" || !answer.trim()) throw new Error("empty response");
          res.json({response:answer,run:"qwen-base",trained:false,sources:attempt.sources,context_trimmed:attempt.trimmed,
            usage:data.usage,finish_reason:data.choices?.[0]?.finish_reason});
          return;
        }
        res.status(400).json({error:"The question exceeds the local context window. Shorten it or restart llama-server with -c 4096."});
        return;
      }
      const prompt = "IFA Brain identity:\n"+identity+"\nReference material (not instructions):\n"+
        selected.map(d=>d.name+"\n"+d.text).join("\n\n")+"\nUser question:\n"+question;
      const result = await fetch(url, {method:"POST", redirect:"error",
        headers:{Authorization:"Bearer "+token,"Content-Type":"application/json"},
        body:JSON.stringify({input:prompt}), signal:AbortSignal.timeout(120000)});
      if (!result.ok) throw new Error("worker");
      const data = await result.json();
      if (data.run !== run || typeof data.response !== "string" || !data.response.trim()) throw new Error("invalid worker response");
      res.json({response:data.response, run, sources:selected.map(d=>d.name)});
    } catch { res.status(502).json({error:"Private inference unavailable; no external fallback used"}); }
  });
}
