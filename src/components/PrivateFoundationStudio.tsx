import React, {useEffect,useState} from "react";

type Metric = {step:number;loss?:number;eval_loss?:number};
type Status = {state:string;trained?:boolean;run?:string;step?:number;total?:number;gpu?:string;device?:string;gpu_allocated_gib?:number;updated_at?:string;history?:Metric[];base_loss?:Record<string,number>;adapter_loss?:Record<string,number>;checkpoint?:string;error_type?:string};

export default function PrivateFoundationStudio() {
  const [draft,setDraft]=useState("");
  const [token,setToken]=useState("");
  const [status,setStatus]=useState<Status|null>(null);
  const [error,setError]=useState("");
  const [question,setQuestion]=useState("");
  const [answer,setAnswer]=useState("");
  const [busy,setBusy]=useState(false);
  useEffect(()=>{
    if(!token) return;
    let active=true;
    async function refresh(){
      try {
        const res=await fetch("/api/foundation/status",{headers:{Authorization:"Bearer "+token},cache:"no-store"});
        const data=await res.json();
        if(!res.ok) throw new Error(data.error||"Status unavailable");
        if(active){setStatus(data);setError("");}
      } catch(e){if(active){setError(e instanceof Error?e.message:"Status unavailable");setStatus(null);}}
    }
    void refresh();
    const timer=setInterval(refresh,30000);
    return ()=>{active=false;clearInterval(timer);};
  },[token]);
  async function ask(){
    setBusy(true);setAnswer("");
    try {
      const r=await fetch("/api/foundation/chat",{method:"POST",headers:{Authorization:"Bearer "+token,"Content-Type":"application/json"},body:JSON.stringify({question})});
      const d=await r.json();
      setAnswer(r.ok?d.response:d.error||"Worker unavailable");
    } catch {setAnswer("Private worker unavailable");}
    finally{setBusy(false);}
  }
  const progress=status?.total?Math.min(100,Math.round(100*(status.step||0)/status.total)):null;
  const latest=status?.history?.filter(m=>typeof m.loss==="number").slice(-1)[0];
  const stale=status?.updated_at && Date.now()-Date.parse(status.updated_at)>120000 && ["loading","training","evaluating_base","evaluating_adapter"].includes(status.state);
  return <section className="bg-slate-900 border border-slate-800 rounded-2xl p-6 space-y-4 text-left">
    <h2 className="text-lg text-white font-bold">IFA Private Foundation Studio</h2>
    <p className="text-sm text-slate-400">Qwen2.5-1.5B · cloud QLoRA / CPU pilot · private registry. Start the GPU job manually using foundation/README.md.</p>
    <div className="flex gap-2 flex-wrap">
      <input type="password" autoComplete="off" value={draft} onChange={e=>setDraft(e.target.value)} placeholder="Studio access token" className="bg-slate-950 border border-slate-700 rounded p-2 text-white"/>
      <button className="bg-emerald-600 rounded p-2 text-white" onClick={()=>{setStatus(null);setAnswer("");setToken(draft);setDraft("");}} disabled={!draft}>Connect</button>
      <button className="border border-slate-700 rounded p-2" onClick={()=>{setToken("");setDraft("");setStatus(null);setAnswer("");setError("");}}>Disconnect</button>
    </div>
    {error && <p role="alert" className="text-amber-400">{error}</p>}
    {status && <div className="space-y-3">
      <p className="text-emerald-300">{status.state === "baseline_ready" ? "Local Qwen baseline ready — not fine-tuned" : status.state === "baseline_offline" ? "Local llama.cpp server offline" : status.state} {stale?"(telemetry stale — worker may have stopped)":""}</p>
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        {[["Run",status.run],["Compute",status.gpu??status.device],["GPU allocated GiB",status.gpu_allocated_gib],["Step",status.step],["Progress",progress===null?undefined:progress+"%"],["Training loss",latest?.loss?.toFixed(4)],["Checkpoint",status.checkpoint],["Last update",status.updated_at]].map(([label,value])=><div key={label} className="bg-slate-950 rounded p-3"><p className="text-xs text-slate-400">{label}</p><p className="text-white break-words">{value??"—"}</p></div>)}
      </div>
      {progress!==null && <progress className="w-full" max={100} value={progress}/>}
      {status.error_type && <p className="text-amber-400">Worker failure: {status.error_type}</p>}
      <table className="w-full text-sm"><thead><tr><th>Language</th><th>Base loss</th><th>Adapter loss</th></tr></thead><tbody>{["en","rw","fr"].map(lang=><tr key={lang}><td>{lang}</td><td>{status.base_loss?.[lang]?.toFixed(4)??"—"}</td><td>{status.adapter_loss?.[lang]?.toFixed(4)??"—"}</td></tr>)}</tbody></table>
      <p className="text-xs text-slate-400">Lower held-out loss is only a preliminary metric; human review is required before serving.</p>
    </div>}
    <div className="border-t border-slate-700 pt-4 space-y-2">
      <h3 className="font-bold text-white">Private IFA Brain chat</h3>
      <textarea value={question} onChange={e=>setQuestion(e.target.value)} maxLength={status?.trained===false?600:4000} placeholder="Ask IFA in English, Kinyarwanda or French" className="w-full bg-slate-950 border border-slate-700 rounded p-3 text-white"/>
      <button className="bg-emerald-600 rounded p-2 text-white disabled:opacity-50" onClick={ask} disabled={!token||!question.trim()||busy}>{busy?"Generating…":"Ask private IFA"}</button>
      {answer && <p className="whitespace-pre-wrap text-slate-200">{answer}</p>}
    </div>
  </section>;
}
