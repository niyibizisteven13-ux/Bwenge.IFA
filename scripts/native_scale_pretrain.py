"""IFA native scaling: random-init GPT-style language model, document-level holdout."""
import argparse, json, random, math, hashlib
from ifa_checkpoint import atomic_json
from pathlib import Path
import torch
from tokenizers import Tokenizer
from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainingArguments, TrainerCallback
from transformers.trainer_utils import get_last_checkpoint
from datasets import Dataset

PROFILES={"5m":(256,4,8),"25m":(512,6,8),"100m":(768,13,12),"350m":(1024,27,16),"1b":(1536,35,24)}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True,help="Directory containing en.jsonl, fr.jsonl, rw.jsonl and tokenizer.json")
    p.add_argument("--out",required=True)
    p.add_argument("--profile",choices=PROFILES,default="5m")
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--context",type=int,default=256)
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--accum",type=int,default=16)
    p.add_argument("--count-only",action="store_true")
    p.add_argument("--cpu", action="store_true", help="Run the 5m profile in full precision on CPU")
    p.add_argument("--languages",nargs="+",choices=["en","fr","rw"],default=["en","fr","rw"])
    a=p.parse_args()
    if len(set(a.languages))!=len(a.languages):p.error("Duplicate languages")
    a.languages=sorted(a.languages)
    root=Path(a.data); out=Path(a.out)
    tokenizer=Tokenizer.from_file(str(root/"tokenizer.json"))
    eos=tokenizer.token_to_id("[EOS]")
    if eos is None: raise ValueError("Tokenizer must contain [EOS]")
    width,layers,heads=PROFILES[a.profile]
    config=GPT2Config(vocab_size=tokenizer.get_vocab_size(),n_positions=a.context,n_embd=width,n_layer=layers,n_head=heads,n_inner=4*width,eos_token_id=eos,pad_token_id=tokenizer.token_to_id("[PAD]"),use_cache=False)
    # Meta tensors let the parameter count be computed without allocating weights.
    with torch.device("meta"):
        probe=GPT2LMHeadModel(config)
    params=sum(x.numel() for x in probe.parameters())
    del probe
    print("Parameters:",f"{params:,}",flush=True)
    if a.count_only: return
    if a.cpu and a.profile != "5m": p.error("--cpu only supports the 5m profile")
    if not a.cpu and not torch.cuda.is_available(): raise RuntimeError("Select a GPU runtime first or use --cpu for a small experiment")
    if a.profile=="1b" and torch.cuda.mem_get_info()[0]<24*1024**3:
        raise RuntimeError("1B full AdamW training is blocked on this GPU; use a larger GPU or a tested sharded/offloaded trainer.")
    train=[]; valid=[]; seen=set()
    for lang in a.languages:
        rows=[]
        with (root/f"{lang}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                text=json.loads(line)["text"].strip()
                if text and text not in seen:
                    seen.add(text); rows.append(text)
        random.Random(42).shuffle(rows)
        if len(rows)<2: raise ValueError(f"Insufficient {lang} documents")
        n=max(1,len(rows)//20)
        train.extend(rows[n:]); valid.extend(rows[:n])
    def blocks(rows):
        buf=[]; result=[]
        for text in rows:
            buf.extend(tokenizer.encode(text).ids+[eos])
            usable=len(buf)//a.context*a.context
            result.extend({"input_ids":buf[i:i+a.context]} for i in range(0,usable,a.context))
            buf=buf[usable:]
        if not result: raise ValueError("No complete token blocks")
        return Dataset.from_list(result)
    random.Random(42).shuffle(train); random.Random(43).shuffle(valid)
    tr,va=blocks(train),blocks(valid)
    print("Train tokens:",len(tr)*a.context,"Validation tokens:",len(va)*a.context,flush=True)
    out.mkdir(parents=True,exist_ok=True)
    fingerprints={}
    for pth in [root/"tokenizer.json"]+[root/(lang+".jsonl") for lang in a.languages]:
        with pth.open("rb") as f:fingerprints[pth.name]=hashlib.file_digest(f,"sha256").hexdigest()
    manifest={"fingerprints":fingerprints,"target_steps":a.steps,"languages":a.languages,"dataset":str(root.resolve()),"profile":a.profile,"context":a.context,"parameters":params,"vocab":tokenizer.get_vocab_size(),"batch":a.batch,"accum":a.accum}
    if a.cpu:
        manifest["device"] = "cpu"
    mf=out/"run_config.json"
    if mf.exists() and json.loads(mf.read_text())!=manifest: raise ValueError("Run configuration mismatch; choose a new output directory")
    atomic_json(manifest,mf)
    tokenizer.save(str(out/"tokenizer.json"))
    torch.manual_seed(42)
    model=GPT2LMHeadModel(config)
    def collate(rows):
        ids=torch.tensor([r["input_ids"] for r in rows],dtype=torch.long)
        return {"input_ids":ids,"labels":ids.clone()}
    args=TrainingArguments(output_dir=str(out),max_steps=a.steps,per_device_train_batch_size=a.batch,per_device_eval_batch_size=2,gradient_accumulation_steps=a.accum,learning_rate=3e-4,warmup_steps=min(100,a.steps//10),weight_decay=.1,fp16=not a.cpu,use_cpu=a.cpu,gradient_checkpointing=not a.cpu,logging_steps=10,save_steps=min(100,a.steps),eval_steps=min(100,a.steps),eval_strategy="steps",save_total_limit=2,report_to="none",seed=42,eval_on_start=True)
    class StudioProgress(TrainerCallback):
        def on_log(self,args,state,control,logs=None,**kwargs):
            values={k:float(v) for k,v in (logs or {}).items() if k in ("loss","eval_loss","train_loss","epoch","learning_rate") and isinstance(v,(int,float)) and math.isfinite(v)}
            print(json.dumps({**values,"global_step":state.global_step,"max_steps":state.max_steps,"parameters":params}),flush=True)
        def on_save(self,args,state,control,**kwargs):
            print(json.dumps({"global_step":state.global_step,"max_steps":state.max_steps,"parameters":params,"checkpoint_step":state.global_step}),flush=True)
    trainer=Trainer(model=model,args=args,train_dataset=tr,eval_dataset=va,data_collator=collate,callbacks=[StudioProgress()])
    trainer.train(resume_from_checkpoint=get_last_checkpoint(str(out)))
    metrics=trainer.evaluate()
    metrics["perplexity"]=math.exp(min(20,metrics["eval_loss"]))
    metrics.update({"parameters":params,"global_step":trainer.state.global_step,"max_steps":trainer.state.max_steps})
    trainer.save_model(str(out/"final"))
    tokenizer.save(str(out/"final"/"tokenizer.json"))
    (out/"final"/"manifest.json").write_text(json.dumps({"current_step":trainer.state.global_step,"parameter_count":params,"evaluation_scope":"held-out corpus documents","languages":a.languages},indent=2))
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2))
    print(metrics)
if __name__=="__main__": main()
