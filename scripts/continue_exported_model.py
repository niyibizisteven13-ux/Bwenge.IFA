"""Continue an exported native GPT2 model on a new Kinyarwanda corpus.
Warm start from saved weights; interrupted continuation resumes its own optimizer/scheduler checkpoint.
Never modifies source artifacts. Run inside an interactive GPU notebook.
"""
import argparse, hashlib, json, math, random
from pathlib import Path
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from transformers import GPT2LMHeadModel, Trainer, TrainerCallback, TrainingArguments
from studio_reporter import StudioReporter
from transformers.trainer_utils import get_last_checkpoint
from ifa_checkpoint import atomic_json
from ifa_instruction_train import model_digest

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True)
    p.add_argument("--data",required=True,action="append",help="Repeat for multilingual JSONL documents with text field")
    p.add_argument("--out",required=True)
    p.add_argument("--additional-steps",type=int,default=300)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--accum",type=int,default=4)
    p.add_argument("--connection",help="Private report-only JSON for a new experiment")
    a=p.parse_args()
    if not 1<=a.additional_steps<=10000 or not 1<=a.batch<=32 or not 1<=a.accum<=64:p.error("Invalid training limits")
    if not torch.cuda.is_available():raise RuntimeError("Select a GPU runtime")
    src=Path(a.model).resolve();out=Path(a.out).resolve()
    if out==src or src in out.parents or out in src.parents:raise ValueError("Choose a new output directory separate from source")
    manifest=json.loads((src/"manifest.json").read_text())
    prior=manifest["current_step"]
    if type(prior) is not int or prior<0:raise ValueError("Invalid source step")
    tok=Tokenizer.from_file(str(src/"tokenizer.json"))
    model=GPT2LMHeadModel.from_pretrained(str(src),local_files_only=True,use_safetensors=True)
    if model.config.vocab_size!=tok.get_vocab_size():raise ValueError("Tokenizer vocabulary does not match weights")
    params=sum(v.numel() for v in model.parameters())
    if params!=manifest["parameter_count"]:raise ValueError("Manifest parameter count differs from weights")
    eos=model.config.eos_token_id
    if not isinstance(eos,int) or not 0<=eos<tok.get_vocab_size():raise ValueError("Invalid EOS ID; inspect model config before training")
    context=min(256,model.config.n_positions)
    reporter=StudioReporter(Path(a.connection).read_bytes()) if a.connection else None
    def report(status,message,**m):
        if reporter and not reporter.report(status,message,**m):print("Dashboard report not acknowledged",flush=True)
    report("preparing","Loading exported weights or compatible run checkpoint",parameters=params,global_step=prior,max_steps=prior+a.additional_steps)
    docs=[];seen=set()
    data_hashes=[]
    for filename in a.data:
        with open(filename,"rb") as f:data_hashes.append(hashlib.file_digest(f,"sha256").hexdigest())
        with open(filename,encoding="utf-8") as f:
            for line in f:
                if not line.strip():continue
                t=json.loads(line)["text"].strip()
                key=hashlib.sha256(t.encode()).hexdigest()
                if len(t)>=80 and key not in seen:docs.append(t);seen.add(key)
    if len(docs)<20:raise ValueError("Need at least 20 distinct documents")
    random.Random(42).shuffle(docs);n=max(1,len(docs)//20)
    def blocks(rows):
        buffer=[];data=[]
        for t in rows:
            buffer.extend(tok.encode(t).ids+[eos])
            stop=len(buffer)//context*context
            data.extend({"input_ids":buffer[i:i+context]} for i in range(0,stop,context))
            buffer=buffer[stop:]
        if not data:raise ValueError("Insufficient full token blocks")
        return Dataset.from_list(data)
    train,val=blocks(docs[n:]),blocks(docs[:n])
    signature={"source":model_digest(src),"data":data_hashes,"additional_steps":a.additional_steps,"batch":a.batch,"accum":a.accum}
    out.mkdir(parents=True,exist_ok=True)
    sigpath=out/"continuation_config.json"
    if sigpath.exists():
        if json.loads(sigpath.read_text())!=signature:raise ValueError("Continuation configuration changed; choose a new run")
    elif any(out.iterdir()):raise ValueError("Legacy or unknown run; choose a new output directory")
    atomic_json(signature,sigpath)
    tok.save(str(out/"tokenizer.json"))
    print("Train token positions:",len(train)*context,"Held-out token positions:",len(val)*context,"Parameters:",params,flush=True)
    def collate(rows):
        ids=torch.tensor([r["input_ids"] for r in rows],dtype=torch.long)
        return {"input_ids":ids,"labels":ids.clone()}
    class Progress(TrainerCallback):
        def on_log(self,args,state,control,logs=None,**kw):
            row={k:float(v) for k,v in (logs or {}).items() if k in {"loss","eval_loss","train_loss","learning_rate","epoch"} and isinstance(v,(int,float)) and math.isfinite(v)}
            row.update(global_step=prior+state.global_step,max_steps=prior+a.additional_steps,parameters=params)
            print(json.dumps(row),flush=True);report("running","Weight continuation",**row)
        def on_save(self,args,state,control,**kw):
            report("running","Checkpoint saved",checkpoint_step=prior+state.global_step,global_step=prior+state.global_step,max_steps=prior+a.additional_steps,parameters=params)
    interval=min(100,a.additional_steps)
    args=TrainingArguments(output_dir=str(out),max_steps=a.additional_steps,per_device_train_batch_size=a.batch,per_device_eval_batch_size=2,gradient_accumulation_steps=a.accum,learning_rate=1e-4,warmup_steps=min(20,a.additional_steps//10),weight_decay=.1,fp16=True,logging_steps=10,save_steps=interval,eval_steps=interval,eval_strategy="steps",save_total_limit=2,report_to="none",seed=42)
    model.config.use_cache=False
    trainer=Trainer(model=model,args=args,train_dataset=train,eval_dataset=val,data_collator=collate,callbacks=[Progress()])
    try:
        trainer.train(resume_from_checkpoint=get_last_checkpoint(str(out)))
        result=trainer.evaluate()
        result["perplexity"]=math.exp(min(20,result["eval_loss"]))
        result.update(parameters=params,global_step=prior+trainer.state.global_step,max_steps=prior+a.additional_steps)
        final=out/"final"
        trainer.save_model(str(final));tok.save(str(final/"tokenizer.json"))
        next_manifest={**manifest,"checkpoint_path":str(final),"current_step":result["global_step"],"resume_type":"weights_only_new_optimizer","source_model":str(src),"evaluation_scope":"holdout of new corpus; prior training overlap not verified","eval_loss":result["eval_loss"],"perplexity":result["perplexity"]}
        (final/"manifest.json").write_text(json.dumps(next_manifest,indent=2))
        (out/"metrics.json").write_text(json.dumps(result,indent=2))
        report("succeeded","Weights and evaluation saved",**result)
        print("SAVED:",final,flush=True)
    except BaseException:
        report("failed","Training interrupted or failed; inspect notebook logs")
        raise

if __name__=="__main__":main()
