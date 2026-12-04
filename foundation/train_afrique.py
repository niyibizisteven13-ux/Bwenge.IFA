"""Experimental text-only QLoRA for the exact Afrique foundation. GPU only."""
import argparse, hashlib, json, math, os, re
from pathlib import Path
from common import approved_rows, normalized

BASE="McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1"
SYSTEM="You are IFA (Intelligence For Africa), developed by Bwenge, adapted from AfriqueQwen3.5. Uri IFA, umufasha wa Bwenge. Answer in the user's language, especially natural Kinyarwanda. Never invent facts or sources. If uncertain, say so."

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def atomic(p,v):
    p=Path(p); tmp=p.with_suffix(".tmp"); tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(p)

def main():
    p=argparse.ArgumentParser()
    for k in ("train","eval","out"):p.add_argument("--"+k,required=True)
    p.add_argument("--steps",type=int,default=50)
    a=p.parse_args()
    if not 1<=a.steps<=1000:p.error("steps must be 1–1000")
    train,test=approved_rows(a.train),approved_rows(a.eval)
    if {normalized(r["question"]) for r in train}&{normalized(r["question"]) for r in test}:raise ValueError("Question overlap")
    if sum(r["language"]=="rw" for r in train)<10 or sum(r["language"]=="rw" for r in test)<5:raise ValueError("Pilot needs at least 10 reviewed Kinyarwanda train and 5 held-out examples")
    import torch
    from datasets import Dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer, AutoModelForImageTextToText, BitsAndBytesConfig, Trainer, TrainingArguments, TrainerCallback
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    assert torch.cuda.is_available(), "Select a GPU runtime"
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    manifest_path=out/"run_manifest.json"
    revision=json.loads(manifest_path.read_text())["revision"] if manifest_path.exists() else HfApi().model_info(BASE).sha
    manifest={"base":BASE,"revision":revision,"train_sha256":digest(a.train),"eval_sha256":digest(a.eval),"steps":a.steps}
    if manifest_path.exists() and json.loads(manifest_path.read_text())!=manifest:raise ValueError("Use a new run for changed data/configuration")
    atomic(manifest_path,manifest)
    status={"state":"loading","base":BASE,"revision":revision,"step":0,"total":a.steps,"history":[]}
    atomic(out/"status.json",status)
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok=AutoTokenizer.from_pretrained(BASE,revision=revision,trust_remote_code=False)
    tok.pad_token=tok.pad_token or tok.eos_token
    model=AutoModelForImageTextToText.from_pretrained(BASE,revision=revision,trust_remote_code=False,device_map={"":0},torch_dtype=dtype,quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype))
    model.config.use_cache=False
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False})
    targets=[n for n,m in model.named_modules() if "language_model" in n and n.rsplit(".",1)[-1] in {"q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"}]
    if not targets:raise RuntimeError("Language tower modules not found; refusing to train vision weights")
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,bias="none",task_type="CAUSAL_LM",target_modules=targets))
    model.peft_config["default"].revision=revision
    def encode(row):
        prompt=[{"role":"system","content":SYSTEM},{"role":"user","content":row["question"]}]
        full=prompt+[{"role":"assistant","content":row["answer"]}]
        # Mask the prompt; reject templates that do not have a matching prefix.
        start=tok.apply_chat_template(prompt,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        text=tok.apply_chat_template(full,tokenize=False,add_generation_prompt=False,enable_thinking=False)
        ids=tok(text,add_special_tokens=False)["input_ids"];prefix=tok(start,add_special_tokens=False)["input_ids"]
        if ids[:len(prefix)]!=prefix:
            # Some Qwen templates insert empty thinking markers only for generation.
            # Align using the longest common token prefix, but never train a user/system token.
            i=0
            while i<min(len(ids),len(prefix)) and ids[i]==prefix[i]:i+=1
            plain=tok(tok.apply_chat_template(prompt,tokenize=False,add_generation_prompt=False,enable_thinking=False),add_special_tokens=False)["input_ids"]
            if i<len(plain):raise ValueError("Chat-template prefix mismatch")
            prefix=ids[:i]
        if len(ids)>768 or len(ids)<=len(prefix):raise ValueError("Invalid length; shorten reviewed example")
        return {"input_ids":ids,"attention_mask":[1]*len(ids),"labels":[-100]*len(prefix)+ids[len(prefix):]}
    def dataset(rows):return Dataset.from_list([encode(r) for r in rows])
    def collate(rows):
        n=max(len(r["input_ids"]) for r in rows)
        return {k:torch.tensor([r[k]+[(-100 if k=="labels" else 0 if k=="attention_mask" else tok.pad_token_id)]*(n-len(r[k])) for r in rows]) for k in ("input_ids","attention_mask","labels")}
    class Report(TrainerCallback):
        def on_log(self,args,state,control,logs=None,**kw):
            status["step"]=state.global_step;status["history"].append({k:float(v) for k,v in (logs or {}).items() if isinstance(v,(int,float)) and math.isfinite(v)})
            status["history"]=status["history"][-200:];atomic(out/"status.json",status)
        def on_save(self,args,state,control,**kw):
            status["checkpoint_step"]=state.global_step;atomic(out/"status.json",status)
    args=TrainingArguments(output_dir=str(out/"checkpoints"),max_steps=a.steps,per_device_train_batch_size=1,per_device_eval_batch_size=1,gradient_accumulation_steps=4,gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False},learning_rate=8e-5,fp16=dtype==torch.float16,bf16=dtype==torch.bfloat16,optim="paged_adamw_8bit",logging_steps=1,save_steps=10,save_total_limit=2,report_to=[],remove_unused_columns=False,seed=42)
    trainer=Trainer(model=model,args=args,train_dataset=dataset(train),eval_dataset=dataset(test),data_collator=collate)
    def losses():
        result={}
        for lang in sorted({r["language"] for r in test}):
            v=trainer.evaluate(eval_dataset=dataset([r for r in test if r["language"]==lang]))["eval_loss"]
            if not math.isfinite(v):raise RuntimeError("Non-finite loss")
            result[lang]=v
        return result
    try:
        with model.disable_adapter():status["base_loss"]=losses()
        status["state"]="training";atomic(out/"status.json",status)
        trainer.add_callback(Report())
        ck=sorted((out/"checkpoints").glob("checkpoint-*"),key=lambda p:int(p.name.split("-")[-1]))
        complete=[p for p in ck if all((p/n).is_file() for n in ("adapter_model.safetensors","trainer_state.json","optimizer.pt","scheduler.pt","rng_state.pth"))]
        if ck and not complete:raise RuntimeError("No complete checkpoint; inspect before retrying")
        trainer.train(resume_from_checkpoint=str(complete[-1]) if complete else None)
        status["adapter_loss"]=losses();status["step"]=trainer.state.global_step
        model.save_pretrained(out/"adapter",safe_serialization=True);tok.save_pretrained(out/"adapter")
        (out/"adapter"/"README.md").write_text("IFA experimental adapter. Base: "+BASE+" at "+revision+". Attribution: McGill NLP / AfriqueLLM, CC BY 4.0. Changes: Kinyarwanda instruction tuning. Review before release.")
        status["state"]="awaiting_review";atomic(out/"status.json",status)
    except BaseException:
        status["state"]="failed";atomic(out/"status.json",status);raise

if __name__=="__main__":main()
