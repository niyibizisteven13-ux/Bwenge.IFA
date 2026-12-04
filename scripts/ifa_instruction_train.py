"""Supervised instruction tuning of native GPT2 weights; assistant-only loss.
Optional learned image prefix for VQA, with frozen native text model and a trained vision adapter.
"""
import argparse,hashlib,json,random,math
from pathlib import Path
import torch
from torch import nn
from ifa_checkpoint import atomic_json, dataset_fingerprint, recover, save_epoch
from ifa_hf_import import clean,key

def load_text(path,device):
    from transformers import GPT2LMHeadModel
    from tokenizers import Tokenizer
    p=Path(path)
    tok=Tokenizer.from_file(str(p/"tokenizer.json"))
    model=GPT2LMHeadModel.from_pretrained(str(p),local_files_only=True,use_safetensors=True).to(device)
    if tok.get_vocab_size()!=model.config.vocab_size:raise ValueError("Tokenizer mismatch")
    return tok,model
def encode_pair(tok,q,a,limit,eos):
    prompt=tok.encode("User: "+q+"\nAssistant: ").ids
    answer=tok.encode(a).ids+[eos]
    if len(answer)>=limit:raise ValueError("Answer too long")
    prompt=prompt[-(limit-len(answer)):]
    if not prompt:raise ValueError("Empty prompt")
    return prompt+answer,[-100]*len(prompt)+answer

class ImagePrefix(nn.Module):
    def __init__(self,width,tokens=4):
        super().__init__()
        self.tokens=tokens;self.width=width
        self.encoder=nn.Sequential(nn.Conv2d(3,32,5,stride=2,padding=2),nn.GELU(),nn.Conv2d(32,64,3,stride=2,padding=1),nn.GELU(),nn.Conv2d(64,128,3,stride=2,padding=1),nn.GELU(),nn.AdaptiveAvgPool2d((2,2)),nn.Flatten(),nn.Linear(512,width*tokens))
        self.norm=nn.LayerNorm(width)
    def forward(self,x):return self.norm(self.encoder(x).reshape(-1,self.tokens,self.width))

def image_tensor(path):
    from PIL import Image,ImageOps
    import numpy as np
    with Image.open(path) as im:
        if im.width*im.height>16000000:raise ValueError("Image too large")
        im=ImageOps.exif_transpose(im).convert("RGB").resize((96,96))
        return torch.from_numpy(np.asarray(im,dtype=np.float32)/255).permute(2,0,1)

def split(rows,vision=False):
    # All same image or normalized question is held in one partition.
    groups={}
    for r in rows:
        group=r["sha256"] if vision else (r.get("group") or key(r["question"]))
        groups.setdefault(group,[]).append(r)
    keys=sorted(groups);random.Random(42).shuffle(keys)
    if len(keys)<10:raise ValueError("At least ten distinct groups required")
    n=max(1,len(keys)//5)
    return [r for k in keys[n:] for r in groups[k]],[r for k in keys[:n] for r in groups[k]]

def model_digest(path):
    p=Path(path);h=hashlib.sha256()
    for f in sorted(p.iterdir()):
        if f.name in ("config.json","tokenizer.json","model.safetensors.index.json") or f.suffix==".safetensors":
            with f.open("rb") as stream:h.update(f.name.encode()+hashlib.file_digest(stream,"sha256").digest())
    return h.hexdigest()

def train(source,root,out,epochs,vision=False,lr=1e-4):
    root=Path(root).resolve();out=Path(out).resolve();source=Path(source).resolve()
    if out==source or source in out.parents or out in source.parents:raise ValueError("Preserve original checkpoint")
    rows=[json.loads(l) for l in (root/"manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows=[r for r in rows if r.get("consent") is True]
    if any(r.get("language") not in ("rw","en","fr") for r in rows):raise ValueError("Invalid language")
    tr,va=split(rows,vision)
    torch.manual_seed(42);device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok,model=load_text(source,device);eos=model.config.eos_token_id
    if eos is None:raise ValueError("EOS required")
    if vision:
        model.requires_grad_(False);model.eval()
        trained=ImagePrefix(model.config.n_embd).to(device)
    else:trained=model
    opt=torch.optim.AdamW(trained.parameters(),lr=lr)
    fingerprint=dataset_fingerprint(root,tr+va,"image") if vision else hashlib.sha256(json.dumps(tr+va,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    sig={"kind":"vqa" if vision else "instruction","source":model_digest(source),"dataset":fingerprint,"lr":lr}
    out.mkdir(parents=True,exist_ok=True)
    start,best,history=recover(out,trained,opt,sig);best=float("inf") if best is None else best
    limit=min(512,model.config.n_positions-(4 if vision else 0))
    def loss(r):
        ids,labels=encode_pair(tok,clean(r["question"]),clean(r["answer"]),limit,eos)
        x=torch.tensor([ids],device=device);y=torch.tensor([labels],device=device)
        if not vision:return model(input_ids=x,labels=y,use_cache=False).loss
        path=(root/r["image"]).resolve()
        if not path.is_relative_to(root):raise ValueError("Unsafe image path")
        prefix=trained(image_tensor(path)[None].to(device))
        emb=torch.cat([prefix,model.transformer.wte(x)],dim=1)
        y=torch.cat([torch.full((1,4),-100,device=device),y],dim=1)
        return model(inputs_embeds=emb,labels=y,use_cache=False).loss
    for e in range(start,epochs+1):
        trained.train();total=0;order=tr.copy();random.Random(e).shuffle(order)
        for r in order:
            opt.zero_grad();value=loss(r)
            if not torch.isfinite(value):raise ValueError("Nonfinite training loss")
            value.backward();nn.utils.clip_grad_norm_(trained.parameters(),1);opt.step();total+=value.item()
        trained.eval()
        with torch.no_grad():valid=sum(loss(r).item() for r in va)/len(va)
        row={"epoch":e,"train_loss":total/len(tr),"eval_loss":valid,"tested":len(va)};history.append(row)
        improved=valid<best;best=min(best,valid)
        save_epoch(out,trained,opt,sig,e,best,history,{"source_sha256":sig["source"],"width":model.config.n_embd},improved)
        print(json.dumps(row),flush=True)
    if not vision:
        state=torch.load(out/"best.pt",map_location="cpu",weights_only=True)
        model.load_state_dict(state["model"]);model.save_pretrained(out/"final",safe_serialization=True);tok.save(str(out/"final"/"tokenizer.json"))
        atomic_json({"parameter_count":sum(p.numel() for p in model.parameters()),"current_step":len(tr)*state["epoch"],"training_kind":"instruction","source_sha256":sig["source"]},out/"final"/"manifest.json")
def main():
    p=argparse.ArgumentParser();p.add_argument("--model",required=True);p.add_argument("--root",required=True);p.add_argument("--out",required=True);p.add_argument("--epochs",type=int,default=3);p.add_argument("--vision",action="store_true");a=p.parse_args()
    if not 1<=a.epochs<=50:p.error("Epochs 1–50")
    train(a.model,a.root,a.out,a.epochs,a.vision)
if __name__=="__main__":main()
