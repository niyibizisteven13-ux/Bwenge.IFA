"""Versioned, atomic epoch recovery for native IFA training."""
import hashlib,json,os,random
from pathlib import Path
import torch

def dataset_fingerprint(root, rows, media_key):
    root=Path(root).resolve()
    h=hashlib.sha256()
    for row in rows:
        path=(root/row[media_key]).resolve()
        if not path.is_relative_to(root) or not path.is_file():raise ValueError("Unsafe or missing dataset media")
        h.update(json.dumps(row,sort_keys=True,ensure_ascii=False).encode()+b"\n")
        with path.open("rb") as f:
            h.update(hashlib.file_digest(f,"sha256").digest())
    return h.hexdigest()

def atomic_save(value,path):
    path=Path(path);tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("wb") as f:
        torch.save(value,f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def atomic_json(value,path):
    path=Path(path);tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",encoding="utf-8") as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def recover(out, model, optimizer, signature, warm_start=None):
    out=Path(out);last=out/"last.pt"
    if last.exists():
        if warm_start:raise ValueError("Cannot warm start an existing run")
        state=torch.load(last,map_location="cpu",weights_only=True)
        if state["signature"]!=signature:raise ValueError("Run data or architecture changed; choose a new run")
        model.load_state_dict(state["model"]);optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available() and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        random.setstate(state["python_rng"])
        return state["epoch"]+1,state["best"],state["history"]
    if (out/"best.pt").exists() or (out/"metrics.json").exists():
        raise ValueError("Legacy run has no resumable last checkpoint. Warm start into a new directory.")
    if warm_start:
        state=torch.load(warm_start,map_location="cpu",weights_only=True)
        # Never silently remap class/character/voice identities.
        for key in ("labels","vocab","voices","architecture","speakers"):
            if key in signature and state.get(key)!=signature[key]:
                raise ValueError("Warm-start identity or architecture mismatch: "+key)
        model.load_state_dict(state["model"])
    return 1,None,[]

def save_epoch(out,model,optimizer,signature,epoch,best,history,metadata,improved):
    out=Path(out)
    payload={"model":model.state_dict(),"optimizer":optimizer.state_dict(),"signature":signature,
             "epoch":epoch,"best":best,"history":history,"torch_rng":torch.get_rng_state(),
             "cuda_rng":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
             "python_rng":random.getstate(),**metadata}
    if improved:atomic_save(payload,out/"best.pt")
    atomic_save(payload,out/"last.pt")
    atomic_json(history,out/"metrics.json")
