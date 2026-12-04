"""Execute a Studio test request against trusted local checkpoints. No remote providers."""
import argparse,base64,hashlib,json,tempfile,uuid
from pathlib import Path
from studio_playground import evaluate,score

def run(request,root):
    root=Path(root).resolve()
    if request.get("schema")!=1:raise ValueError("Unsupported test schema")
    mode=request["mode"]
    if mode not in ("Text","Speech recognition","Image classification","Voice synthesis"):raise ValueError("Unknown test mode")
    if str(uuid.UUID(request["id"]))!=request["id"]:raise ValueError("Invalid request ID")
    question=str(request.get("question",""));expected=str(request.get("expected",""))
    if len(question)>4000 or len(expected)>4000:raise ValueError("Text too long")
    def trusted(value):
        p=Path(value).resolve()
        if not p.is_relative_to(root) or not p.exists():raise ValueError("Checkpoint must exist within authorized Drive root")
        return p
    results=[]
    with tempfile.TemporaryDirectory() as d:
        media=None
        if mode in ("Speech recognition","Image classification"):
            raw=base64.b64decode(request.get("media",""),validate=True)
            if not 0<len(raw)<=8*1024*1024:raise ValueError("Invalid test media size")
            media=Path(d)/("input.audio" if mode=="Speech recognition" else "input.image")
            media.write_bytes(raw)
        for role in ("baseline","candidate"):
            value=request.get(role,"")
            if not value:continue
            try:
                p=trusted(value)
                # Report fingerprint for the exact tested weights, not a directory name alone.
                w=p
                if p.is_dir():
                    model=p/"final" if (p/"final"/"config.json").exists() else p
                    w=model/"model.safetensors"
                if not w.is_file():raise ValueError("Expected a single local weight file; sharded weights not supported in this test export.")
                with w.open("rb") as f: digest=hashlib.file_digest(f,"sha256").hexdigest()
                r,sound=evaluate(mode,p,question,str(media) if mode=="Speech recognition" else None,str(media) if mode=="Image classification" else None,request.get("voice","mugisha"))
                r.update(role=role,status="ok",weight_sha256=digest,score=score(mode,r["answer"],expected))
                if sound is not None:
                    import soundfile as sf
                    import io
                    buf=io.BytesIO();sf.write(buf,sound[1],sound[0],format="WAV")
                    r["audio_wav"]=base64.b64encode(buf.getvalue()).decode()
                results.append(r)
            except Exception as e:results.append({"role":role,"status":"error","error":str(e)[:500]})
    return {"schema":1,"id":request["id"],"mode":mode,"results":results,"source":"local_checkpoint_test","verified_by_server":False}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--request",required=True);p.add_argument("--root",required=True);p.add_argument("--out",required=True)
    a=p.parse_args()
    src=Path(a.request)
    if src.stat().st_size>12*1024*1024:raise ValueError("Request too large")
    result=run(json.loads(src.read_text()),a.root)
    Path(a.out).write_text(json.dumps(result,ensure_ascii=False,indent=2))
