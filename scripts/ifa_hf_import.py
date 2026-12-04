"""Rights-reviewed, pinned public Hugging Face dataset importer.
Streams a bounded sample; never executes remote dataset scripts.
Produces immutable local snapshots for native training and independent evaluation.
"""
import argparse,hashlib,io,json,re,shutil,subprocess,tempfile,unicodedata
from pathlib import Path

LANGS={"rw","en","fr"}
KINDS={"text","instruction","speech","vision","vqa"}
def clean(value):
    if not isinstance(value,str):raise ValueError("Expected text")
    s=" ".join(unicodedata.normalize("NFC",value).split())
    if any(unicodedata.category(c)=="Cc" for c in s):raise ValueError("Control characters")
    return s
def digest(data):return hashlib.sha256(data).hexdigest()
def key(text):return digest(clean(text).casefold().encode())
def config(value):
    if value.get("rights_confirmed") is not True or not str(value.get("license_note","")).strip():raise ValueError("Review and document training rights")
    if value.get("kind") not in KINDS or value.get("language") not in LANGS:raise ValueError("Invalid modality or language")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+",value.get("dataset","")) or not re.fullmatch(r"[a-f0-9]{40}",value.get("revision","")):raise ValueError("Pin dataset to an exact Hugging Face commit")
    n=value.get("max_rows",1000)
    if type(n) is not int or not 1<=n<=100000:raise ValueError("Invalid row cap")
    columns=value.get("columns")
    required={"text":["text"],"instruction":["question","answer"],"speech":["audio","text","speaker"],"vision":["image","label"],"vqa":["image","question","answer"]}[value["kind"]]
    if not isinstance(columns,dict) or any(not isinstance(columns.get(k),str) or not columns[k] for k in required):raise ValueError("Missing source column mapping")
    return value
def get(row,cfg,k):return row[cfg["columns"][k]]
def raw_media(value,limit):
    if not isinstance(value,dict):raise ValueError("Expected undecoded HF media")
    data=value.get("bytes")
    if data is None:
        path=value.get("path")
        if not isinstance(path,str) or not Path(path).is_file():raise ValueError("Media bytes unavailable")
        if Path(path).stat().st_size>limit:raise ValueError("Media too large")
        data=Path(path).read_bytes()
    if not isinstance(data,bytes) or not 0<len(data)<=limit:raise ValueError("Invalid media bytes")
    return data
def convert(row,cfg,out):
    k=cfg["kind"];r={"language":cfg["language"],"consent":True}
    if k=="text":
        t=clean(get(row,cfg,"text"))
        if not 80<=len(t)<=200000:raise ValueError("Document length")
        r.update(text=t,sha256=key(t))
    elif k=="instruction":
        q=clean(get(row,cfg,"question"));a=clean(get(row,cfg,"answer"))
        if not 1<=len(q)<=4000 or not 1<=len(a)<=8000:raise ValueError("Instruction length")
        r.update(question=q,answer=a,sha256=key(q))
    elif k=="speech":
        import soundfile as sf
        import numpy as np
        t=clean(get(row,cfg,"text"));speaker=str(get(row,cfg,"speaker")).strip()
        if not 1<=len(t)<=500 or not speaker:raise ValueError("Transcript or speaker")
        data=raw_media(get(row,cfg,"audio"),16*1024*1024)
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"audio.input";f.write_bytes(data);wav=Path(d)/"audio.wav"
            subprocess.run(["ffmpeg","-nostdin","-v","error","-i",str(f),"-t","26","-ac","1","-ar","16000",str(wav)],check=True,timeout=30,capture_output=True)
            x,sr=sf.read(wav,dtype="int16")
            if sr!=16000 or x.ndim!=1 or not .5<=len(x)/sr<=25 or np.max(np.abs(x.astype("int32")))<100:raise ValueError("Audio quality")
            h=digest(x.tobytes());name="audio/"+h+".wav";shutil.copyfile(wav,out/name)
        r.update(audio=name,text=t,speaker="hf-"+digest((cfg["dataset"]+":"+speaker).encode())[:20],sha256=h)
        # Public ASR permission does not imply voice synthesis consent.
    else:
        from PIL import Image,ImageOps
        Image.MAX_IMAGE_PIXELS=16000000
        data=raw_media(get(row,cfg,"image"),16*1024*1024)
        with Image.open(io.BytesIO(data)) as im:
            if im.width*im.height>16000000 or min(im.size)<32:raise ValueError("Image dimensions")
            im=ImageOps.exif_transpose(im).convert("RGB");im.thumbnail((512,512))
            h=digest(str(im.size).encode()+im.tobytes());name="images/"+h+".png";im.save(out/name)
        if k=="vision":
            label=clean(str(get(row,cfg,"label")))
            label=cfg.get("label_map",{}).get(label,label)
            if not isinstance(label,str) or not 1<=len(label)<=80:raise ValueError("Invalid label")
            r.update(image=name,label=label,sha256=h)
        else:
            q=clean(get(row,cfg,"question"));a=clean(get(row,cfg,"answer"))
            if not 1<=len(q)<=4000 or not 1<=len(a)<=8000:raise ValueError("VQA length")
            r.update(image=name,question=q,answer=a,sha256=h,image_question_sha256=digest((h+key(q)).encode()))
    return r
def import_rows(cfg,rows,out):
    cfg=config(cfg);out=Path(out)
    if out.exists():raise ValueError("Choose a new immutable snapshot")
    out.parent.mkdir(parents=True,exist_ok=True);temp=out.with_name(out.name+".partial")
    temp.mkdir();(temp/"audio").mkdir();(temp/"images").mkdir()
    seen={};accepted=[];rejected=duplicates=conflicts=0
    try:
        for i,row in enumerate(rows):
            if i>=cfg.get("max_rows",1000):break
            try:r=convert(row,cfg,temp)
            except (ValueError,KeyError,OSError,subprocess.SubprocessError):rejected+=1;continue
            ident=r.get("image_question_sha256",r["sha256"])
            if ident in seen:
                if any((key(r[x]) if isinstance(r.get(x),str) and x in ("text","answer") else r.get(x))!=(key(seen[ident][x]) if isinstance(seen[ident].get(x),str) and x in ("text","answer") else seen[ident].get(x)) for x in ("answer","label","text","speaker")):conflicts+=1
                else:duplicates+=1
                continue
            seen[ident]=r;accepted.append(r)
        if conflicts:raise ValueError("Conflicting labels/transcripts found; inspect source before training")
        if not accepted:raise ValueError("No valid samples")
        accepted.sort(key=lambda r:r.get("image_question_sha256",r["sha256"]))
        k=cfg["kind"];dest=temp/(cfg["language"]+".jsonl" if k=="text" else "manifest.jsonl")
        dest.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in accepted),encoding="utf-8")
        # Remove rejected/orphan media.
        used={r.get("audio",r.get("image")) for r in accepted}
        for folder in ("audio","images"):
            for p in (temp/folder).iterdir():
                if str(p.relative_to(temp)) not in used:p.unlink()
        quality={"accepted":len(accepted),"rejected":rejected,"duplicates":duplicates,"conflicts":conflicts,"manifest_sha256":digest(dest.read_bytes()),"source":cfg,"dedup":"normalized text or decoded media exact hash; near duplicates not measured"}
        (temp/"provenance.json").write_text(json.dumps(quality,ensure_ascii=False,indent=2))
        temp.rename(out);return quality
    except BaseException:
        shutil.rmtree(temp,ignore_errors=True);raise
def main():
    p=argparse.ArgumentParser();p.add_argument("--manifest",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    cfg=config(json.loads(Path(a.manifest).read_text()))
    from datasets import load_dataset,Audio,Image
    ds=load_dataset(cfg["dataset"],cfg.get("config"),split=cfg.get("split","train"),revision=cfg["revision"],streaming=True)
    for k,typ in (("audio",Audio),("image",Image)):
        if k in cfg["columns"]:ds=ds.cast_column(cfg["columns"][k],typ(decode=False))
    print(json.dumps(import_rows(cfg,ds,a.out),ensure_ascii=False),flush=True)
if __name__=="__main__":main()
