"""Import a version-pinned, rights-reviewed Kaggle folder classification dataset."""
import argparse, hashlib, json, random, re, shutil, unicodedata
from pathlib import Path
from PIL import Image, ImageOps
import kagglehub

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();cfg=json.loads(Path(a.manifest).read_text());out=Path(a.out)
    handle=cfg["dataset"];classes=cfg["classes"];cap=cfg.get("max_per_class",500)
    if cfg.get("kind")!="kaggle-vision" or cfg.get("rights_confirmed") is not True or not isinstance(cfg.get("license_note"),str) or not cfg["license_note"].strip():raise ValueError("Review dataset rights")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+/versions/[1-9][0-9]*",handle):raise ValueError("Use a version-pinned Kaggle dataset handle")
    if not isinstance(classes,dict) or not 2<=len(classes)<=50 or type(cap) is not int or not 5<=cap<=2000 or cap*len(classes)>20000:raise ValueError("Invalid class/sample limits")
    root=Path(kagglehub.dataset_download(handle)).resolve()
    if out.exists():raise ValueError("Choose a new output directory")
    out.parent.mkdir(parents=True,exist_ok=True)
    temp=out.with_name(out.name+".partial")
    if temp.exists():raise ValueError("Incomplete import exists; inspect it before retry")
    temp.mkdir();(temp/"images").mkdir()
    seen={};items=[];counts={};Image.MAX_IMAGE_PIXELS=16000000
    try:
        for folder,label in classes.items():
            label=unicodedata.normalize("NFC",label).strip()
            path=(root/folder).resolve()
            if not path.is_relative_to(root) or not path.is_dir() or not 1<=len(label)<=80:raise ValueError("Invalid class folder or label: "+folder)
            candidates=sorted(f for f in path.rglob("*") if f.is_file() and f.suffix.lower() in {".jpg",".jpeg",".png",".webp",".bmp"} and f.resolve().is_relative_to(root))
            random.Random(42).shuffle(candidates);count=0
            for f in candidates:
                if count>=cap:break
                if f.stat().st_size>32*1024*1024:continue
                try:
                    with Image.open(f) as im:
                        if im.width*im.height>16000000:continue
                        im=ImageOps.exif_transpose(im).convert("RGB");im.thumbnail((512,512))
                        digest=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
                        if digest in seen:
                            if seen[digest]!=label:raise RuntimeError("Conflicting duplicate labels")
                            continue
                        name="images/"+digest+".jpg";im.save(temp/name,quality=90)
                except (OSError,Image.DecompressionBombError):continue
                seen[digest]=label;count+=1
                items.append({"image":name,"label":label,"consent":True,"source":handle,"source_path":str(f.relative_to(root)),"sha256_pixels":digest})
            counts[label]=counts.get(label,0)+count
            print("Imported",label,count,flush=True)
        if len(counts)<2 or min(counts.values())<5:raise ValueError("Need five distinct images per class")
        (temp/"manifest.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in items),encoding="utf-8")
        (temp/"provenance.json").write_text(json.dumps({"manifest":cfg,"counts":counts},ensure_ascii=False,indent=2),encoding="utf-8")
        temp.rename(out)
    except BaseException:
        shutil.rmtree(temp,ignore_errors=True);raise
if __name__=="__main__":main()
