"""Import a private Studio dataset bundle into a new local training snapshot."""
import argparse, base64, hashlib, json, random, subprocess, uuid
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--bundle",required=True);p.add_argument("--out",required=True)
    p.add_argument("--kind",choices=["text","speech","vision"],required=True)
    a=p.parse_args();src=Path(a.bundle);out=Path(a.out)
    if src.stat().st_size>32*1024*1024:raise ValueError("Bundle exceeds 32 MiB")
    b=json.loads(src.read_text(encoding="utf-8"))
    rows=b.get("samples")
    if b.get("kind")!=a.kind or not isinstance(rows,list) or not 1<=len(rows)<=1000:raise ValueError("Invalid bundle")
    if out.exists():raise ValueError("Choose an unused dataset directory")
    out.mkdir(parents=True);seen=set();items=[]
    if a.kind=="text":
        from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
        for row in rows:
            t=row["text"].strip()
            if row.get("consent") is not True or len(t)<80 or len(t)>200000:raise ValueError("Text requires rights confirmation and 80–200000 characters")
            h=hashlib.sha256(t.encode()).hexdigest()
            if h not in seen:seen.add(h);items.append({"text":t,"language":"rw","sha256":h,"source":"authorized studio upload"})
        if len(items)<20:raise ValueError("At least 20 distinct documents required")
        (out/"rw.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in items),encoding="utf-8")
        ids=list(range(len(items)));random.Random(42).shuffle(ids)
        tok=Tokenizer(models.BPE(unk_token="[UNK]"));tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False);tok.decoder=decoders.ByteLevel()
        tok.train_from_iterator((items[i]["text"] for i in ids[max(1,len(ids)//20):]),trainer=trainers.BpeTrainer(vocab_size=8192,min_frequency=2,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),special_tokens=["[PAD]","[UNK]","[BOS]","[EOS]","[USER]","[ASSISTANT]"]))
        tok.save(str(out/"tokenizer.json"))
    else:
        folder=out/("audio" if a.kind=="speech" else "images");folder.mkdir()
        for row in rows:
            if row.get("consent") is not True:raise ValueError("Permission is required")
            raw=base64.b64decode(row["data"],validate=True)
            if not raw or len(raw)>8*1024*1024:raise ValueError("Invalid media size")
            h=hashlib.sha256(raw).hexdigest()
            if h in seen:continue
            seen.add(h);name=uuid.uuid4().hex
            if a.kind=="speech":
                import soundfile as sf
                import re
                text=row["text"].strip();speaker=row["speaker"]
                if not text or len(text)>500 or not re.fullmatch(r"[A-Za-z0-9_-]{3,40}",speaker):raise ValueError("Invalid transcript or anonymous speaker code")
                tmp=out/(name+".input");tmp.write_bytes(raw)
                dest=folder/(name+".wav")
                try:subprocess.run(["ffmpeg","-nostdin","-v","error","-i",str(tmp),"-t","26","-ac","1","-ar","16000",str(dest)],check=True,timeout=30)
                finally:tmp.unlink(missing_ok=True)
                duration=sf.info(dest).duration
                if not .5<=duration<=25:raise ValueError("Audio must be .5–25 seconds")
                entry={"audio":str(dest.relative_to(out)),"text":text,"speaker":speaker,"consent":True,"language":row.get("language","rw")}
                if entry["language"] not in ("rw","en","fr"):raise ValueError("Unsupported language")
                if row.get("tts_consent") is True:
                    if row.get("voice_id") not in ("mugisha","gasaro"):raise ValueError("Select a designated voice")
                    entry.update(tts_consent=True,voice_id=row["voice_id"])
                items.append(entry)
            else:
                from PIL import Image, ImageOps
                import io
                Image.MAX_IMAGE_PIXELS=16000000
                label=row["label"].strip()
                if not 1<=len(label)<=80:raise ValueError("Invalid image label")
                dest=folder/(name+".png")
                with Image.open(io.BytesIO(raw)) as im:
                    if im.width*im.height>16000000:raise ValueError("Image too large")
                    im=ImageOps.exif_transpose(im).convert("RGB");im.thumbnail((512,512));im.save(dest)
                items.append({"image":str(dest.relative_to(out)),"label":label,"consent":True})
        (out/"manifest.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in items),encoding="utf-8")
    print("Imported",len(items),"unique samples to",out,flush=True)
if __name__=="__main__":main()
