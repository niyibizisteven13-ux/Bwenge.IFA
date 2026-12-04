"""Merge rights-reviewed text snapshots; train a shared tokenizer on train documents only."""
import argparse,json,random,hashlib
from pathlib import Path
from ifa_hf_import import clean,key

def prepare(inputs,out):
    from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers
    out=Path(out)
    if out.exists():raise ValueError("Choose a new text snapshot")
    rows={};seen=set();train=[]
    source_manifests = []
    for source in inputs:
        source = Path(source)
        provenance = source / "provenance.json"
        files = {}
        for lang in ("en", "fr", "rw"):
            path = source / (lang + ".jsonl")
            if path.is_file():
                with path.open("rb") as stream:
                    files[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        if files:
            source_manifests.append({
                "files": files,
                "provenance": json.loads(provenance.read_text(encoding="utf-8")) if provenance.is_file() else None,
            })
    for lang in ("en","fr","rw"):
        values=[]
        for source in inputs:
            p=Path(source)/(lang+".jsonl")
            if not p.exists():continue
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():continue
                row=json.loads(line)
                if row.get("consent") is not True:raise ValueError("Source permission missing")
                text=clean(row["text"]);h=key(text)
                if 80<=len(text)<=200000 and h not in seen:
                    seen.add(h);values.append({"text":text,"language":lang,"sha256":h,"consent":True})
        if not values:continue
        if len(values)<20:raise ValueError("Need at least 20 documents per language")
        rows[lang]=values
        ordered=values.copy();random.Random(42).shuffle(ordered)
        train.extend(v["text"] for v in ordered[max(1,len(values)//20):])
    if not train:raise ValueError("No valid corpus")
    out.mkdir(parents=True)
    tok=Tokenizer(models.BPE(unk_token="[UNK]"));tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False);tok.decoder=decoders.ByteLevel()
    tok.train_from_iterator(train,trainers.BpeTrainer(vocab_size=16000,min_frequency=2,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),special_tokens=["[PAD]","[UNK]","[BOS]","[EOS]","[USER]","[ASSISTANT]"]))
    for lang,values in rows.items():
        (out/(lang+".jsonl")).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in values),encoding="utf-8")
    tok.save(str(out/"tokenizer.json"))
    (out/"provenance.json").write_text(json.dumps({"languages":{k:len(v) for k,v in rows.items()},"tokenizer_fit":"training documents only; native pretrain uses deterministic seed 42 split","vocab":tok.get_vocab_size(),"sources":source_manifests},indent=2),encoding="utf-8")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--input",action="append",required=True);p.add_argument("--out",required=True);a=p.parse_args();prepare(a.input,a.out)
