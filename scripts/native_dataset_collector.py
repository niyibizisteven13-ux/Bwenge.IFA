"""Resumable, source-tracked corpus collector and immutable IFA dataset snapshots."""
import argparse, hashlib, json, random, re, sqlite3, time, uuid
from pathlib import Path

LANGS=("en","fr","rw")
WIKI="wikimedia/wikipedia"
BOOKS="common-pile/project_gutenberg"
def clean(s):
    return re.sub(r"\n{3,}","\n\n",str(s).replace("\r\n","\n").replace("\x00","")).strip()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",required=True)
    p.add_argument("--wiki",type=int,default=5000,help="Target articles per language")
    p.add_argument("--books",type=int,default=0,help="Target English books")
    p.add_argument("--confirm-book-rights",action="store_true")
    p.add_argument("--vocab",type=int,default=8192)
    a=p.parse_args()
    if not 0<=a.wiki<=100000 or not 0<=a.books<=10000 or not 512<=a.vocab<=32768:
        p.error("Targets out of supported range")
    if a.books and not a.confirm_book_rights:
        p.error("Review public-domain status in your jurisdiction before enabling books")
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    root=Path(a.root);root.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(root/"vault.sqlite",timeout=30)
    db.execute("CREATE TABLE IF NOT EXISTS docs (hash TEXT PRIMARY KEY,lang TEXT,source TEXT,text TEXT,meta TEXT)")
    db.commit()
    def collect(source,lang,target,config=None):
        count=db.execute("SELECT count(*) FROM docs WHERE source=? AND lang=?",(source,lang)).fetchone()[0]
        if count>=target:return
        revision=HfApi().dataset_info(source).sha
        ds=load_dataset(source,config,split="train",streaming=True,revision=revision) if config else load_dataset(source,split="train",streaming=True,revision=revision)
        for row in ds:
            text=clean(row.get("text") or "")
            if len(text)<100:continue
            if source==BOOKS:
                metadata=row.get("metadata") or {}
                if not isinstance(metadata,dict):continue
                if str(metadata.get("language","")).lower()!="en" or str(metadata.get("license","")).strip().lower()!="public domain":continue
                license_name="Public Domain (source metadata; local review required)"
                title=metadata.get("title","")
                url=metadata.get("url","")
            else:
                license_name="CC BY-SA 3.0 (dataset card; article exceptions may apply)"
                title=row.get("title","");url=row.get("url","")
            if not url:continue
            digest=hashlib.sha256(text.encode()).hexdigest()
            meta={"dataset":source,"revision":revision,"config":config,"url":url,"title":title,"license":license_name,"language":lang,"sha256":digest,"source_id":row.get("id")}
            cur=db.execute("INSERT OR IGNORE INTO docs VALUES (?,?,?,?,?)",(digest,lang,source,text,json.dumps(meta,ensure_ascii=False,default=str)))
            if cur.rowcount:
                count+=1
                if count%10==0:db.commit()
                if count%100==0:print(source,lang,count,"/",target,flush=True)
            if count>=target:break
        db.commit()
        print(source,lang,"collected",count,"of",target,flush=True)
    for lang in LANGS:collect(WIKI,lang,a.wiki,"20231101."+lang)
    if a.books:collect(BOOKS,"en",a.books)
    snapshots=root/"snapshots";snapshots.mkdir(exist_ok=True)
    tag=time.strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:6]
    temp=snapshots/("."+tag);temp.mkdir()
    counts={};train_ids=[]
    for lang in LANGS:
        ids=[r[0] for r in db.execute("SELECT hash FROM docs WHERE lang=? ORDER BY hash",(lang,))]
        if len(ids)<2:raise ValueError(f"Not enough {lang} documents; vault is preserved")
        counts[lang]=len(ids)
        with (temp/f"{lang}.jsonl").open("w",encoding="utf-8") as f:
            for h in ids:
                text,meta=db.execute("SELECT text,meta FROM docs WHERE hash=?",(h,)).fetchone()
                f.write(json.dumps({**json.loads(meta),"text":text},ensure_ascii=False)+"\n")
        # Same document split as native_scale_pretrain.py; tokenizer never sees validation docs.
        random.Random(42).shuffle(ids)
        train_ids.extend(ids[max(1,len(ids)//20):])
    tokenizer=Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(vocab_size=a.vocab,min_frequency=2,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),special_tokens=["[PAD]","[UNK]","[BOS]","[EOS]","[USER]","[ASSISTANT]"])
    tokenizer.train_from_iterator((db.execute("SELECT text FROM docs WHERE hash=?",(h,)).fetchone()[0] for h in train_ids),trainer=trainer,length=len(train_ids))
    tokenizer.save(str(temp/"tokenizer.json"))
    stats={"counts":counts,"sources":[{"source":s,"language":l,"documents":n} for s,l,n in db.execute("SELECT source,lang,count(*) FROM docs GROUP BY source,lang")],"vocab":tokenizer.get_vocab_size(),"training_documents":len(train_ids),"validation_documents":sum(counts.values())-len(train_ids),"dedup":"exact SHA256","rights_note":"Source metadata is not a legal clearance; review source terms and local public-domain status before release."}
    (temp/"manifest.json").write_text(json.dumps(stats,indent=2))
    dest=snapshots/tag;temp.rename(dest)
    db.close()
    print("SNAPSHOT:",dest,flush=True)
    print(json.dumps(stats,indent=2),flush=True)
if __name__=="__main__":main()
