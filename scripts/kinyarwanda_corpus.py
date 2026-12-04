"""Create a Kinyarwanda-only corpus snapshot and train its own BPE vocabulary."""
import argparse, hashlib, json, random, re, unicodedata, uuid
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import HfApi
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",required=True)
    p.add_argument("--wiki",type=int,default=5000)
    p.add_argument("--mbaza",type=int,default=0)
    p.add_argument("--review-mbaza-rights",action="store_true")
    p.add_argument("--vocab",type=int,default=8192)
    a=p.parse_args()
    if min(a.wiki,a.mbaza)<0 or not 512<=a.vocab<=32768:
        p.error("Invalid collection targets")
    if a.mbaza and not a.review_mbaza_rights:
        p.error("Review Mbaza dataset card and underlying text rights before enabling")
    root=Path(a.root);root.mkdir(parents=True,exist_ok=True)
    temp=root/(".partial-"+uuid.uuid4().hex);temp.mkdir()
    seen=set(); docs=[]; counts={}; sources={}
    def collect(repo,config,limit,license_note):
        if not limit:return
        revision=HfApi().dataset_info(repo).sha
        ds=load_dataset(repo,config,split="train",streaming=True,revision=revision) if config else load_dataset(repo,split="train",streaming=True,revision=revision)
        count=0
        sources[repo]={"revision":revision,"config":config,"license_note":license_note}
        for i,row in enumerate(ds):
            text=unicodedata.normalize("NFC",str(row.get("text") or "")).strip()
            text=re.sub(r"\s+"," ",text)
            if len(text)<80:continue
            digest=hashlib.sha256(text.encode()).hexdigest()
            if digest in seen:continue
            seen.add(digest)
            docs.append({"text":text,"language":"rw","dataset":repo,"revision":revision,"config":config,"row":i,"sha256":digest,"url":row.get("url"),"title":row.get("title"),"license_note":license_note})
            count+=1
            if count%1000==0:print(repo,count,flush=True)
            if count>=limit:break
        counts[repo]=count
    collect("wikimedia/wikipedia","20231101.rw",a.wiki,"CC BY-SA; preserve attribution and review article exceptions")
    collect("mbazaNLP/kinyarwanda_monolingual_v01.1",None,a.mbaza,"Dataset CC BY 4.0; original texts retain copyright; review intended use")
    if len(docs)<20:raise ValueError("Not enough Kinyarwanda text")
    with (temp/"rw.jsonl").open("w",encoding="utf-8") as f:
        for d in docs:f.write(json.dumps(d,ensure_ascii=False)+"\n")
    # Matches the scale trainer's document-level split; vocabulary sees training only.
    ids=list(range(len(docs)));random.Random(42).shuffle(ids)
    val=max(1,len(ids)//20)
    tokenizer=Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(vocab_size=a.vocab,min_frequency=2,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),special_tokens=["[PAD]","[UNK]","[BOS]","[EOS]","[USER]","[ASSISTANT]"])
    tokenizer.train_from_iterator((docs[i]["text"] for i in ids[val:]),trainer=trainer,length=len(ids)-val)
    tokenizer.save(str(temp/"tokenizer.json"))
    stats={"language":"rw","counts":counts,"sources":sources,"documents":len(docs),"train_documents":len(docs)-val,"validation_documents":val,"vocab":tokenizer.get_vocab_size()}
    (temp/"manifest.json").write_text(json.dumps(stats,indent=2))
    final=root/("rw-"+uuid.uuid4().hex[:12]);temp.rename(final)
    (root/"latest_snapshot.txt").write_text(str(final.resolve()))
    print(json.dumps(stats,indent=2));print("SNAPSHOT:",final.resolve(),flush=True)
if __name__=="__main__":main()
