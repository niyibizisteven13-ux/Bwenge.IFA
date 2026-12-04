"""Reproducible, original synthetic arithmetic smoke test; not a fluency corpus."""
import json,random
from pathlib import Path
def make(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pairs=[(a,b) for a in range(2,31) for b in range(a,31)]
    random.Random(421).shuffle(pairs)
    templates={"rw":"Niba mfite amakaramu {a} nkongeraho {b}, ngira angahe? Subiza ukoresheje umubare gusa.","en":"I have {a} pencils and get {b} more. How many? Reply with only the number.","fr":"J’ai {a} crayons et j’en reçois {b}. Combien en ai-je ? Réponds uniquement par un nombre."}
    for name,group in [("train",pairs[:240]),("eval",pairs[240:276])]:
        rows=[]
        for i,(a,b) in enumerate(group):
            lang=("rw","rw","en","fr")[i%4]
            rows.append(dict(question=templates[lang].format(a=a,b=b),answer=str(a+b),language=lang,source="IFA deterministic synthetic arithmetic smoke test v1",rights="Original generated arithmetic exercise",approved=True))
        target=out/(name+".jsonl")
        raw="".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows)
        if target.exists() and target.read_text()!=raw:raise ValueError("Refusing to replace existing dataset")
        if not target.exists():target.write_text(raw)
    return 240,36
if __name__=="__main__":
    import sys
    print(make(sys.argv[1]))
