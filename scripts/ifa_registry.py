"""Register model candidates, evaluate fixed external tests, and explicitly promote.
Keep this registry on private persistent storage. GitHub receives metadata only.
"""
import argparse,hashlib,json,math,re,time
from pathlib import Path
from ifa_checkpoint import atomic_json
from ifa_hf_import import key

def manifest_id(manifest):return hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def name(value):
    if not isinstance(value,str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}",value):raise ValueError("Invalid version")
    return value
def register(root,version,models):
    from ifa_runtime import resolve,artifact_hash
    root=Path(root).resolve();version=name(version)
    manifest={"schema":1,"version":version,"models":{}}
    for kind,path in models.items():
        p=resolve(root,path)
        manifest["models"][kind]={"path":str(p.relative_to(root)),"sha256":artifact_hash(p)}
    if not {"text","speech","tts"}.issubset(manifest["models"]):raise ValueError("Incomplete model set")
    folder=root/"candidates";folder.mkdir(parents=True,exist_ok=True);dest=folder/(version+".json")
    if dest.exists():raise ValueError("Version already registered")
    atomic_json(manifest,dest);return manifest

def evaluate(root,manifest,benchmark,training_manifests,output):
    from ifa_runtime import Runtime,resolve,file_hash
    from kinyarwanda_asr_train import norm,edit
    from statistics import mean
    root=Path(root).resolve();benchmark=Path(benchmark).resolve()
    if not training_manifests:raise ValueError("Supply training manifests to check exact leakage")
    seen=set();train_hashes=[]
    for p in training_manifests:
        p=Path(p);train_hashes.append(file_hash(p))
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():continue
            r=json.loads(line)
            for field in ("question","text"):
                if isinstance(r.get(field),str):seen.add(key(r[field]))
            if r.get("sha256"):seen.add(r["sha256"])
    data=read(benchmark)
    if data.get("schema")!=1 or data.get("independent_confirmed") is not True:raise ValueError("Independent benchmark required")
    rows=data["cases"];ids=set();results=[]
    if not 1<=len(rows)<=10000:raise ValueError("Invalid benchmark size")
    runtime=Runtime(root,manifest)
    for r in rows:
        ident=name(r["id"]);kind=r["kind"];lang=r.get("language","rw")
        if ident in ids:raise ValueError("Duplicate benchmark case")
        ids.add(ident)
        if kind not in ("text","speech","vqa") or lang not in ("rw","en","fr"):raise ValueError("Invalid benchmark kind/language")
        if kind in ("text","vqa") and key(r["question"]) in seen:raise ValueError("Exact training/benchmark question overlap: "+ident)
        if kind in ("speech","vqa"):
            media=resolve(benchmark.parent,r["media"])
            if file_hash(media)!=r["file_sha256"]:raise ValueError("Benchmark media digest mismatch")
            if r["file_sha256"] in seen or not r.get("data_sha256") or r["data_sha256"] in seen:raise ValueError("Media overlap or missing normalized media hash")
        expected=norm(r["expected"])
        if not expected:raise ValueError("Empty reference")
        try:
            start=time.monotonic()
            if kind=="text":actual=runtime.answer(r["question"])
            elif kind=="speech":actual=runtime.recognize(media)
            else:actual=runtime.answer(r["question"],image=media)
            hyp=norm(actual);score=1.0 if hyp==expected else 0.0
            if kind=="speech":score=max(0.0,1-edit(expected.split(),hyp.split())/max(1,len(expected.split())))
            results.append({"id":ident,"kind":kind,"language":lang,"score":score,"status":"ok","latency_ms":round((time.monotonic()-start)*1000)})
        except Exception:results.append({"id":ident,"kind":kind,"language":lang,"score":0.0,"status":"error"})
    groups={}
    for r in results:groups.setdefault(r["kind"]+":"+r["language"],[]).append(r["score"])
    report={"schema":1,"candidate_sha256":manifest_id(manifest),"benchmark_sha256":file_hash(benchmark),"training_manifest_sha256":train_hashes,"groups":{k:{"count":len(v),"score":mean(v)} for k,v in groups.items()},"errors":sum(r["status"]=="error" for r in results),"results":results,"scope":"exact-answer and clipped per-utterance word accuracy; no naturalness score; exact leakage checks only"}
    atomic_json(report,output);return report

def promote(root,version,report_path,policy_path,approval):
    from ifa_runtime import load_manifest,Runtime
    root=Path(root).resolve();version=name(version)
    candidate=read(root/"candidates"/(version+".json"));report=read(report_path);policy=read(policy_path)
    if not approval.strip():raise ValueError("Operator approval required")
    if report.get("candidate_sha256")!=manifest_id(candidate) or report.get("benchmark_sha256")!=policy["benchmark_sha256"] or report.get("errors")!=0:raise ValueError("Evaluation mismatch or failed cases")
    if not policy.get("required_groups"):raise ValueError("No release thresholds")
    for k,v in policy["required_groups"].items():
        group=report["groups"].get(k,{})
        if group.get("count",0)<v["min_count"] or not math.isfinite(group.get("score",-1)) or group["score"]<v["min_score"]:raise ValueError("Release threshold not met: "+k)
    if policy.get("voice_review_confirmed") is not True:raise ValueError("Human listening review required")
    load_manifest(root,candidate)
    # Prove models can be loaded together before changing active pointer.
    runtime=Runtime(root,candidate);del runtime
    active=root/"active.json"
    if active.exists():atomic_json(read(active),root/"previous.json")
    atomic_json({**candidate,"approval":approval,"evaluation_sha256":manifest_id(report)},active)
    return candidate

def main():
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);sub=p.add_subparsers(dest="cmd",required=True)
    r=sub.add_parser("register");r.add_argument("--version",required=True);r.add_argument("--models",required=True,help="JSON mapping modality to artifact path under root")
    e=sub.add_parser("evaluate");e.add_argument("--version",required=True);e.add_argument("--benchmark",required=True);e.add_argument("--training-manifest",action="append",required=True);e.add_argument("--out",required=True)
    a=sub.add_parser("promote");a.add_argument("--version",required=True);a.add_argument("--report",required=True);a.add_argument("--policy",required=True);a.add_argument("--approve",required=True)
    x=p.parse_args();root=Path(x.root)
    if x.cmd=="register":result=register(root,x.version,read(x.models))
    elif x.cmd=="evaluate":result=evaluate(root,read(root/"candidates"/(name(x.version)+".json")),x.benchmark,x.training_manifest,x.out)
    else:result=promote(root,x.version,x.report,x.policy,x.approve)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
