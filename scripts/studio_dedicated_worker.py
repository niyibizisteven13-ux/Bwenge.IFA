"""Dedicated, authorized GPU worker. Do NOT run on free managed Colab runtimes.
One job at a time, fixed native text recipe, no arbitrary commands from the server.
Requires git, CUDA PyTorch, datasets, tokenizers, transformers and accelerate.
"""
import argparse, ast, json, math, os, queue, re, subprocess, sys, threading, time
from pathlib import Path
from urllib.request import Request, build_opener
from urllib.error import HTTPError, URLError
from studio_reporter import StudioReporter, NoRedirect
import torch

UUID = re.compile(r"[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}")
REPO = "https://github.com/niyibizisteven13-ux/Bwenge.IFA.git"
def gpu():
    free,total=torch.cuda.mem_get_info()
    return {"name":torch.cuda.get_device_name(0),"memoryUsed":(total-free)/2**30,"memoryTotal":total/2**30}

def validate(job):
    rid=job["runId"];rev=job["codeCommit"];c=job["config"]
    if not UUID.fullmatch(rid) or not re.fullmatch(r"[a-f0-9]{40}",rev):
        raise ValueError("Invalid job identity")
    if c["recipe"]!="text" or c["source"]!="wiki" or c["profile"] not in {"5m","25m","100m"}:
        raise ValueError("Unsupported recipe")
    for k,lo,hi in [("steps",100,3000),("articles",100,5000),("batch",1,8),("accum",1,32)]:
        if type(c[k]) is not int or not lo<=c[k]<=hi:
            raise ValueError("Invalid training limits")
    return rid,rev,c

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--connection",required=True)
    p.add_argument("--root",required=True,help="Private persistent disk or separately authorized mounted storage")
    p.add_argument("--confirm-dedicated",action="store_true")
    a=p.parse_args()
    if not a.confirm_dedicated or os.environ.get("COLAB_RELEASE_TAG") or "google.colab" in sys.modules or Path("/content/drive").exists():
        p.error("Use only a dedicated or self-hosted GPU; free managed Colab is not supported")
    if not torch.cuda.is_available():p.error("CUDA GPU required")
    conf=Path(a.connection).expanduser()
    cfg=json.loads(conf.read_text())
    wid=cfg["workerId"];token=cfg["token"];url=cfg["pollUrl"]
    if cfg.get("scope")!="dedicated-training-worker" or not UUID.fullmatch(wid) or not re.fullmatch(r"[a-f0-9]{64}",token) or url!="https://bwenge.space/api/ifa-report/worker/"+wid+"/poll":
        p.error("Invalid dedicated worker connection")
    root=Path(a.root).expanduser().resolve();root.mkdir(parents=True,exist_ok=True)
    # Prevent duplicate local instances. No automatic replay after ambiguous job claim.
    lock=root/".worker.lock"
    try:
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600);os.close(fd)
    except FileExistsError:p.error("Worker lock exists. Verify previous process stopped before removing it")
    opener=build_opener(NoRedirect())
    def poll(busy):
        req=Request(url,data=json.dumps({"gpu":gpu(),"busy":busy}).encode(),method="POST",headers={"Content-Type":"application/json","Authorization":"Bearer "+token})
        try:
            with opener.open(req,timeout=10) as r:return json.load(r).get("job")
        except HTTPError as e:
            if e.code in (401,403):raise PermissionError("Worker authorization revoked or expired")
            if e.code!=409:print("Worker API status:",e.code,flush=True)
        except (URLError,TimeoutError,OSError):
            print("Worker API unavailable; no new work claimed",flush=True)
        return None
    def run_job(job):
        rid,rev,c=validate(job);reporter=StudioReporter(job["report"])
        if reporter.run_id!=rid:raise ValueError("Reporting scope mismatch")
        out=root/"bwenge-runs"/rid
        if out.exists():raise ValueError("Existing output directory; refusing to overwrite")
        out.mkdir(parents=True)
        source=root/"sources"/rev
        source.parent.mkdir(exist_ok=True)
        def execute(args,phase):
            q=queue.Queue()
            proc=subprocess.Popen([str(x) for x in args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            def reader():
                for line in proc.stdout:q.put(line)
                q.put(None)
            threading.Thread(target=reader,daemon=True).start()
            metrics={};last=0;done=False
            try:
                while not done:
                    try:line=q.get(timeout=1)
                    except queue.Empty:line=""
                    if line is None:done=True
                    elif line:
                        print(line,end="",flush=True)
                        try:
                            row=ast.literal_eval(line.strip())
                            if isinstance(row,dict):
                                for k,v in row.items():
                                    if isinstance(v,(int,float)) and math.isfinite(v):metrics[k]=v
                        except (ValueError,SyntaxError):pass
                    if time.monotonic()-last>=15:
                        poll(True)
                        reporter.report("running" if phase=="training" else "preparing",phase,**metrics)
                        last=time.monotonic()
                if proc.wait()!=0:raise RuntimeError(phase+" failed")
                return metrics
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                    try:proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
                raise
        try:
            reporter.report("preparing","Dedicated worker started")
            if not source.exists():
                execute(["git","clone",REPO,source],"retrieving source")
            execute(["git","-C",source,"fetch","origin"],"verifying source")
            execute(["git","-C",source,"checkout","--detach",rev],"verifying source")
            # A separately provisioned environment supplies all dependencies.
            corpus=out/"corpus"
            execute([sys.executable,"-u",source/"scripts/kinyarwanda_corpus.py","--root",corpus,"--wiki",c["articles"]],"preparing dataset")
            snapshot=(corpus/"latest_snapshot.txt").read_text().strip()
            execute([sys.executable,"-u",source/"scripts/native_scale_pretrain.py","--languages","rw","--profile",c["profile"],"--data",snapshot,"--out",out/"model","--steps",c["steps"],"--batch",c["batch"],"--accum",c["accum"]],"training")
            result=json.loads((out/"model"/"metrics.json").read_text())
            if not reporter.report("succeeded","Training and evaluation saved to configured worker storage",**result):
                print("Artifacts saved, but dashboard final report not acknowledged.",flush=True)
        except BaseException:
            reporter.report("failed","Dedicated training stopped or failed; inspect local logs")
            raise
    try:
        print("Dedicated IFA GPU worker:",gpu()["name"],flush=True)
        while True:
            job=poll(False)
            if job:
                try:run_job(job)
                except PermissionError:raise
                except Exception as e:print("Job failed:",type(e).__name__,flush=True)
            time.sleep(10)
    finally:lock.unlink(missing_ok=True)

if __name__=="__main__":main()
