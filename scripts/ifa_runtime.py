"""Persistent local IFA inference; approved registry only, no provider fallback.
Use a single process behind an authenticated reverse proxy; bind to loopback.
"""
import argparse,base64,hashlib,hmac,json,os,tempfile,threading,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import torch
from ifa_instruction_train import load_text,ImagePrefix,image_tensor,model_digest
from ifa_checkpoint import atomic_json

def file_hash(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def resolve(root,relative):
    p=(Path(root)/relative).resolve()
    if not p.is_relative_to(Path(root).resolve()) or not p.exists():raise ValueError("Invalid artifact path")
    return p
def artifact_hash(p):
    return model_digest(p) if p.is_dir() else file_hash(p)

def load_manifest(root,manifest):
    required={"text","speech","tts"}
    if manifest.get("schema")!=1 or not required.issubset(manifest["models"]):raise ValueError("Incomplete registry")
    paths={}
    for name,entry in manifest["models"].items():
        if name not in required|{"vqa"}:raise ValueError("Unknown model")
        p=resolve(root,entry["path"])
        if artifact_hash(p)!=entry["sha256"]:raise ValueError("Artifact digest mismatch: "+name)
        paths[name]=p
    return paths

class Runtime:
    def __init__(self,root,manifest):
        self.version=manifest["version"]
        self.paths=load_manifest(root,manifest)
        self.device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer,self.text=load_text(self.paths["text"],self.device);self.text.eval()
        from kinyarwanda_asr_train import ASR
        from studio_voice_baseline import Voice
        state=torch.load(self.paths["speech"],map_location="cpu",weights_only=True);self.asr_vocab=state["vocab"]
        self.asr=ASR(len(self.asr_vocab)+2);self.asr.load_state_dict(state["model"]);self.asr.eval()
        state=torch.load(self.paths["tts"],map_location="cpu",weights_only=True);self.tts_vocab=state["vocab"]
        self.tts=Voice(len(self.tts_vocab)+1,state.get("architecture","v1"));self.tts.load_state_dict(state["model"]);self.tts.eval()
        self.prefix=None
        if "vqa" in self.paths:
            state=torch.load(self.paths["vqa"],map_location="cpu",weights_only=True)
            if state["source_sha256"]!=model_digest(self.paths["text"]):raise ValueError("VQA adapter requires original text weights")
            self.prefix=ImagePrefix(self.text.config.n_embd).to(self.device);self.prefix.load_state_dict(state["model"]);self.prefix.eval()
    @torch.inference_mode()
    def answer(self,question,history=None,image=None):
        if not isinstance(question,str) or not 1<=len(question.strip())<=4000:raise ValueError("Invalid question")
        history=history or []
        if not isinstance(history,list) or len(history)>4 or any(not isinstance(t,dict) or any(not isinstance(t.get(k),str) or len(t[k])>500 for k in ("user","assistant")) for t in history):raise ValueError("Invalid history")
        text="".join("User: "+r["user"]+"\nAssistant: "+r["assistant"]+"\n" for r in history)+"User: "+question+"\nAssistant: "
        n=self.text.config.n_positions;limit=min(128,n//2)
        count=4 if image is not None else 0
        ids=self.tokenizer.encode(text).ids[-(n-limit-count):]
        x=torch.tensor([ids],device=self.device)
        if image is not None:
            if self.prefix is None:raise ValueError("VQA adapter unavailable")
            emb=torch.cat([self.prefix(image_tensor(image)[None].to(self.device)),self.text.transformer.wte(x)],dim=1)
            generated=self.text.generate(inputs_embeds=emb,attention_mask=torch.ones(emb.shape[:2],dtype=torch.long,device=self.device),max_new_tokens=limit,do_sample=False,pad_token_id=self.text.config.eos_token_id)
            result=generated[0].tolist()
        else:
            generated=self.text.generate(x,max_new_tokens=limit,do_sample=False,pad_token_id=self.text.config.eos_token_id)
            result=generated[0,len(ids):].tolist()
        return self.tokenizer.decode(result).strip()
    @torch.inference_mode()
    def recognize(self,path):
        import subprocess
        from kinyarwanda_asr_train import features
        with tempfile.TemporaryDirectory() as d:
            wav=Path(d)/"voice.wav"
            subprocess.run(["ffmpeg","-nostdin","-v","error","-i",str(path),"-t","25","-ar","16000","-ac","1",str(wav)],check=True,timeout=30)
            x=features(wav)
        ids=self.asr(x[None],torch.tensor([len(x)])).argmax(-1).flatten().tolist()
        inv={v:k for k,v in self.asr_vocab.items()};prev=-1;out=[]
        for k in ids:
            if k and k!=prev:out.append(inv.get(k,"�"))
            prev=k
        return "".join(out)
    def speak(self,question,voice):
        from studio_voice_baseline import synthesize
        # The synthesis function accepts the already-loaded model and vocabulary.
        return synthesize(self.paths["tts"],question,voice,loaded=(self.tts,self.tts_vocab))
    def evaluate(self,mode,path,question="",audio=None,image=None,voice="mugisha",history=None):
        if mode=="Text":return {"answer":self.answer(question,history)},None
        if mode=="Speech recognition":return {"answer":self.recognize(audio)},None
        if mode=="Voice synthesis":return {"answer":"Experimental voice"},self.speak(question,voice)
        raise ValueError("Unsupported runtime mode")
    def voice_turn(self,body):
        from studio_voice_turn import run_turn
        result=run_turn(body,self.paths["speech"],self.paths["text"],self.paths["tts"],self.evaluate)
        result["version"]=self.version
        return result

def serve(root,port):
    root=Path(root).resolve()
    token=os.environ.get("IFA_RUNTIME_TOKEN","")
    if len(token)<32:raise ValueError("Set a strong runtime service token")
    manifest=json.loads((root/"active.json").read_text())
    runtime=Runtime(root,manifest);lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,code,payload):
            raw=json.dumps(payload,ensure_ascii=False).encode();self.send_response(code);self.send_header("Content-Type","application/json");self.send_header("Cache-Control","no-store");self.send_header("Content-Length",str(len(raw)));self.end_headers();self.wfile.write(raw)
        def authorized(self):return hmac.compare_digest(self.headers.get("Authorization",""),"Bearer "+token)
        def do_GET(self):
            if not self.authorized():return self.reply(401,{"error":"Unauthorized"})
            if self.path!="/health":return self.reply(404,{"error":"Not found"})
            self.reply(200,{"ready":True,"version":runtime.version,"device":str(runtime.device),"vqa":runtime.prefix is not None})
        def do_POST(self):
            if not self.authorized():return self.reply(401,{"error":"Unauthorized"})
            if self.path not in ("/voice","/text","/image"):return self.reply(404,{"error":"Not found"})
            try:
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<=5*1024*1024:raise ValueError("Invalid body size")
                body=json.loads(self.rfile.read(n))
                if not isinstance(body,dict):raise ValueError("Invalid body")
            except Exception:return self.reply(400,{"error":"Invalid request"})
            if not lock.acquire(blocking=False):return self.reply(429,{"error":"Runtime busy"})
            try:
                if self.path=="/voice":result=runtime.voice_turn(body)
                elif self.path=="/text":result={"answer":runtime.answer(body["question"],body.get("history")),"version":runtime.version}
                else:
                    raw=base64.b64decode(body["image"],validate=True)
                    if not 0<len(raw)<=3*1024*1024:raise ValueError("Invalid image")
                    with tempfile.TemporaryDirectory() as d:
                        p=Path(d)/"image";p.write_bytes(raw)
                        result={"answer":runtime.answer(body["question"],image=p),"version":runtime.version}
                self.reply(200,result)
            except Exception:self.reply(422,{"error":"Native model could not complete this request"})
            finally:lock.release()
    ThreadingHTTPServer(("127.0.0.1",port),Handler).serve_forever()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--port",type=int,default=8765);a=p.parse_args();serve(a.root,a.port)
