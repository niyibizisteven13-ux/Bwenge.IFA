"""Experimental native character-to-spectrum TTS. Not a natural voice model.
Requires explicit permission for voice synthesis, one designated speaker per voice.
Uniform text alignment and Griffin-Lim are deliberately limited baseline methods.
"""
import argparse,json,os,random
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from ifa_checkpoint import dataset_fingerprint, recover, save_epoch
from torch import nn
import torch.nn.functional as F

SR=16000; FFT=400; HOP=160
VOICES={"mugisha":0,"gasaro":1}
class Voice(nn.Module):
    def __init__(self,n,architecture='v1'):
        super().__init__()
        self.architecture=architecture
        self.char=nn.Embedding(n,64)
        self.voice=nn.Embedding(2,32)
        self.rnn=nn.GRU(96,96,batch_first=True,bidirectional=True)
        self.spec=nn.Linear(192,FFT//2+1)
        if architecture=='v2':
            self.duration=nn.Sequential(nn.Linear(192,64),nn.GELU(),nn.Linear(64,1))
            self.postnet=nn.Sequential(nn.Conv1d(FFT//2+1,128,5,padding=2),nn.Tanh(),nn.Conv1d(128,FFT//2+1,5,padding=2))
    def encode(self,ids,voice):
        v=self.voice(voice).unsqueeze(1).expand(-1,ids.size(1),-1)
        h,_=self.rnn(torch.cat([self.char(ids),v],-1))
        return h
    def duration_log(self,h):return self.duration(h.mean(1)).flatten()[0]
    def forward(self,ids,voice,frames,return_duration=False):
        h=self.encode(ids,voice)
        duration=self.duration_log(h) if self.architecture=='v2' else None
        h=F.interpolate(h.transpose(1,2),size=frames,mode="linear",align_corners=False).transpose(1,2)
        spec=self.spec(h)
        if self.architecture=='v2':spec=spec+self.postnet(spec.transpose(1,2)).transpose(1,2)
        out=F.softplus(spec)[0]
        return (out,duration) if return_duration else out

def clean(s):return " ".join(s.lower().split())
def train(root,out,epochs,resume_weights=None,architecture='v2'):
    root=Path(root).resolve();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[];speakers={v:set() for v in VOICES};seen=set()
    for line in (root/"manifest.jsonl").read_text(encoding="utf-8").splitlines():
        r=json.loads(line)
        if r.get("consent") is not True or r.get("tts_consent") is not True or r.get("voice_id") not in VOICES:continue
        p=(root/r["audio"]).resolve()
        if not p.is_relative_to(root) or not p.is_file():raise ValueError("Invalid audio path")
        key=(r["voice_id"],clean(r["text"]))
        if key in seen:continue
        seen.add(key);speakers[r["voice_id"]].add(r["speaker"])
        rows.append((r,p))
    if any(len(s)!=1 for s in speakers.values()) or speakers["mugisha"]==speakers["gasaro"]:
        raise ValueError("Require one distinct authorized designated speaker per voice")
    tr=[];va=[]
    for voice in VOICES:
        group=[x for x in rows if x[0]["voice_id"]==voice]
        if len(group)<10:raise ValueError("Need 10 distinct authorized utterances per voice for smoke test")
        random.Random(42).shuffle(group);n=max(2,len(group)//5);va+=group[:n];tr+=group[n:]
    # Hold out identical text across voices as well.
    held={clean(r["text"]) for r,p in va}
    tr=[x for x in tr if clean(x[0]["text"]) not in held]
    if any(not any(r["voice_id"]==v for r,p in tr) for v in VOICES):raise ValueError("Not enough unique training utterances after holdout")
    vocab={c:i+1 for i,c in enumerate(sorted(set("".join(clean(r["text"]) for r,p in tr))))}
    torch.manual_seed(42);dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=Voice(len(vocab)+1,architecture).to(dev);opt=torch.optim.AdamW(model.parameters(),lr=.001)
    def sample(row):
        r,p=row
        x,sr=sf.read(p,dtype="float32")
        if sr!=SR or x.ndim!=1 or not .5<=len(x)/SR<=25:raise ValueError("Expected .5–25 second 16 kHz mono WAV")
        target=torch.stft(torch.tensor(x,device=dev),FFT,HOP,window=torch.hann_window(FFT,device=dev),return_complex=True).abs().log1p().T
        ids=torch.tensor([[vocab.get(c,0) for c in clean(r["text"])]],device=dev)
        if ids.numel()==0:raise ValueError("Empty transcript")
        v=torch.tensor([VOICES[r["voice_id"]]],device=dev)
        return ids,v,target
    speaker_map={v:next(iter(s)) for v,s in speakers.items()}
    signature={"kind":"tts","architecture":architecture,"vocab":vocab,"voices":VOICES,"speakers":speaker_map,"dataset":dataset_fingerprint(root,[r for r,p in tr+va],"audio")}
    start,best,history=recover(out,model,opt,signature,resume_weights);best=float("inf") if best is None else best
    for e in range(start,epochs+1):
        model.train();order=tr.copy();random.Random(e).shuffle(order);total=0
        for row in order:
            ids,v,y=sample(row);pred,duration=model(ids,v,len(y),return_duration=True);loss=F.l1_loss(pred,y)
            if duration is not None:loss=loss+.1*F.smooth_l1_loss(duration,torch.tensor(float(np.log1p(len(y))),device=dev))
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();total+=loss.item()
        model.eval();valid=0
        with torch.no_grad():
            for row in va:
                ids,v,y=sample(row);valid+=F.l1_loss(model(ids,v,len(y)),y).item()
        valid/=len(va);metrics={"epoch":e,"train_loss":total/len(tr),"eval_loss":valid,"tested":len(va),"scope":"held-out spectrum error; not speech intelligibility"}
        history.append(metrics);print(json.dumps(metrics),flush=True)
        improved=valid<best;best=min(best,valid)
        save_epoch(out,model,opt,signature,e,best,history,{"vocab":vocab,"voices":VOICES,"speakers":speaker_map,"architecture":architecture},improved)

def synthesize(path,text,voice,loaded=None):
    text=clean(text)
    if not text or len(text)>250 or voice not in VOICES:raise ValueError("Enter 1–250 characters and select a voice")
    if loaded is None:
        data=torch.load(path,map_location="cpu",weights_only=True);vocab=data["vocab"]
        model=Voice(len(vocab)+1,data.get("architecture","v1"));model.load_state_dict(data["model"]);model.eval()
    else:model,vocab=loaded
    architecture=model.architecture
    if any(c not in vocab for c in text):raise ValueError("Input contains unseen characters")
    # Fixed duration estimate is not learned prosody.
    frames=max(20,min(1500,len(text)*8));window=torch.hann_window(FFT)
    with torch.inference_mode():
        ids=torch.tensor([[vocab[c] for c in text]]);v=torch.tensor([VOICES[voice]])
        if architecture=="v2":frames=int(model.duration_log(model.encode(ids,v)).clamp(3,7.3).expm1().item());frames=max(20,min(1500,frames))
        mag=model(ids,v,frames).T.expm1().clamp(0,1000)
        phase=torch.ones_like(mag,dtype=torch.complex64);length=(frames-1)*HOP
        for _ in range(24):
            wav=torch.istft(mag*phase,FFT,HOP,window=window,length=length)
            spec=torch.stft(wav,FFT,HOP,window=window,return_complex=True)
            phase=spec/spec.abs().clamp_min(1e-8)
        wav=torch.istft(mag*phase,FFT,HOP,window=window,length=length)
        wav=wav/wav.abs().max().clamp_min(1e-6)*.8
    return SR,wav.numpy()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True);p.add_argument("--out",required=True);p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--resume-weights");p.add_argument("--architecture",choices=["v1","v2"],default="v2");a=p.parse_args()
    if not 1<=a.epochs<=50:p.error("Epochs must be 1–50")
    train(a.root,a.out,a.epochs,a.resume_weights,a.architecture)
