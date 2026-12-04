"""Native character-CTC Kinyarwanda speech recognition baseline."""
import argparse, json, random, unicodedata, os
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from torch.utils.data import Dataset, DataLoader
import soundfile as sf
from ifa_checkpoint import dataset_fingerprint, recover, save_epoch


def norm(s):return " ".join(unicodedata.normalize("NFC",s).lower().split())
def features(path):
    a,sr=sf.read(path,dtype="float32")
    if sr!=16000 or a.ndim!=1:raise ValueError("Expected 16 kHz mono WAV")
    x=torch.tensor(a)
    x=torch.stft(x,n_fft=400,hop_length=160,win_length=400,window=torch.hann_window(400),return_complex=True).abs().square().log1p().T
    return (x-x.mean(0))/(x.std(0)+1e-5)

class Clips(Dataset):
    def __init__(self,rows,root,vocab):self.rows=rows;self.root=root;self.vocab=vocab
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i];x=features(self.root/r["audio"]);y=torch.tensor([self.vocab.get(c,1) for c in norm(r["text"])],dtype=torch.long)
        return x,y,norm(r["text"])

def collate(rows):
    x,y,t=zip(*rows)
    return pad_sequence(x,batch_first=True),torch.cat(y),torch.tensor([len(v) for v in x]),torch.tensor([len(v) for v in y]),t

class ASR(nn.Module):
    def __init__(self,n):
        super().__init__();self.rnn=nn.GRU(201,128,num_layers=2,batch_first=True,bidirectional=True,dropout=.1);self.head=nn.Linear(256,n)
    def forward(self,x,lengths):
        h,_=self.rnn(pack_padded_sequence(x,lengths.cpu(),batch_first=True,enforce_sorted=False))
        h,_=pad_packed_sequence(h,batch_first=True)
        return self.head(h).log_softmax(-1).transpose(0,1)

def edit(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]

def main():
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--out",required=True);p.add_argument("--epochs",type=int,default=10);p.add_argument("--resume-weights");a=p.parse_args()
    if not 1<=a.epochs<=100:p.error("Epochs must be 1–100")
    root=Path(a.root);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(l) for l in (root/"manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows=[r for r in rows if r.get("consent") is True]
    speakers=sorted({r["speaker"] for r in rows})
    if len(speakers)<3 or len(rows)<30:raise ValueError("Record at least 30 clips from 3 consenting speakers for a smoke test; much more is needed for useful ASR")
    random.Random(42).shuffle(speakers);held=set(speakers[:max(1,len(speakers)//5)])
    train=[r for r in rows if r["speaker"] not in held];val=[r for r in rows if r["speaker"] in held]
    vocab={c:i+2 for i,c in enumerate(sorted(set("".join(norm(r["text"]) for r in train))))};inv={i:c for c,i in vocab.items()};inv[1]="�"
    torch.manual_seed(42);device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m=ASR(len(vocab)+2).to(device);opt=torch.optim.AdamW(m.parameters(),lr=.001)
    criterion=nn.CTCLoss(blank=0,zero_infinity=False)
    loaders=[DataLoader(Clips(r,root,vocab),batch_size=4,shuffle=i==0,collate_fn=collate) for i,r in enumerate((train,val))]
    print("Device",device,"Parameters",sum(p.numel() for p in m.parameters()),"Train",len(train),"Validation",len(val),flush=True)
    signature={"kind":"speech","vocab":vocab,"heldout_speakers":sorted(held),"dataset":dataset_fingerprint(root,train+val,"audio")}
    start,best,history=recover(out,m,opt,signature,a.resume_weights);best=float("inf") if best is None else best
    for epoch in range(start,a.epochs+1):
        m.train();total=0;used=0
        for x,y,xl,yl,_ in loaders[0]:
            z=m(x.to(device),xl);loss=criterion(z,y.to(device),xl,yl)
            if not torch.isfinite(loss):raise ValueError("Invalid CTC alignment: check recording length and transcript")
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();total+=loss.item();used+=1
        m.eval();chars=errors=words=werrors=0
        with torch.no_grad():
            for x,y,xl,yl,texts in loaders[1]:
                pred=m(x.to(device),xl).argmax(-1).cpu().T
                for ids,n,t in zip(pred,xl,texts):
                    decoded=[];last=-1
                    for k in ids[:int(n)].tolist():
                        if k and k!=last:decoded.append(inv[k])
                        last=k
                    hyp="".join(decoded);errors+=edit(t,hyp);chars+=len(t);werrors+=edit(t.split(),hyp.split());words+=len(t.split())
        cer=errors/max(1,chars);wer=werrors/max(1,words)
        row={"epoch":epoch,"train_loss":total/used,"cer":cer,"wer":wer};history.append(row);print(json.dumps(row),flush=True)
        improved=cer<best;best=min(best,cer)
        save_epoch(out,m,opt,signature,epoch,best,history,{"vocab":vocab,"heldout_speakers":sorted(held),"cer":cer,"wer":wer},improved)
if __name__=="__main__":main()
