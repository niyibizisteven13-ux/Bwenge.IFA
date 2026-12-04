"""Small native image classifier, trained from scratch on labeled Studio images."""
import argparse,json,random,os
from pathlib import Path
from ifa_checkpoint import dataset_fingerprint, recover, save_epoch
from collections import defaultdict
from PIL import Image
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
class Images(Dataset):
    def __init__(self,root,rows,labels):self.root=root;self.rows=rows;self.labels=labels
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        with Image.open(self.root/r["image"]) as im:
            x=np.asarray(im.convert("RGB").resize((96,96)),dtype=np.float32)/255
        return torch.from_numpy(x).permute(2,0,1),self.labels[r["label"]]
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--out",required=True);p.add_argument("--epochs",type=int,default=10);p.add_argument("--resume-weights");a=p.parse_args()
    if not 1<=a.epochs<=50:p.error("Invalid epoch count")
    root=Path(a.root);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    groups=defaultdict(list)
    for line in (root/"manifest.jsonl").read_text(encoding="utf-8").splitlines():
        r=json.loads(line)
        if r.get("consent") is True:groups[r["label"]].append(r)
    if len(groups)<2 or min(map(len,groups.values()))<5:raise ValueError("At least two labels and five distinct images per label are needed for a smoke test")
    labels={l:i for i,l in enumerate(sorted(groups))};tr=[];va=[]
    for l in labels:
        rows=groups[l];random.Random(42).shuffle(rows);n=max(1,len(rows)//5);va.extend(rows[:n]);tr.extend(rows[n:])
    torch.manual_seed(42);dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(64,128,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((1,1)),nn.Flatten(),nn.Linear(128,len(labels))).to(dev)
    opt=torch.optim.AdamW(m.parameters(),lr=.001);criterion=nn.CrossEntropyLoss()
    train=DataLoader(Images(root,tr,labels),batch_size=16,shuffle=True);val=DataLoader(Images(root,va,labels),batch_size=16)
    print("Device",dev,"Parameters",sum(p.numel() for p in m.parameters()),flush=True)
    signature={"kind":"vision","labels":labels,"dataset":dataset_fingerprint(root,tr+va,"image")}
    start,best,history=recover(out,m,opt,signature,a.resume_weights);best=-1 if best is None else best
    for epoch in range(start,a.epochs+1):
        m.train();total=0
        for x,y in train:
            x,y=x.to(dev),y.to(dev);opt.zero_grad();loss=criterion(m(x),y);loss.backward();opt.step();total+=loss.item()*len(y)
        m.eval();correct=0;vl=0
        with torch.no_grad():
            for x,y in val:
                x,y=x.to(dev),y.to(dev);z=m(x);correct+=int((z.argmax(1)==y).sum());vl+=criterion(z,y).item()*len(y)
        acc=correct/len(va);row={"epoch":epoch,"train_loss":total/len(tr),"eval_loss":vl/len(va),"accuracy":acc,"tested":len(va)};history.append(row);print(json.dumps(row),flush=True)
        improved=acc>best;best=max(best,acc)
        save_epoch(out,m,opt,signature,epoch,best,history,{"labels":labels},improved)
if __name__=="__main__":main()
