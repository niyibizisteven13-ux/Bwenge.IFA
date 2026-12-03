import argparse,json,random,math,os
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

def enc(s): return [b+3 for b in s.encode()]
def prompt(q): return 'User: '+q+'\nAssistant: '
class IFA(nn.Module):
    def __init__(self):
        super().__init__(); self.token=nn.Embedding(259,64); self.pos=nn.Embedding(64,64); self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(64,4,256,dropout=0,batch_first=True,norm_first=True) for _ in range(2)]); self.norm=nn.LayerNorm(64); self.head=nn.Linear(64,259,bias=False); self.head.weight=self.token.weight
        for p in self.parameters():
            if p.ndim>1: nn.init.normal_(p,std=.02)
    def forward(self,x):
        n=x.size(1); h=self.token(x)+self.pos(torch.arange(n,device=x.device)); mask=torch.ones(n,n,dtype=torch.bool,device=x.device).triu(1)
        for b in self.blocks: h=b(h,src_mask=mask,is_causal=True)
        return self.head(self.norm(h))
def data():
    train=[]; val=[]
    for a in range(1,21):
        for b in range(1,21):
            for q in (f'What is {a} + {b}?',f'{a} kongeraho {b} bingana iki?',f'Combien font {a} + {b} ?'):
                (val if (min(a,b)+3*max(a,b))%7==0 else train).append((q,str(a+b)))
    return train,val
def pack(rows,sft,device):
    xx=[]; yy=[]
    for q,a in rows:
        p=[0]+enc(prompt(q)); f=p+enc(a)+[1]; x=f[:-1]; y=f[1:]
        if sft: y[:len(p)-1]=[-100]*(len(p)-1)
        xx.append(x+[2]*(64-len(x))); yy.append(y+[-100]*(64-len(y)))
    return torch.tensor(xx,device=device),torch.tensor(yy,device=device)
def loss(m,x,y): return F.cross_entropy(m(x).flatten(0,1),y.flatten(),ignore_index=-100)
@torch.no_grad()
def evaluate(m,val,device):
    m.eval(); x,y=pack(val,True,device); total=count=0
    for i in range(0,len(x),32):
        n=(y[i:i+32]!=-100).sum().item(); total+=loss(m,x[i:i+32],y[i:i+32]).item()*n; count+=n
    results=[]
    for q,a in random.Random(14).sample(val,30):
        ids=[0]+enc(prompt(q)); gen=[]
        for _ in range(5):
            t=int(m(torch.tensor([ids],device=device))[0,-1].argmax())
            if t==1: break
            gen.append(t); ids.append(t)
        pred=bytes(t-3 for t in gen if t>=3).decode(errors='replace').strip(); results.append({'question':q,'expected':a,'prediction':pred,'correct':pred==a})
    m.train(); return {'loss':total/count,'perplexity':math.exp(total/count),'correct':sum(r['correct'] for r in results),'tested':len(results),'examples':results}
def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',default='models/ifa_native_baseline'); p.add_argument('--resume'); p.add_argument('--pretrain',type=int,default=120); p.add_argument('--sft',type=int,default=200); a=p.parse_args()
    torch.set_num_threads(2); torch.manual_seed(42); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); m=IFA().to(device); opt=torch.optim.AdamW(m.parameters(),lr=.001); train,val=data(); steps={'pretrain':0,'sft':0}; metrics={}; out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if a.resume:
        c=torch.load(a.resume,map_location='cpu',weights_only=True); m.load_state_dict(c['model']); opt.load_state_dict(c['optimizer']); steps=c['steps']; metrics=c['metrics']; torch.set_rng_state(c['rng']);
        if device.type=='cuda' and c['cuda_rng'] is not None: torch.cuda.set_rng_state_all(c['cuda_rng'])
    def save():
        torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'steps':steps,'metrics':metrics,'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None},out/'checkpoint.tmp'); os.replace(out/'checkpoint.tmp',out/'checkpoint.pt'); (out/'metrics.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False))
    print('device',device,'parameters',sum(p.numel() for p in m.parameters()),'train',len(train),'validation',len(val),flush=True)
    if not metrics: metrics['initial']=evaluate(m,val,device)
    for stage,target in [('pretrain',a.pretrain),('sft',a.sft)]:
        if target<steps[stage] or (stage=='pretrain' and steps['sft'] and target>steps[stage]): raise ValueError('Invalid stage target')
        if target==steps[stage] and stage in metrics: continue
        x,y=pack(train,stage=='sft',device)
        for i in range(steps[stage],target):
            idx=torch.randint(len(x),(8,),device=device); l=loss(m,x[idx],y[idx]); opt.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(m.parameters(),1); opt.step(); steps[stage]=i+1
            if (i+1)%40==0: print(stage,i+1,round(l.item(),4),flush=True); save()
        metrics[stage]=evaluate(m,val,device); save(); print(stage,{k:v for k,v in metrics[stage].items() if k!='examples'},flush=True)
if __name__=='__main__': main()
