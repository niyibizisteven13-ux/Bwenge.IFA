"""Continue the original IFA byte-level arithmetic model with fixed holdouts."""
import argparse, json, os
from pathlib import Path
import torch
from native_curriculum_baseline import IFA, data, pack, loss, evaluate

def expanded_data():
    tr, va = data(); et, ev = [], []
    for a in range(1,21):
        for b in range(1,21):
            for op, result in [('-',a-b), ('*',a*b)]:
                if op=='-' and result<0: continue
                qs=[f'What is {a} {op} {b}?',f'{a} {op} {b} bingana iki?',f'Combien font {a} {op} {b} ?']
                dest=ev if (min(a,b)+3*max(a,b))%7==0 else et
                dest.extend((q,str(result)) for q in qs)
    return tr,va,et,ev

def main():
    p=argparse.ArgumentParser();p.add_argument('--resume',required=True);p.add_argument('--out',required=True);p.add_argument('--steps',type=int,default=400);a=p.parse_args()
    if a.steps<1: raise ValueError('Steps must be positive')
    torch.set_num_threads(2);torch.manual_seed(2026);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    c=torch.load(a.resume,map_location='cpu',weights_only=True);m=IFA().to(device);m.load_state_dict(c['model']);opt=torch.optim.AdamW(m.parameters(),lr=.0005);opt.load_state_dict(c['optimizer'])
    for g in opt.param_groups:g['lr']=.0005
    tr,va,et,ev=expanded_data();x,y=pack(tr,True,device);ex,ey=pack(et,True,device)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);history=[];best=(-1,float('-inf'))
    if (out/'report.json').exists(): raise ValueError('Choose a fresh output directory to preserve prior runs')
    def assess(step):
        nonlocal best
        old=evaluate(m,va,device);new=evaluate(m,ev,device);score=(old['correct']+new['correct'],-old['loss']-new['loss']);history.append({'additional_steps':step,'original':old,'expanded':new})
        state={'model':m.state_dict(),'optimizer':opt.state_dict(),'steps':{'pretrain':c['steps']['pretrain'],'sft':c['steps']['sft']+step},'metrics':{**c['metrics'],'sft':old,'expanded_sft':new},'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None}
        if step:
            torch.save(state,out/'latest.tmp');os.replace(out/'latest.tmp',out/'latest.pt')
        if score>best:
            best=score;torch.save(state,out/'best.tmp');os.replace(out/'best.tmp',out/'best.pt')
        (out/'report.json').write_text(json.dumps({'device':str(device),'parameters':sum(p.numel() for p in m.parameters()),'original_train':len(tr),'original_validation':len(va),'new_train':len(et),'new_validation':len(ev),'history':history},indent=2,ensure_ascii=False))
        print('step',step,'old',old['correct'],old['loss'],'new',new['correct'],new['loss'],flush=True)
    assess(0)
    for i in range(1,a.steps+1):
        ix=torch.randint(len(x),(8,),device=device);ie=torch.randint(len(ex),(8,),device=device);xb=torch.cat([x[ix],ex[ie]]);yb=torch.cat([y[ix],ey[ie]])
        opt.zero_grad(set_to_none=True);l=loss(m,xb,yb);l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
        if i%100==0 or i==a.steps:assess(i)
if __name__=='__main__':main()
