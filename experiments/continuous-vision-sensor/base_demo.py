"""Minimal synthetic vision-in-decode experiment. Apache-free original MIT source."""
import argparse, json, math, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F

TOK = ["START","OPEN","L","R","ACT","VIS"]
START,OPEN,L,R,ACT,VIS=range(len(TOK))
def scene(side,rng,phase):
    im=Image.new('RGB',(48,32),tuple(map(int,rng.integers(8,40,3))))
    d=ImageDraw.Draw(im)
    for k in (0,1):
        x=k*24+4
        rgb=(int(rng.integers(15,55)),int(rng.integers(185,256)),int(rng.integers(25,80))) if side==k else (int(rng.integers(170,250)),int(rng.integers(15,70)),int(rng.integers(40,110)))
        xx=int(rng.integers(0,3));yy=int(rng.integers(0,4))
        d.rounded_rectangle((x+xx,7+yy,x+14+xx,23+yy),radius=3,fill=rgb)
    if phase=="before":
        d.rectangle((20,2,27,4),fill=(240,217,143))
    pix=np.asarray(im).copy()
    return im, pix

def pixels_to_patches(pix):
    # Real pixel patches, no side labels or OCR-derived text enter the decoder.
    t=torch.as_tensor(np.stack(pix),dtype=torch.float32).div(255)
    return t.reshape(-1,4,8,6,8,3).permute(0,1,3,2,4,5).reshape(-1,24,192)

class Block(nn.Module):
    def __init__(self,w,h):
        super().__init__(); self.h=h; self.d=w//h
        self.ln=nn.LayerNorm(w);self.qkv=nn.Linear(w,3*w);self.o=nn.Linear(w,w)
        self.mlp=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,2*w),nn.GELU(),nn.Linear(2*w,w))
    def forward(self,x,past=None):
        b,n,w=x.shape
        q,k,v=self.qkv(self.ln(x)).reshape(b,n,3,self.h,self.d).permute(2,0,3,1,4).unbind(0)
        p=0 if past is None else past[0].shape[2]
        if past is not None:
            k=torch.cat((past[0],k),2); v=torch.cat((past[1],v),2)
        m=(torch.arange(p+n,device=x.device)[None,:] <= torch.arange(p,p+n,device=x.device)[:,None])
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=m).transpose(1,2).reshape(b,n,w)
        x=x+self.o(y);return x+self.mlp(x),(k,v)

class Tiny(nn.Module):
    def __init__(self,w=48):
        super().__init__();self.emb=nn.Embedding(len(TOK),w);self.pos=nn.Embedding(96,w)
        self.vision=nn.Sequential(nn.Linear(192,w),nn.GELU(),nn.Linear(w,w))
        self.blocks=nn.ModuleList([Block(w,4) for _ in range(2)]);self.head=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,len(TOK)))
    def txt(self,*ids,b=1):
        return self.emb(torch.tensor(ids)).unsqueeze(0).expand(b,-1,-1)
    def img(self,images):
        return self.vision(pixels_to_patches(images))+self.txt(VIS,b=len(images))
    def forward(self,x,cache=None):
        p=0 if cache is None else cache[0][0].shape[2]
        x=x+self.pos(torch.arange(p,p+x.shape[1])).unsqueeze(0)
        out=[]
        for i,block in enumerate(self.blocks):
            x,kv=block(x,None if cache is None else cache[i]);out.append(kv)
        return self.head(x),out

def learn(model,steps):
    rng=np.random.default_rng(23); opt=torch.optim.AdamW(model.parameters(),lr=0.002)
    for step in range(steps):
        b=24;s=rng.integers(0,2,b)
        # Deployment inputs vary in images only. Training targets remain outside input.
        pre=[scene(int(z),rng,'before')[1] for z in rng.integers(0,2,b)]
        post=[scene(int(z),rng,'after')[1] for z in s]
        enc=torch.cat((model.img(pre),model.txt(START,OPEN,b=b),model.img(post),model.txt(ACT,b=b)),1)
        logits,_=model(enc)
        loss=F.cross_entropy(logits[:,24,:],torch.full((b,),OPEN))+F.cross_entropy(logits[:,-1,:],torch.as_tensor(s+L))
        opt.zero_grad();loss.backward();opt.step()
    return float(loss.detach())

class Simulator:
    def __init__(self,seed):
        self.rng=np.random.default_rng(seed)
        # Before the action, the view can show its own target, uncorrelated to the subsequent scene.
        self.stale=int(self.rng.integers(0,2))
        self.before=scene(self.stale,self.rng,'before')
        # Two candidate responses rendered in advance; selected only after OPEN.
        self.frames=[scene(z,self.rng,'after') for z in (0,1)]
    def after_action(self,token,side):
        if token!=OPEN: raise RuntimeError("simulator requires genuine OPEN action")
        return self.frames[side]

def evaluate(model,trials,path):
    # Balanced counterfactual choices, independent of input pixels; same seed = identical prefix.
    rng=np.random.default_rng(113109)
    rows=[]; maxdiff=0; nparams=sum(p.numel() for p in model.parameters())
    path.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        for i in range(trials):
            sim=Simulator(991000+i)
            prefix=torch.cat((model.img([sim.before[1]]),model.txt(START)),1)
            start=time.perf_counter()
            logits,prefix_cache=model(prefix)
            command=int(logits[0,-1].argmax())
            if command!=OPEN:
                rows.append(dict(trial=i,opened=False));continue
            _,shared=model(model.txt(command),prefix_cache)
            p=shared[0][0].shape[2]
            for side in rng.permutation(2):
                for mode in ('live','no_frame','stale','opposite'):
                    local=shared
                    image=sim.after_action(command,side)
                    selected={'live':image[1],'stale':sim.before[1],'opposite':sim.frames[1-side][1]}.get(mode)
                    suffix=torch.cat((model.img([selected]),model.txt(ACT)),1) if selected is not None else model.txt(ACT)
                    begin=time.perf_counter()
                    out,new=model(suffix,local);elapsed=(time.perf_counter()-begin)*1000
                    assert local[0][0].shape[2]==p
                    assert new[0][0].shape[2]==p+suffix.shape[1]
                    raw=int(out[0,-1].argmax()); chosen=[L,R][int(out[0,-1,[L,R]].argmax())]
                    row=dict(trial=i,mode=mode,target=TOK[side+L],prediction=TOK[raw],choice=TOK[chosen],cache_before=p,cache_after=new[0][0].shape[2],prefill_ms=elapsed)
                    if mode=='live':
                        copy,_=model(torch.cat((prefix,model.txt(command),suffix),1))
                        d=float((copy[0,-1]-out[0,-1]).abs().max());maxdiff=max(d,maxdiff)
                        row["max_logit_difference_vs_full"]=d
                        if i==0:
                            image[0].save(path/f"after-{side}.png")
                            sim.before[0].save(path/"before.png")
                    rows.append(row)
    by={}
    for m in ('live','no_frame','stale','opposite'):
        r=[x for x in rows if x.get('mode')==m]
        by[m]=dict(n=len(r),exact=sum(x['prediction']==x['target'] for x in r),binary=sum(x['choice']==x['target'] for x in r))
    good=[x for x in rows if x.get('mode')=='live']
    pairs=sum(good[j]['prediction']!=good[j+1]['prediction'] for j in range(0,len(good),2))
    stats=dict(params=nparams,requested=trials,actual_open=sum(x.get('opened') is not False and x.get('mode')=='live' for x in rows)//2,by_mode=by,live_counterfactual_pairs_flip=pairs,max_logit_difference_vs_full=maxdiff)
    (path/'report.json').write_text(json.dumps(dict(summary=stats,rows=rows),indent=2))
    print(json.dumps(stats),flush=True)
    return stats

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--steps',type=int,default=300);ap.add_argument('--trials',type=int,default=20);ap.add_argument('--out',type=Path,default=Path('run'))
    args=ap.parse_args()
    torch.set_num_threads(3);torch.manual_seed(71)
    m=Tiny(); print('Train loss:',learn(m,args.steps),flush=True);m.eval()
    result=evaluate(m,args.trials,args.out)
    assert result['actual_open']==args.trials and result['by_mode']['live']['exact']>=int(1.8*args.trials)
    assert result['max_logit_difference_vs_full'] < 1e-4

