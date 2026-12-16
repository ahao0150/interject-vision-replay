"""Multi-event, single-cache toy streaming policy (CPU only)."""
import argparse, hashlib, io, json, statistics, threading, time
from pathlib import Path
from queue import Queue, Empty
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from base_demo import Block

START, ASK, WAIT, ML, MR, LEFT, RIGHT = range(7)
TOK = ["START","ASK","WAIT","MEM_L","MEM_R","CLICK_L","CLICK_R"]
N=16
FRAME=tuple(range(0,N,2))
GATE=(6,14)
DT=.1

def scene(seed, side=None, cue=False):
    rng=np.random.default_rng(seed)
    pix=rng.integers(22,49,(12,16,3),dtype=np.uint8)
    if side is not None:
        x=side*8+int(rng.integers(0,2))
        pix[2:8,x:x+5]=rng.integers([18,172,22],[48,246,65],(6,5,3))
    if cue:
        pix[10:12,4:12]=rng.integers([25,40,185],[60,65,250],(2,8,3))
    return pix

def example(seed, sides, signs, marks, gates=(True,True), mode="live"):
    events={}; targets=[WAIT]*N
    for phase in (0,1):
        b=8*phase; side=sides[phase]; sign=signs[phase]; cue=gates[phase]
        if mode=="swap_frames": side ^= 1
        if mode=="flip_sensor": sign *= -1
        if mode=="drop_sensor": sign = 0.
        pix_seed=seed+phase*19
        for offset,s in [(0,None),(2,side),(4,1-side),(6,None)]:
            # A matched all-neutral replay has the same positions and gate image.
            events[b+offset]=("frame",scene(pix_seed,None if mode=="latest_gate" else s,offset==6 and cue))
        events[b+marks[phase]]=("sensor",float(sign))
        targets[b+2:b+6]=[ML+side]*4
        if cue and sign!=0.0:
            targets[b+6]=LEFT+(side ^ int(sign<0))
    return events,targets

class Model(nn.Module):
    def __init__(self,w=40):
        super().__init__()
        self.emb=nn.Embedding(len(TOK),w)
        self.pos=nn.Embedding(192,w)
        self.mod=nn.Embedding(2,w)
        self.vision=nn.Sequential(nn.Linear(144,w),nn.GELU(),nn.Linear(w,w))
        self.sensor=nn.Sequential(nn.Linear(1,w),nn.GELU(),nn.Linear(w,w))
        self.blocks=nn.ModuleList([Block(w,4),Block(w,4)])
        self.logits=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,len(TOK)))
    def img(self,frames):
        x=torch.as_tensor(frames,dtype=torch.float32).div(255).reshape(-1,2,6,2,8,3)
        return self.vision(x.permute(0,1,3,2,4,5).reshape(-1,4,144))+self.mod.weight[0]
    def sense(self,samples):
        return (self.sensor(torch.as_tensor(samples,dtype=torch.float32).reshape(-1,1))
                +self.mod.weight[1]).unsqueeze(1)
    def forward(self,x,cache=None):
        p=0 if cache is None else cache[0][0].shape[2]
        x=x+self.pos(torch.arange(p,p+x.shape[1])).unsqueeze(0)
        state=[]
        for i,block in enumerate(self.blocks):
            x,kv=block(x,None if cache is None else cache[i]); state.append(kv)
        return self.logits(x),state

def train(m,steps):
    rng=np.random.default_rng(190); opt=torch.optim.AdamW(m.parameters(),lr=.003)
    for step in range(steps):
        b=24
        # Timing varies by batch; pixel/sensor/answer choices vary independently per sample.
        marks=tuple(rng.choice([1,3],size=2))
        samples=[example(int(rng.integers(1,1000000000)),rng.integers(0,2,size=2),
                          rng.choice([-1.,1.],size=2),marks,
                          tuple(rng.random(2)>.18),"drop_sensor" if rng.random()<.09 else "live")
                 for _ in range(b)]
        y=torch.tensor([s[1] for s in samples]); prev=torch.cat((torch.full((b,1),START),y[:,:-1]),1)
        seq=[]; select=[]; n=0
        for t in range(N):
            seq.append(m.emb(prev[:,t:t+1])); n+=1
            if t in samples[0][0]:
                kind,_=samples[0][0][t]
                data=[s[0][t][1] for s in samples]
                v=m.img(np.stack(data)) if kind=="frame" else m.sense(data)
                seq.append(v); n+=v.shape[1]
            seq.append(m.emb(torch.full((b,1),ASK))); select.append(n); n+=1
        logits,_=m(torch.cat(seq,1))
        weights=torch.where(y>=LEFT,5.,1.)
        loss=(F.cross_entropy(logits[:,select].transpose(1,2),y,reduction="none")*weights).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if (step+1)%100==0:
            action=(y>=LEFT); print("train",step+1,round(float(loss.detach()),4),
                                    round(float((logits[:,select].argmax(-1)[action]==y[action]).float().mean()),3),flush=True)

def sha(raw): return hashlib.sha256(raw).hexdigest()

def wait(t): time.sleep(max(0.,t-time.perf_counter()))

def as_png(pix):
    b=io.BytesIO(); Image.fromarray(pix).save(b,format="PNG"); return b.getvalue()

class Decoder:
    def __init__(self,m):
        self.m=m; self.cache=None; self.prev=START; self.parts=[]; self.max_delta=0.
    def step(self,entries):
        old=self.cache
        parts=[self.m.emb(torch.tensor([[self.prev]]))]
        parts.extend(x[3] for x in entries)
        parts.append(self.m.emb(torch.tensor([[ASK]])))
        suffix=torch.cat(parts,1)
        logits,self.cache=self.m(suffix,old)
        p0=0 if old is None else old[0][0].shape[2]
        p1=self.cache[0][0].shape[2]
        assert p1==p0+suffix.shape[1]
        if old is not None:
            for earlier,later in zip(old,self.cache):
                for x,y in zip(earlier,later): assert torch.equal(x,y[:,:,:p0,:])
        self.parts.append(suffix); self.prev=int(logits[0,-1].argmax())
        return self.prev,p1,logits
    def check(self,logits):
        full,_=self.m(torch.cat(self.parts,1))
        self.max_delta=max(self.max_delta,float((full[0,-1]-logits[0,-1]).abs().max()))

@torch.inference_mode()
def replay(m,events):
    d=Decoder(m)
    result=[]
    for t in range(N):
        items=[]
        if t in events:
            kind,v=events[t]
            emb=m.img(v[None]) if kind=="frame" else m.sense([v])
            items=[(t,kind,0.,emb,None)]
        token,_,_=d.step(items)
        result.append(TOK[token])
    return result

@torch.inference_mode()
def live(m,events):
    incoming=Queue(); records=[]; pending=[]
    packets={t:as_png(v) for t,(k,v) in events.items() if k=="frame"}
    start=time.perf_counter()+.08
    def producer(kind):
        # Separate clock-driven sources. Neither can read outputs or cache.
        with torch.inference_mode():
            for t,(k,v) in sorted(events.items()):
                if k!=kind: continue
                wait(start+DT*t)
                arrival=time.perf_counter()-start
                if k=="frame":
                    with Image.open(io.BytesIO(packets[t])) as img:
                        emb=m.img(np.asarray(img).copy()[None])
                    digest=sha(packets[t])
                else:
                    emb=m.sense([v]); digest=None
                ready=time.perf_counter()-start
                incoming.put((t,k,ready,emb,(arrival,digest)))
    threads=[threading.Thread(target=producer,args=(k,),daemon=True) for k in ("frame","sensor")]
    for thread in threads: thread.start()
    d=Decoder(m)
    for t in range(N):
        wait(start+DT*t+.050)
        observed=time.perf_counter()-start
        while True:
            try: pending.append(incoming.get_nowait())
            except Empty: break
        accepted=[x for x in pending if x[2]<=observed]
        pending=[x for x in pending if x[2]>observed]
        accepted.sort(key=lambda x:x[2])
        token,n,logits=d.step(accepted)
        done=time.perf_counter()-start
        records.append(dict(tick=t,decision_s=observed,emission_s=done,
            input=[dict(source_tick=x[0],kind=x[1],ready_s=x[2],arrived_s=x[4][0],
                        sha256=x[4][1],blocks=x[3].shape[1]) for x in accepted],
            state=TOK[token],cache=n))
        if token>=LEFT: d.check(logits)
    for thread in threads: thread.join()
    return records,d.max_delta

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=600)
    p.add_argument("--cases",type=int,default=16)
    p.add_argument("--out",type=Path,default=Path("run"))
    p.add_argument("--load",type=Path)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1); torch.manual_seed(673)
    m=Model()
    if a.load: m.load_state_dict(torch.load(a.load,map_location="cpu",weights_only=True))
    else:
        train(m,a.steps)
        torch.save(m.state_dict(),a.out/"weights.pt")
    m.eval()
    cases=[]
    for i in range(a.cases):
        seed=1300550000+i//2
        # 16 cases exhaust all combinations of two first-flash sides and two sensor signs.
        # i XOR 1 swaps only the first window's flash order, holding every other input fixed.
        sides=(i&1,(i>>1)&1)
        signs=(1 if (i>>2)&1 else -1,1 if (i>>3)&1 else -1)
        marks=(1 if (i//2)%3==1 else 3,3 if (i//2)%3==0 else 1)
        ev,target=example(seed,sides,signs,marks)
        logs,delta=live(m,ev)
        controls={}
        for mode in ("live","swap_frames","flip_sensor","drop_sensor","latest_gate","drop_cue"):
            e,y=example(seed,sides,signs,marks,(False,False) if mode=="drop_cue" else (True,True),
                        "live" if mode=="drop_cue" else mode)
            controls[mode]=dict(predicted=replay(m,e),expected=[TOK[k] for k in y])
        cases.append(dict(case=i,seed=seed,sides=sides,sensor=signs,marks=marks,
                     expected=[TOK[k] for k in target],trace=logs,controls=controls,delta=delta))
        (a.out/"trace.json").write_text(json.dumps(cases,indent=2))
        print("case",i,[x["state"] for x in logs if x["state"].startswith("CLICK")],
              [TOK[target[t]] for t in GATE],flush=True)

if __name__=="__main__": main()

