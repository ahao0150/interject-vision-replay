"""Browser-independent bench: real WebRTC media and DataChannel, synthetic tracks."""
import asyncio, json, argparse, os, time, statistics
from fractions import Fraction
from pathlib import Path
import numpy as np
from av import AudioFrame, VideoFrame
from aiortc import MediaStreamTrack, RTCPeerConnection, RTCConfiguration, RTCSessionDescription
from aiohttp import web, ClientSession
os.environ["INTERJECT_LOOPBACK_ONLY"] = "1"
from server import app, SPOTS

FIXTURE = [(0,1),(3,2),(2,0),(1,1),(3,1),(0,2),(1,0),(2,2),(0,1),(2,2),(3,0),(1,1)]

class Canvas:
    def __init__(self):
        self.action=None
        self.applied=0
    def draw(self,rev,spot):
        src=np.full((240,320,3),42,dtype=np.uint8)
        bits=[1,0,*[(rev>>i)&1 for i in range(4)],spot&1,(spot>>1)&1]
        for i,bit in enumerate(bits):
            src[8:28,12+i*30:32+i*30]=255*bit
        px,py=SPOTS[spot]
        src[py-16:py+16,px-16:px+16]=(70,240,140)
        if self.action and self.action["rev"]==rev:
            if self.action["type"]=="click":
                px,py=self.action["x"],self.action["y"]
                src[py-4:py+4,px-4:px+4]=(255,220,90)
            else:
                src[211:222,245:301]=(255,220,90)
        return src
    def apply(self, action,rev,spot):
        before=self.draw(rev,spot)
        self.action=action
        after=self.draw(rev,spot)
        assert np.any(before!=after), "accepted action did not change test canvas"
        self.applied+=1

class Source(MediaStreamTrack):
    def __init__(self, kind, state, canvas):
        super().__init__()
        self.kind, self.state, self.canvas = kind,state,canvas
        self.idx, self.t0, self.phase = 0, None, 0
    async def recv(self):
        rate = 30 if self.kind=="video" else 50
        self.t0 = self.t0 or time.monotonic()
        await asyncio.sleep(max(0,self.t0+self.idx/rate-time.monotonic()))
        rev,spot,code,started=self.state
        if self.kind=="video":
            src=self.canvas.draw(rev,spot)
            frame=VideoFrame.from_ndarray(src,format="rgb24")
            frame.pts=self.idx*3000
            frame.time_base=Fraction(1,90000)
        else:
            code=code if time.monotonic()-started>=.09 else 0
            f=400+150*((rev%2)*4+code)
            stride=2*np.pi*f/48000
            x=(8000*np.sin(self.phase+stride*np.arange(960))).astype(np.int16)
            self.phase=(self.phase+stride*960) % (2*np.pi)
            frame=AudioFrame.from_ndarray(x.reshape(1,-1),format="s16",layout="mono")
            frame.sample_rate=48000
            frame.pts=self.idx*960
            frame.time_base=Fraction(1,48000)
        self.idx+=1
        return frame

async def trial(http,url,batch,inject,missing=None):
    pc=RTCPeerConnection(RTCConfiguration(iceServers=[]))
    ch=pc.createDataChannel("actions")
    state=[0,0,0,time.monotonic()]
    canvas=Canvas()
    for kind in ["video","audio"]:
        if kind!=missing:
            pc.addTransceiver(Source(kind,state,canvas),direction="sendonly")
    journal,seen=[],set()
    rejected=dict(stale=0,duplicate=0,invalid=0)
    ready=asyncio.Event()
    ch.on("open",ready.set)
    @ch.on("message")
    def read(raw):
        r=json.loads(raw)
        kind=r.get("type")
        if not ((kind=="click" and (r.get("x"),r.get("y")) in SPOTS) or
                (kind=="key" and r.get("key")=="Enter")):
            rejected["invalid"]+=1
        elif r["rev"]!=state[0]:
            rejected["stale"]+=1
        elif r["rev"] in seen:
            rejected["duplicate"]+=1
        else:
            seen.add(r["rev"])
            canvas.apply(r,state[0],state[1])
            actual=(r["x"],r["y"]) if kind=="click" else r["key"]
            journal.append(dict(rev=r["rev"],type=kind,actual=actual,ms=round(1000*(time.monotonic()-state[3]))))
    sid=None
    try:
        await pc.setLocalDescription(await pc.createOffer())
        async with http.post(url+"/offer",json=dict(sdp=pc.localDescription.sdp,type="offer",batch=batch,injectTest=inject)) as r:
            r.raise_for_status()
            rem=await r.json()
        sid=rem["id"]
        await pc.setRemoteDescription(RTCSessionDescription(sdp=rem["sdp"],type=rem["type"]))
        await asyncio.wait_for(ready.wait(),timeout=8)
        await asyncio.sleep(.4)
        fixture=FIXTURE if missing is None else FIXTURE[:4]
        for i,(spot,code) in enumerate(fixture,1):
            state[:]=[i,spot,code,time.monotonic()]
            await asyncio.sleep(.65)
        async with http.get(url+"/stats/"+sid) as r:
            stats=await r.json()
        expected=[(i,"click" if code==1 else "key",SPOTS[spot] if code==1 else "Enter")
            for i,(spot,code) in enumerate(fixture,1) if missing is None and code and not (inject and i==2)]
        obs=[(a["rev"],a["type"],a["actual"]) for a in journal]
        return dict(batch=batch,injectTest=inject,missing=missing,exact=obs==expected,expected=len(expected),
             journal=journal,canvas_mutations=canvas.applied,rejected=rejected,stats=stats,median_ms=statistics.median([a["ms"] for a in journal]) if journal else None)
    finally:
        await pc.close()
        if sid:
            async with http.post(url+"/end/"+sid) as r:
                await r.read()

async def main(cfg):
    runner=web.AppRunner(app())
    await runner.setup()
    site=web.TCPSite(runner,"127.0.0.1",0)
    await site.start()
    url="http://127.0.0.1:"+str(runner.addresses[0][1])
    rows=[]
    try:
        async with ClientSession(headers={"Origin":url}) as http:
            tests=[(b,False,None) for _ in range(cfg.repeats) for b in (40,80,160)]
            tests += [(80,True,None),(40,False,"audio"),(40,False,"video")]
            for batch,inject,missing in tests:
                row=await trial(http,url,batch,inject,missing)
                rows.append(row)
                print(json.dumps(row),flush=True)
    finally:
        await runner.cleanup()
    Path(cfg.out).write_text(json.dumps(rows,indent=2)+"\n")
    for row in rows:
        assert row["exact"] and not row["stats"].get("worker_errors",0),row
        assert row["canvas_mutations"]==row["expected"],row
        missing=row["missing"]
        for kind in ("audio","video"):
            assert bool(row["stats"].get(kind+"_insert"))==(kind!=missing),row
        assert row["rejected"]==dict(stale=int(row["injectTest"]),duplicate=int(row["injectTest"]),invalid=int(row["injectTest"])),row
    print("PASS")

if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--repeats",type=int,default=1)
    arg.add_argument("--out",default="native-results.json")
    asyncio.run(main(arg.parse_args()))
