import argparse, asyncio, importlib, json, os, time
from collections import Counter, deque
from pathlib import Path
from itertools import count
from aiohttp import web
from aiortc import RTCPeerConnection, RTCConfiguration, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
import aioice.ice

# This fixture is deliberately localhost-only; advertise no LAN candidates.
def local_candidates(use_ipv4, use_ipv6):
    return ["127.0.0.1"] if use_ipv4 else []

if os.environ.get("INTERJECT_LOOPBACK_ONLY") == "1":
    aioice.ice.get_host_addresses = local_candidates
import numpy as np
from agent import Batch, Click, Key, Media, FixtureAgent, SPOTS

ROOT = Path(__file__).resolve().parent
class Session:
    def __init__(self, ms, delay, inject_test, factory):
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.pending = {k:deque(maxlen=32) for k in ("audio","video")}
        self.history = deque(maxlen=128)
        self.tasks = set()
        self.count = Counter()
        self.sent = set()
        self.ch = None
        self.ms, self.delay = ms, delay
        self.inject_test = inject_test
        self.agent = factory()
        self.queue_age = deque(maxlen=4096)
        self.closed = False
        self.pc.on("track",lambda track: self.spawn(self.recv(track)))
        self.pc.on("datachannel",self.channel)
        self.spawn(self.loop())

    def spawn(self, coro):
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        def done(task):
            self.tasks.discard(task)
            if not task.cancelled() and task.exception():
                self.count["worker_errors"] += 1
                print(repr(task.exception()), flush=True)
        task.add_done_callback(done)

    def channel(self, ch):
        if ch.label != "actions" or self.ch is not None:
            ch.close()
        else:
            self.ch = ch

    async def recv(self, track):
        try:
            while True:
                frame = await track.recv()   # RTP codec decoding happens inside aiortc
                q = self.pending[track.kind]
                if len(q) == q.maxlen:
                    self.count["queue_drops"] += 1
                q.append((time.monotonic(), frame))
                self.count[track.kind+"_rx"] += 1
        except MediaStreamError:
            pass

    async def loop(self):
        while True:
            await asyncio.sleep(self.ms/1000)
            batch_time = time.monotonic()
            events=[]
            for kind,q in self.pending.items():
                while q:
                    at,frame=q.popleft()
                    self.queue_age.append((batch_time-at)*1000)
                    pts=float(frame.pts*frame.time_base) if frame.pts is not None and frame.time_base else None
                    events.append(Media(kind,frame,pts,at))
                    self.count[kind+"_insert"]+=1
            if not events:
                continue
            events.sort(key=lambda e:e.arrival_s)
            self.history.extend((e.kind,e.pts_s,e.arrival_s) for e in events)
            self.count["batches"]+=1
            action=await self.agent.decide(Batch(tuple(events),batch_time))
            message=validate_action(action)
            if action is None:
                continue
            if not message:
                self.count["invalid_agent_actions"]+=1
                continue
            rev=message["rev"]
            if self.ch is None or self.ch.readyState!="open" or rev in self.sent:
                continue
            if self.ch.bufferedAmount > 4096:
                self.count["action_backpressure_drops"]+=1
                continue
            self.sent.add(rev)
            if self.inject_test and rev == 2:
                self.spawn(self.send(message, self.delay/1000))
            else:
                await self.send(message,0)

    async def send(self, msg, delay):
        if delay:
            await asyncio.sleep(delay)
        if self.ch and self.ch.readyState=="open":
            self.ch.send(json.dumps(msg,separators=(",",":")))
            self.count["actions_sent"] += 1
            if self.inject_test and msg["rev"]==1:
                self.ch.send(json.dumps(msg))
                self.ch.send(json.dumps(dict(rev=1, type="unknown")))
                self.count["test_messages_sent"] += 2

    async def close(self):
        if not self.closed:
            self.closed = True
            pending = list(self.tasks)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            await self.pc.close()

def validate_action(action):
    if not isinstance(action, (Click, Key)) or type(action.rev) is not int or not 1<=action.rev<=15:
        return None
    if isinstance(action, Click) and type(action.x) is int and type(action.y) is int and (action.x, action.y) in SPOTS:
        return dict(type="click",rev=action.rev,x=action.x,y=action.y)
    if isinstance(action, Key) and action.key=="Enter":
        return dict(type="key",rev=action.rev,key="Enter")
    return None

async def index(req):
    return web.FileResponse(ROOT/"index.html")

async def offer(req):
    if req.headers.get("Origin") != "http://"+req.host:
        raise web.HTTPForbidden()
    b = await req.json()
    if not isinstance(b,dict):
        raise web.HTTPBadRequest()
    ms = b.get("batch",40)
    if ms not in (40,80,160) or b.get("type")!="offer":
        raise web.HTTPBadRequest()
    if len(req.app["sessions"]) >= 8:
        raise web.HTTPServiceUnavailable()
    s = Session(ms,850,b.get("injectTest") is True,req.app["factory"])
    try:
        await s.pc.setRemoteDescription(RTCSessionDescription(sdp=b["sdp"],type="offer"))
        await s.pc.setLocalDescription(await s.pc.createAnswer())
    except Exception:
        await s.close()
        raise web.HTTPBadRequest(text="Invalid WebRTC offer")
    sid = next(req.app["next_id"])
    req.app["sessions"][str(sid)] = s
    return web.json_response(dict(id=str(sid),sdp=s.pc.localDescription.sdp,type="answer"))

async def stats(req):
    s = req.app["sessions"][req.match_info["id"]]
    q = s.queue_age
    return web.json_response(dict(s.count,queue_ms_p50=round(float(np.percentile(q,50)),1) if q else None,
        queue_ms_p95=round(float(np.percentile(q,95)),1) if q else None, history_items=len(s.history)))

async def end(req):
    if req.headers.get("Origin") != "http://"+req.host:
        raise web.HTTPForbidden()
    s = req.app["sessions"].pop(req.match_info["id"],None)
    if s:
        await s.close()
    return web.json_response({"closed":bool(s)})

async def cleanup(app):
    await asyncio.gather(*(s.close() for s in app["sessions"].values()))

def app(factory=FixtureAgent):
    a = web.Application(client_max_size=131072)
    a["sessions"], a["next_id"], a["factory"] = {}, count(), factory
    a.add_routes([web.get("/",index),web.post("/offer",offer),web.get("/stats/{id}",stats),web.post("/end/{id}",end)])
    a.on_shutdown.append(cleanup)
    return a

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--agent", help="local Python module:Factory; default: agent:FixtureAgent")
    args=parser.parse_args()
    factory=FixtureAgent
    if args.agent:
        module, sep, name=args.agent.partition(":")
        if not sep or not name:parser.error("--agent requires module:Factory")
        factory=getattr(importlib.import_module(module),name)
    web.run_app(app(factory),host="127.0.0.1",port=args.port)

