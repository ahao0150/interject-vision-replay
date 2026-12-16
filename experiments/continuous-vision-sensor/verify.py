"""Offline verifier for recorded wall-clock cues, cache growth and interventions."""
import argparse
import json
from pathlib import Path
from collections import Counter
from statistics import median

def click(x):
    return x.startswith("CLICK_")

def score(rows):
    counts=Counter(); per=Counter(); correct_schedule=Counter(); extra_pulses=Counter()
    lat=[]; lag=[]; flip_v=0; flip_s=0; equal_gate=0; future=0; swaps=0
    for c in rows:
        r=c["trace"]; by_frame={}; by_sensor={}; seen=set(); length=0
        assert len(r)==16
        target=["CLICK_"+"LR"[side^(sign<0)] for side,sign in zip(c["sides"],c["sensor"])]
        assert [c["expected"][t] for t in [6,14]]==target
        for i,x in enumerate(r):
            assert i==x["tick"] and x["decision_s"]<=x["emission_s"]
            inc=2
            for q in x["input"]:
                key=(q["kind"],q["source_tick"])
                assert key not in seen
                seen.add(key)
                assert q["arrived_s"]<=q["ready_s"]<=x["decision_s"]
                lag.append((x["decision_s"]-q["ready_s"])*1000)
                if q["kind"]=="frame":
                    assert q["blocks"]==4 and len(q["sha256"])==64
                    by_frame[q["source_tick"]]=(i,q)
                else:
                    assert q["kind"]=="sensor" and q["blocks"]==1
                    by_sensor[q["source_tick"]]=(i,q)
                inc+=q["blocks"]
            length+=inc
            assert length==x["cache"]
        assert sorted(by_frame)==[0,2,4,6,8,10,12,14]
        assert sorted(by_sensor)==[c["marks"][0],c["marks"][1]+8]
        correct_schedule["frame"]+=sum(i==t for t,(i,_) in by_frame.items())
        correct_schedule["sensor"]+=sum(i==t for t,(i,_) in by_sensor.items())
        assert r[6]["emission_s"]<by_frame[14][1]["arrived_s"]
        future+=1
        for t in (6,14):
            f=by_frame[t][1]
            lat.append((r[t]["emission_s"]-f["arrived_s"])*1000)
        pred={"wall_clock":[z["state"] for z in r]}
        pred.update({k:v["predicted"] for k,v in c["controls"].items()})
        for k, v in pred.items():
            per[k]+=sum(v[t]==y for t,y in zip((6,14),target))
            counts[k]+=sum(click(x) for x in v)
            extra_pulses[k]+=sum(click(x) for t,x in enumerate(v) if t not in (6,14))
        for t in (6,14):
            a=pred["live"][t]
            for key in ["swap_frames","flip_sensor"]:
                b=pred[key][t]; is_flip=click(a) and click(b) and b!=a
                if key=="swap_frames": flip_v+=is_flip
                else: flip_s+=is_flip
        assert c["delta"]<1e-4
    for a,b in zip(rows[::2],rows[1::2]):
        if a["case"]//2!=b["case"]//2: continue
        va={q["source_tick"]:q["sha256"] for d in a["trace"] for q in d["input"] if q["kind"]=="frame"}
        vb={q["source_tick"]:q["sha256"] for d in b["trace"] for q in d["input"] if q["kind"]=="frame"}
        assert a["sensor"]==b["sensor"]
        assert va[2]==vb[4] and va[4]==vb[2]
        assert all(va[t]==vb[t] for t in va if t not in (2,4))
        equal_gate+=1
        av,bv=a["trace"][6]["state"],b["trace"][6]["state"]
        swaps+=(av!=bv and click(av) and click(bv))
    return {
        "live_cases":len(rows), "target_actions":2*len(rows),
        "frame_injected":8*len(rows),"sensor_injected":2*len(rows),
        "on_nominal_tick":dict(correct_schedule),
        "action_correct_at_gate_against_original":dict(per),
        "total_clicks":dict(counts),"extra_clicks_outside_gate":dict(extra_pulses),
        "live_identical_gate_swapped_history_pairs":equal_gate,
        "live_first_action_flip_on_history_swap":swaps,
        "offline_flip_on_history_swap":flip_v,"offline_flip_on_sensor_flip":flip_s,
        "traces_first_action_tick_before_last_frame":future,
        "max_logit_delta":max(c["delta"] for c in rows),
        "median_ready_to_tick_ms":median(lag),"median_gate_capture_to_scheduled_output_ms":median(lat)
    }

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("trace",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    s=json.dumps(score(json.loads(a.trace.read_text())),indent=2)
    print(s)
    if a.out: a.out.write_text(s+"\n")

