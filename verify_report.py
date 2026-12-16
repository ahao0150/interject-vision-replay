"""Independent artifact checks for the CPU replay smoke experiment."""
import collections, json, sys
from pathlib import Path
r=json.loads(Path(sys.argv[1]).read_text())
paired=collections.defaultdict(dict)
for x in r["rows"]:
    assert x.get("opened") is not False
    k=(x["trial"],x["mode"])
    assert x["target"] not in paired[k]
    paired[k][x["target"]]=x
n=r["summary"]["requested"]
assert set(k[0] for k in paired)==set(range(n))
for i in range(n):
    for mode in ("live","no_frame","stale","opposite"):
        pair=paired[i,mode]
        assert set(pair)=={"L","R"}
        assert all(x["cache_before"]==26 for x in pair.values())
        assert all(x["cache_after"]==(27 if mode=="no_frame" else 51) for x in pair.values())
        if mode=="live":
            assert all(target==row["prediction"] for target,row in pair.items())
            assert all(row["max_logit_difference_vs_full"]<1e-4 for row in pair.values())
        elif mode=="opposite":
            assert all(target!=row["prediction"] and row["prediction"] in {"L","R"} for target,row in pair.items())
        else:
            assert len({x["prediction"] for x in pair.values()})==1, "Same pixels should not reveal random outcome"
print(f"PASS: {n} paired cached prefixes; causal, cache and control checks.")
