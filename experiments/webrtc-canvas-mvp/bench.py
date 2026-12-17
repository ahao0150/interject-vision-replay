import argparse, json, os, statistics
from pathlib import Path
from playwright.sync_api import sync_playwright
import subprocess, sys, time, urllib.request

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--chromium", default=os.getenv("CHROMIUM"))
    p.add_argument("--port",type=int,default=8765)
    p.add_argument("--loopback-headless",action="store_true",
        help="opt-in isolated Chromium mode for constrained test runners; never use for normal browsing")
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--out",default="results.json")
    cfg=p.parse_args()
    url=f"http://127.0.0.1:{cfg.port}"
    env=os.environ.copy()
    flags=["--autoplay-policy=no-user-gesture-required"]
    if cfg.loopback_headless:
        env["INTERJECT_LOOPBACK_ONLY"]="1"
        flags+=["--allow-loopback-in-peer-connection","--disable-features=WebRtcHideLocalIpsWithMdns",
                "--no-zygote","--single-process"]
    with subprocess.Popen([sys.executable,"server.py","--port",str(cfg.port)],env=env) as server:
        try:
            for _ in range(60):
                if server.poll() is not None: raise RuntimeError("Server exited")
                try:
                    urllib.request.urlopen(url,timeout=.3).close(); break
                except OSError: time.sleep(.1)
            results=[]
            with sync_playwright() as p:
                browser=p.chromium.launch(executable_path=cfg.chromium,
                    args=flags)
                page=browser.new_page()
                page.goto(url)
                for batch,inject in [(b,False) for _ in range(cfg.repeats) for b in (40,80,160)]+[(80,True)]:
                    if batch==40 and not inject:
                        page.select_option("#batch",str(batch))
                        page.click("#start")
                        page.wait_for_function("document.querySelector('#out').textContent.startsWith('{')",timeout=20000)
                        row=json.loads(page.locator("#out").inner_text())
                    else:
                        row=page.evaluate("opts => window.runFixture(opts)",dict(batch=batch,injectTest=inject))
                    lat=[i["ms"] for i in row["journal"]]
                    row["median_ms"]=statistics.median(lat) if lat else None
                    results.append(row)
                    print(json.dumps(row),flush=True)
            Path(cfg.out).write_text(json.dumps(results,indent=2)+"\n")
            for row in results:
                assert row["exact"],row
                assert row["canvasMutations"]==row["expected"],row
                assert row["stats"].get("audio_insert",0)>0 and row["stats"].get("video_insert",0)>0,row
                assert not row["stats"].get("worker_errors",0),row
                assert row["rejected"]==dict(stale=int(row["injectTest"]),duplicate=int(row["injectTest"]),invalid=int(row["injectTest"])),row
            print("PASS",flush=True)
        finally:
            server.terminate()

if __name__=="__main__":
    main()
