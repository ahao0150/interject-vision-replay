# Verified locally

- **Chromium → Python:** real browser CanvasCapture video and Web Audio track upstream. The 40 ms case was started via the visible button. At 40/80/160 ms the response channel applied 9/9/9 expected actions, all verified with pixel samples, no extras. The injected failure case applied 8 valid actions and rejected one stale, one duplicate and one unknown command.
- **Python → Python:** two real endpoints; exact same action totals and fault rejections, with checked canvas pixel mutations. Missing-audio and missing-video runs independently produced no actions despite receiving the other track. JSON logs are included.
- **Protocol:** `python -m unittest test_protocol.py` checks valid envelopes and rejection of unsupported keys and invalid coordinates/revisions.
- **Scope:** local loopback only. This is not a benchmark of public internet paths, operating systems, model quality or GPU performance. Standard Chrome/Edge outside the test host was not independently exercised.

The cloud browser test process used the opt-in isolated loopback mode to work around the runner's restricted network-interface discovery:

```bash
python bench.py --loopback-headless --chromium /path/to/chromium
```

That flag is for a disposable local testing instance only. You do not need to change your normal browser settings to try the manual localhost demo. The JSON tracks scenario-start-to-action timings including the fixture's deliberate 90 ms wait, not network RTT.
