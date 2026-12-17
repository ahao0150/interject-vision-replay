# Interject: canvas-only WebRTC MVP

A small, localhost-only reference for streaming observations to a model adapter and receiving typed canvas actions. **No desktop control, camera, microphone, screen capture, or model credentials.** 中文说明见 [README.zh-CN.md](README.zh-CN.md).

```text
Canvas 320×240 @ 30 FPS ── video RTP ─┐
Web Audio oscillator ──── audio RTP ──┴── aiortc decode → bounded microbatch → agent.py
Canvas reducer plus revision guard ← RTCDataChannel("actions") ← Click / Enter
```

## Run

Python 3.12 recommended. No model download.

```bash
python -m pip install -r requirements.txt
python server.py
```

Open **http://127.0.0.1:8765** in Chrome or Edge, press **运行测试**, and watch the canvas. Four targets are on the canvas. The action overlay shows a received click or Enter; the JSON below the canvas shows the complete log and both tracks' event counts. The simulated audio tone is not routed to speakers.

Run the real RTP/SCTP smoke test without a browser:

```bash
python native_bench.py
```

Optional automated browser smoke:

```bash
python -m pip install -r requirements-test.txt
python -m playwright install chromium --only-shell
python bench.py
```

## Plug in a model

Implement `async decide(self, batch: Batch) -> Click | Key | None` with the types in `agent.py`, then run `python server.py --agent my_agent:Agent`. The Python module must be local and is selected by the operator, not the client. One agent instance is allocated per connection. Avoid blocking the event loop: move heavyweight synchronous inference to a worker or use an async local model service. Keep model history per connection; the server's debug trace stores metadata only.

- A batch contains **decoded AV frames**, not JPEG uploads, transcripts, or semantic labels. Video exposes `event.frame.to_ndarray(format="rgb24")`; audio exposes `event.frame.to_ndarray()` with the frame's sample rate, sample format and channel layout. Convert/reblock PCM as appropriate for your model.
- `pts_s` is each track's own timestamp, not a cross-track global clock. `arrival_s` is the server's shared monotonic receive time. Arrival order is not capture order; a real multimodal adapter should timestamp and align its history appropriately.
- The demo agent uses a visible binary tag (revision and target) and the audio tone to choose the action. It is a deterministic, auditable transport fixture, not a vision or speech model.
- The response channel permits only revision-tagged clicks on the four canvas targets and Enter. The client rejects stale/duplicate/unknown actions and never dispatches OS or global DOM input. The synthetic fault probe can inject invalid messages to test the guard.
- Receiving continues while a decision is pending, with bounded per-track queues. Older pending input may be dropped if the adapter falls behind; counters expose it. This does not implement model KV or guarantee that every frame is retained by a model.
- HTTP handles same-origin SDP signaling, diagnostics and session teardown, not live media or actions. No STUN/TURN or remote authentication. Do not expose this demo to the internet.

## What the native gate asserts

It uses two genuine aiortc endpoints, sends synthetic media over WebRTC, then applies returned actions to a NumPy pixel canvas. Each accepted action must change pixels. It verifies both tracks arrive, the fixture's exact click/Enter sequence, no extra actions, independent silence when either track is missing, and rejection of late, duplicate and unknown commands. It does not validate model quality.
