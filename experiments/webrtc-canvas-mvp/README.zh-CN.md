# Interject 最小 WebRTC 画布原型

**画布视频和合成音频分别走 WebRTC RTP；服务端解码后小批送给 Agent；点击与 Enter 通过独立 DataChannel 回来，只改变测试画布。** 不采集屏幕、麦克风、摄像头，也不会控制电脑。默认没有模型、GPU、密钥和外部服务。

## 复跑

建议 Python 3.12：

```bash
python -m pip install -r requirements.txt
python server.py
```

用 Chrome / Edge 打开 http://127.0.0.1:8765，点「运行测试」。动作会在画布上高亮，下方记录真实送达的动作和音视频计数。画面和音频均为合成夹具，音频不接扬声器。

无需浏览器的真实编解码、回传及像素验证：

```bash
python native_bench.py
```

## 社区接模型的入口

读 `agent.py` 里的 `Media / Batch / Click / Key`。每个连接创建一个 Agent，`async decide(batch)` 能拿到实际像素帧、PCM 及时间戳，按需自行维护上下文并返回动作：

```bash
python server.py --agent my_agent:Agent
```

两条轨道的 PTS 不能直接互比；服务端给的是单轨 PTS 加统一到达时钟。动作附带画布版本；前后端都检查类型、版本或坐标，客户端拒绝过期和重复动作。推理较慢时应放到工作线程/进程，接收队列有上限，过载会丢旧待处理帧并记数。**这个版不声称实现在线模型 KV**。HTTP 仅供本地信令和测量；本机使用，不对公网部署。
