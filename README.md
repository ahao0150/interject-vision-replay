# Interject Vision Replay / 视觉插话最小验证

CPU-only proof of concept: a tiny causal vision transformer emits an action, receives a synthetic response frame, then appends visual embeddings to its existing KV cache before choosing its next action. This is not a Skydive implementation or speed benchmark.

一个可跑在 CPU 上的独立参考实现：让小型视觉 Transformer 先输出动作，再把模拟器因该动作放出的画面接入原来的解码缓存。不是 Skydive 的内部实现，不依赖任何商业 API，不控制真实桌面。

## V3：真实 WebRTC 音视频与画布指令闭环

[查看 MVP 源码、运行步骤和测试日志](experiments/webrtc-canvas-mvp/)

画布视频和合成音频分轨上行，服务端解码后分批送给可替换 Agent，独立 DataChannel 把点击和 Enter 送回测试画布。实测 Chromium 三档累计 **27/27** 个正常动作正确并改变画布像素。故障注入中，过期、重复和非法指令均被拒绝；无浏览器测试还验证了缺任一轨时不会出动作。

本版默认使用确定性测试 Agent，不采集桌面或麦克风，不接真实模型或在线 KV。社区可通过 `--agent 模块:类` 替换 Agent，无需重写传输层。

*V3 ships a real WebRTC loopback with separate video and audio tracks, decoded media batches, and a canvas-only action channel. An interchangeable agent interface is provided; the default is a deterministic fixture, not a deployed model.*

## V1 视频：《让画面插个话》

[![《让画面插个话》视频封面，点击下载 MP4](docs/interject-cover.jpg)](https://raw.githubusercontent.com/ahao0150/interject-vision-replay/main/docs/interject-vision-replay.mp4)

[下载介绍视频（MP4）](https://raw.githubusercontent.com/ahao0150/interject-vision-replay/main/docs/interject-vision-replay.mp4) · 普通话旁白，内嵌字幕。这段视频介绍 V1 单帧验证及后续设想，V2 的数据见下文。

## 从文字插话到视觉插话

这个猜想来自旧仓库 [Interject（插话）](https://github.com/ahao0150/interject)（[中文说明](https://github.com/ahao0150/interject/blob/master/README.zh-CN.md)）。旧原型让用户在模型还在写的时候提交一段文字，等到句子边界再追加到当前解码序列，复用已计算的 KV 前缀。

新实验换掉的是输入：模型先输出动作，模拟器再送来动作后的画面。我们想验证的是，能不能沿着同一条解码序列接收新视觉信息，并据此改变下一步动作。V1 在合成任务上做到了；后续 V2 验证了独立合成帧流和感应器，两个版本都没有验证真实桌面或延迟收益。

*This builds on [Interject](https://github.com/ahao0150/interject), a text interruption prototype that appends input during generation while reusing the cached prefix. This benchmark tests action-conditioned visual input instead of user text.*

## V2：连续全帧＋独立感应器

[查看 V2 的代码、权重、逐步日志和复现说明](experiments/continuous-vision-sensor/)

V1 在模型输出动作后才注入一张模拟反馈图。V2 由两条独立的时钟线程持续产生图像和感应器读数。所有到达的帧与读数陆续追加到同一条 KV；模型按短时间片更新任务状态，两次动作之间不清空缓存。

| V2 对照 | 结果 |
| --- | --- |
| 全帧＋感应器（16 条流，目标采样 5 FPS） | 32/32 次动作正确 |
| 抹去历史闪灯，只保留动作提示（离线） | 16/32 次正确 |
| 动作提示帧与感应器相同，只交换先后闪灯 | 8/8 对在实时回放中改变首个动作 |
| 仅翻转感应器读数（离线） | 32/32 次动作翻转 |

这是专门训练的 CPU 小模型和合成任务。它验证了跨帧信息与感应器共同影响动作，没有验证真实桌面、通用模型效果或提速，也不是 Skydive 的实现。

## V1：动作后单帧注入

### Run

Python 3.10–3.12。使用 PyTorch 2.6 CPU、NumPy、Pillow：

```sh
python -m venv .venv
. .venv/bin/activate                      # Windows: .venv\Scripts\activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install numpy pillow
python demo.py --steps 300 --trials 20 --out run
```

训练数据和评估画面由不同随机种子生成。训练只教模型这项合成任务，不能把结果外推到预训练 VLM 或真实 UI。

### What is tested

1. 模拟器提前绘好初始帧和两张可能的结果帧。模型用初始帧做前缀，然后贪心输出 `OPEN`。没有这个动作，模拟器不会释放结果帧。
2. 同一前缀在动作输出后才配对验证左右两种结果。只有像素进入视觉编码器；左右标签不拼进模型输入。48×32 画面经 8×8 patch 投影成 24 个视觉块。
3. 将视觉块和决策标记追加到原有的因果 KV，再读模型贪心输出的左/右动作。正确帧、无新帧、旧帧、对调帧都从同一个已缓存前缀继续。每个分支之间没有串写。
4. 另用整段重算做数值对照。整段重算不能参与流式分支决策，只用于比较最后位置的 logits。
5. `report.json` 记录每次预测、目标、原有和追加后的缓存长度，以及全量重算误差；初始帧与结果帧也一并保存。

### 适配大模型时要换什么

保留模拟器、注入时点和对照组；把像素投影换成 VLM 本身支持的视觉编码器与模态投影，把 `Block.forward` 的增量 KV 通道换成对应推理后端。每个分支按自己的位置、掩码及缓存追加视觉向量，不要把另一个已分叉会话的 KV 当作本分支历史。普通只能重发 messages 的 API 无法验证这个层次。可参照 [SmolVLM 的开源模型接口](https://huggingface.co/docs/transformers/v4.53.1/model_doc/smolvlm)，本项目尚未接入或测试 SmolVLM。

边界：该实验只证明 **同一解码序列在动作 token 边界继续接收视觉，再生成动作**。没有测试正在执行的单个 GPU 解码 kernel 能否中断，也不证明持续视频吞吐、多人分叉、通用桌面能力或任何加速倍数。

### V1 云端 CPU 实测

Python 3.12 / PyTorch 2.6.0+cpu / NumPy 2.3.5 / Pillow 13.0.0。模型 54,822 参数。20 个相同前缀，各配对测试左右两种反馈，记录如下：

| 反馈条件 | 贪心命中 |
|---|---:|
| 动作后注入正确的视觉块 | 40/40 |
| 不注入新画面 | 20/40 |
| 注入动作发生前的旧帧 | 20/40 |
| 注入目标相反的画面 | 0/40 |

同一缓存前缀下，20/20 组都随两张不同的结果图切换了动作。缓存沿相同的因果序列从 26 位置增长到 51（24 个视觉块 + 1 决策标记）。增量和整段重算的最后位置 logits 最大绝对差为 1.43e-6。40 个判断是 20 个成对前缀，不是 40 个独立任务。

独立检查：`python verify_report.py run/report.json`。
