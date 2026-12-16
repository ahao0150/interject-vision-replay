# Interject：连续全帧、异步感应器、同一 KV

这是一个 CPU 合成实验，不是 Skydive 的复刻。此前只在动作边界取最新一帧；这里收到的每帧和感应器读数都编码后追加到连续 KV，解码器在固定时间片逐次生成一个状态或动作 token，继续收事件，无需重新发历史。两路输入由独立的时钟线程产生，经本机线程队列传输；没有外部 API、真实传感器、网络视频或鼠标。

## 实验

- 每条流采样 8 帧，目标 5 FPS。两轮均先后闪过左右灯，然后出现无方向线索的蓝条动作提示。下一次动作由**先亮的一侧和感应器**共同决定：正向读数按先亮侧，负向读数按另一侧。两次标量依照独立事件表出现，时间位置在合法槽中交替，输入只有数值，没有目标文本。
- 图像 patch 与标量进两套投影。每 100 ms 一次消费已到齐的事件，逐次追加每帧的 4 个向量、每个感应器的 1 个向量。解码器将上一步自己贪心生成的 token 作为下一个增量输入。WAIT 与 MEM 状态不外发，CLICK 才是应用动作。没有将 CLICK 输出反过来触发采集。
- MEM_L / MEM_R 是训练显式定义的状态标签，相当于任务专用的工作状态，不是自然语言思维链，也不证明训练好的通用模型能直接这样工作。
- 16 条现场时钟回放，覆盖两轮灯光顺序与感应器方向的全部组合。相邻配对只交换首轮两个闪灯帧，其他帧和两次感应器完全不变。另有同模型离线对照：遮去历史闪灯（保留相同位置与动作提示）、交换闪灯顺序、反转感应器、将感应器置中、去掉提示。
- 记录每帧和感应器入队时点、每轮取用、每次 token 输出、缓存长度，以及动作点增量与全量重算的 logits 最大误差。校验逐步检查已缓存前缀没有改变。绝对延迟包含人为设置的 50 ms 相位，不能用于大模型或真实桌面的速度推断。

## 原理参考

- [VideoLLM-online / LIVE](https://arxiv.org/abs/2406.11816)：训练模型面向在线输入，支持持续缓存与帧间响应。
- [LyraV / Don't Pause](https://arxiv.org/abs/2606.06991)：把生成拆成帧间短预算，用控制器决定继续输出、开始回应或保持静默。这里用固定 1 token 调度，不复制其控制器和速率预测器。
- [OpenAI Skydive](https://openai.com/index/meet-skydive/)：官方描述流式音视频与优化后的推理和连接栈，未公开足以确认具体 KV 更新方式的细节。

## 复现

Python 3.12，PyTorch 2.6.0 CPU，NumPy，Pillow。

    python -m venv .venv
    . .venv/bin/activate
    pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
    pip install numpy==2.5.5 pillow==13.0.0
    python continuous.py --out rerun --load run/weights.pt
    python verify.py rerun/trace.json
    python verify.py run/trace.json

去掉 --load 从随机初始化训练。CPU 负载可能让事件晚一个 tick，日志保留匹配的实际时间，并不假定采样严格准时。

