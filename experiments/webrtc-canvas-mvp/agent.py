"""Replace FixtureAgent with an offline model adapter; never emits OS input."""
from dataclasses import dataclass
from typing import Literal
import av
import numpy as np

@dataclass(frozen=True)
class Media:
    kind: Literal["video", "audio"]
    frame: av.VideoFrame | av.AudioFrame
    pts_s: float | None
    arrival_s: float  # Same monotonic server clock for both tracks.

@dataclass(frozen=True)
class Batch:
    events: tuple[Media, ...]  # in server receive order; preserve both tracks
    now_s: float

@dataclass(frozen=True)
class Click:
    rev: int
    x: int
    y: int

@dataclass(frozen=True)
class Key:
    rev: int
    key: str = "Enter"

FREQS = np.array([400, 550, 700, 850, 1000, 1150, 1300, 1450])
SPOTS = ((80,80), (240,80), (80,160), (240,160))

def video_tag(frame):
    gray = frame.to_ndarray(format="gray")
    if gray.shape != (240, 320):
        return None
    values = [gray[12:24, 16+i*30:28+i*30].mean() for i in range(8)]
    if not all(v <= 65 or v >= 190 for v in values):
        return None
    bits = [int(v > 128) for v in values]
    if bits[:2] != [1,0]:
        return None
    rev = sum(bits[2+i] << i for i in range(4))
    target = bits[6] + 2*bits[7]
    return (rev, target) if rev else None

def audio_tag(frame):
    raw = frame.to_ndarray()
    if frame.format.is_planar:
        x = raw[0].astype(np.float64)
    else:
        x = raw.reshape(-1, len(frame.layout.channels))[:,0].astype(np.float64)
    if np.sqrt(np.mean(x*x)) < 100:  # Opus decoder returns s16
        return None
    t = np.arange(len(x)) / frame.sample_rate
    scores = np.abs(np.exp(-2j*np.pi*FREQS[:,None]*t) @ (x*np.hanning(len(x))))
    ranked = np.argsort(scores)
    return int(ranked[-1]) if scores[ranked[-1]] > 3*scores[ranked[-2]] else None

class FixtureAgent:
    """State per session. RGB/PCM are real decoded media, not descriptions."""
    def __init__(self):
        self.video = None
        self.audio = None

    async def decide(self, batch: Batch) -> Click | Key | None:
        for event in batch.events:
            if event.kind == "video":
                tag = video_tag(event.frame)
                if tag is not None:
                    self.video = event.arrival_s, tag
            else:
                tag = audio_tag(event.frame)
                if tag is not None:
                    self.audio = event.arrival_s, tag
        if self.video is None or self.audio is None:
            return None
        at_v, (rev, target) = self.video
        at_a, code = self.audio
        if batch.now_s - min(at_a, at_v) > .24 or abs(at_v - at_a) > .16:
            return None
        cmd = code % 4
        if code // 4 != rev % 2 or cmd not in (1,2):
            return None
        return Click(rev, *SPOTS[target]) if cmd == 1 else Key(rev)
