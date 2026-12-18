"""화면 전체 이미지 특징 (DINOv2 ViT-S/14 CLS 384차원) — 경기 상태 모델(이미지 쪽) 입력.

영상마다 1초에 FPS장, 원본과 좌우 반전 둘 다 뽑아 <영상 폴더>/scene.npz (t, emb, emb_flip) 로 캐시한다.
DINOv2: Apache 2.0 (facebookresearch/dinov2). 처음 한 번 torch.hub 로 내려받아 ~/.cache/torch/hub 에 둔다.
"""
from __future__ import annotations

import os
import threading
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

FPS = 3.0
H, W = 224, 392            # 14의 배수, 16:9 비슷하게
BATCH = 64
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
_lock = threading.Lock()


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if os.environ.get("BADMINTON_REQUIRE_GPU") == "1":
        raise RuntimeError("GPU 추론이 설정됐지만 CUDA GPU를 사용할 수 없어요")
    return torch.device("cpu")


@lru_cache(maxsize=1)
def model():
    dev = device()
    m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).to(dev).eval()
    return m.half() if dev.type == "cuda" else m


def frames(path: str):
    """영상 → (초, 정규화한 이미지 [3,H,W]) 를 1초에 FPS장"""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = fps / FPS; nxt = 0.0; i = 0
    try:
        while True:
            if i + 1 < nxt:
                if not cap.grab():
                    break
                i += 1; continue
            ok, img = cap.read()
            if not ok:
                break
            if i >= nxt - 0.5:
                x = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0
                yield i / fps, ((x - MEAN) / STD).transpose(2, 0, 1), (i / n if n else 0.0)
                nxt += step
            i += 1
    finally:
        cap.release()


@torch.no_grad()
def embed(path: str, prog=None, stop=None) -> dict:
    """영상 → {t [N], emb [N,384], emb_flip [N,384]}"""
    with _lock:   # GPU 메모리 · 모델 공유
        m = model(); dev = device()
        dt = torch.float16 if dev.type == "cuda" else torch.float32
        ts, E, EF, buf = [], [], [], []

        def flush():
            x = torch.tensor(np.stack(buf), device=dev, dtype=dt)
            E.append(m(x).float().cpu().numpy()); EF.append(m(torch.flip(x, [3])).float().cpu().numpy()); buf.clear()
        for t, x, p in frames(path):
            if stop is not None and stop.is_set():
                raise RuntimeError("멈춤")
            ts.append(t); buf.append(x)
            if len(buf) == BATCH:
                flush()
                if prog:
                    prog(p)
        if buf:
            flush()
    z = lambda L: np.concatenate(L).astype(np.float16) if L else np.zeros((0, 384), np.float16)
    return {"t": np.array(ts, np.float32), "emb": z(E), "emb_flip": z(EF)}


def load_or_embed(path: str, cache: Path, prog=None, stop=None) -> dict:
    if cache.exists():
        s = np.load(cache)
        return {k: s[k] for k in ("t", "emb", "emb_flip")}
    s = embed(path, prog, stop)
    np.savez_compressed(cache, **s)
    return s
