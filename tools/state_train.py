"""경기 상태 모델을 정답 라벨 영상 전부로 학습해 운영용으로 저장 (app/assets/state_model.pt).

검증은 tools/state_model.py (영상 하나씩 빼고). 여기서는 그 설정 그대로(상태 4개 · 서브 ±1.2초 · 1500 스텝)
시드 여러 개를 학습해 묶어 저장한다. 운영(app/state_net.py)은 묶음 평균 확률을 쓴다.

  .venv/bin/python tools/state_train.py [--tracks 영상=경로.npz] [--gpu cuda:0] [--seeds 3]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import state_model as SM4  # noqa: E402
import video_server_test as V  # noqa: E402
import video_train as T  # noqa: E402
from app import analysis as A  # noqa: E402
from app import state_net as N  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", action="append", default=[])
    ap.add_argument("--gpu", default="cuda:0")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--half", type=float, default=1.2)
    a = ap.parse_args()
    SM4.POS_HALF = a.half
    dev = torch.device(a.gpu if torch.cuda.is_available() else "cpu")
    data = T.build(dict(s.split("=", 1) for s in a.tracks), ROOT / "data" / "video_train_cache.pkl")
    vids = []
    for v in data:
        marks = V.truth(v["vid"], v)
        x, t = N.frame_feats(A.load_tracks(v["tr"]))
        vids.append({"vid": v["vid"], "x": x, "t": t, "y": SM4.labels4(t, marks)})
    print("학습 영상", len(vids), [v["vid"] for v in vids], flush=True)
    models = []
    for s in range(a.seeds):
        t0 = time.time()
        m = SM4.train(vids, dev, a.steps, seed=s, k=4)
        models.append({k: v.detach().cpu() for k, v in m.state_dict().items()})
        print(f"  시드 {s} {time.time() - t0:.0f}초", flush=True)
    N.MODEL.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"fin": int(vids[0]["x"].shape[-1]), "ch": 64, "k": 4, "half": a.half, "models": models,
                "videos": [v["vid"] for v in vids], "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, N.MODEL)
    print("저장", N.MODEL, f"{N.MODEL.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
