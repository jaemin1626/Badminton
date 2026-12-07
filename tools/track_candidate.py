"""지금 코드로 다시 만든 추적(data/generated/tmp/track/base/)으로 운영 후보 모델 만들기.
운영 모델(app/assets)은 건드리지 않고 data/generated/tmp/track/candidate/ 에 저장한다.

  state_model.pt : 사람 라벨 영상 14개 전부로 상태 모델 학습 (시드 3개 묶음, 운영과 같은 형식 · 증강 없음)
  serve_clf.json : '영상 하나 빼고' 낸 상태 확률(tools/exp_track_eval.py 가 만든 base14/P_<영상>.npy)로 만든 후보 특징으로 학습

  CUDA_VISIBLE_DEVICES=7 .venv/bin/python tools/track_candidate.py
평가: tools/exp_track_eval.py --cfgs base14 (영상 하나 빼고 14개). 운영에 넣을 때(팀장): 기존 파일 백업 → 복사 → 서버 재시작.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import exp_full as F  # noqa: E402
import aug_experiment as X  # noqa: E402
import exp_track as T  # noqa: E402
from serve_clf import auc, fit  # noqa: E402
from app import analysis as A, state_net as N  # noqa: E402

CFG = "base14"
CAND = T.OUT / "candidate"


def main():
    CAND.mkdir(parents=True, exist_ok=True)
    F.load = lambda vid: (T.source(vid)[0], A.load_tracks(T.OUT / CFG / f"{vid}.npz"))
    D = F.base_data()
    vids = [d["vid"] for d in D]
    print("학습 영상", len(D), vids, flush=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    models = []
    for s in range(3):
        t0 = time.time()
        m = X.train(D, dev, X.CONFIGS["base"], 1500, seed=s)
        models.append({k: v.detach().cpu() for k, v in m.state_dict().items()})
        print(f"  시드 {s} {time.time() - t0:.0f}초", flush=True)
    torch.save({"fin": int(D[0]["x"].shape[-1]), "ch": 64, "k": 4, "half": 1.2, "models": models, "videos": vids,
                "tracks": "지금 코드로 다시 추적 (data/generated/tmp/track/base)", "at": time.strftime("%Y-%m-%dT%H:%M:%S")},
               CAND / "state_model.pt")
    cache = {}
    C = [F.cands(d, A.Params(), cache) for d in D]
    Fe = [N.cand_feats(d["t"], np.load(T.OUT / CFG / f"P_{d['vid']}.npy"), c) for d, (c, _) in zip(D, C)]
    Y = [y for _, y in C]
    lovo = np.concatenate([N.clf_proba(Fe[i], fit(np.concatenate([Fe[j] for j in range(len(D)) if j != i]),
                                                  np.concatenate([Y[j] for j in range(len(D)) if j != i]))) for i in range(len(D))])
    ya = np.concatenate(Y)
    mu, sd, w, b = fit(np.concatenate(Fe), ya)
    lauc = round(float(auc(lovo, ya)), 4)
    (CAND / "serve_clf.json").write_text(json.dumps(
        {"names": N.CLF_NAMES, "mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "b": float(b), "videos": vids,
         "n": int(len(ya)), "n_fake": int(len(ya) - ya.sum()), "lovo_auc": lauc,
         "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"판별기: 후보 {len(ya)} (가짜 {int(len(ya) - ya.sum())}) · 영상 빼고 AUC {lauc}")
    print("저장", CAND)


if __name__ == "__main__":
    main()
