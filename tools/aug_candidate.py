"""증강(all) 후보 모델 만들기 — 운영 모델(app/assets)은 건드리지 않고 data/generated/tmp/aug/candidate/ 에 저장.

  state_model.pt : tools/aug_experiment 의 'all' 증강으로 추적 있는 정답 영상 전부 학습 (시드 3개 묶음, 운영과 같은 형식)
  serve_clf.json : '영상 하나 빼고' 낸 all 상태 확률(probs_all.npz)로 만든 후보 특징으로 학습 (tools/serve_clf.py 와 같은 방식)

  .venv/bin/python tools/aug_candidate.py --gpu cuda:7
운영에 넣을 때(팀장): 기존 파일 백업 → 이 두 파일을 app/assets 로 복사 → 서버 재시작.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import aug_experiment as X  # noqa: E402
from serve_clf import auc  # noqa: E402
from app import state_net as N  # noqa: E402

CAND = X.OUT / "candidate"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="cuda:7")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--config", default="all")
    ap.add_argument("--probs", default=str(X.OUT / "probs_all.npz"), help="영상 하나 빼고 낸 같은 설정 상태 확률")
    ap.add_argument("--out", default=str(CAND), help="저장 폴더")
    ap.add_argument("--exclude", default="", help="학습에서 뺄 영상 (쉼표)")
    ap.add_argument("--with-lab", action="store_true", help="정식 분석 없는 라벨 영상(lab/)도 씀")
    a = ap.parse_args()
    X.T.USE_LAB = a.with_lab
    ex = set(filter(None, a.exclude.split(",")))
    run(a, [v for v in X.load_data() if v["vid"] not in ex])


def run(a, data):
    CAND = Path(a.out)
    CAND.mkdir(parents=True, exist_ok=True)
    aug = X.CONFIGS[a.config]
    vids = [v["vid"] for v in data]
    print("학습 영상", len(data), vids, flush=True)

    # 1) 상태 모델 (전체 영상)
    dev = torch.device(a.gpu if torch.cuda.is_available() else "cpu")
    models = []
    for s in range(a.seeds):
        t0 = time.time()
        m = X.train(data, dev, aug, a.steps, seed=s)
        models.append({k: v.detach().cpu() for k, v in m.state_dict().items()})
        print(f"  시드 {s} {time.time() - t0:.0f}초", flush=True)
    torch.save({"fin": int(data[0]["x"].shape[-1]), "ch": 64, "k": 4, "half": 1.2, "models": models, "videos": vids,
                "aug": {a.config: aug}, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, CAND / "state_model.pt")

    # 2) 서브 판별기 (영상 빼고 낸 확률로 만든 특징)
    z = np.load(a.probs)
    F = [N.cand_feats(v["t"], z[v["vid"]], v["cands"]) for v in data]
    Y = [v["real"] for v in data]
    lovo = np.concatenate([N.clf_proba(F[i], X.clf_fit(np.concatenate([F[j] for j in range(len(F)) if j != i]),
                                                        np.concatenate([Y[j] for j in range(len(F)) if j != i])))
                           for i in range(len(F))])
    ya = np.concatenate(Y)
    mu, sd, w, b = X.clf_fit(np.concatenate(F), ya)
    lauc = round(float(auc(lovo, ya)), 4)
    (CAND / "serve_clf.json").write_text(json.dumps(
        {"names": N.CLF_NAMES, "mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "b": float(b), "videos": vids,
         "n": int(len(ya)), "n_fake": int(len(ya) - ya.sum()), "lovo_auc": lauc, "aug": {a.config: aug},
         "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"판별기: 후보 {len(ya)} (가짜 {int(len(ya) - ya.sum())}) · 영상 빼고 AUC {lauc}")
    print("저장", CAND)


if __name__ == "__main__":
    main()
