"""서브 후보 판별기: 규칙(find_serves)이 잡은 후보마다 진짜/가짜를 정답 라벨로 붙여 학습 → app/assets/serve_clf.json.

틀린 것도 배우게: 정답 서브와 짝이 맞은 후보 = 진짜, 안 맞은 후보(랠리 중 멈춤 · 쉬는 중 서 있기 등) = 가짜.
특징은 상태 모델 확률(서브·준비·앞뒤 랠리) + 규칙 단서 (app/state_net.cand_feats).
상태 모델 확률은 '그 영상을 빼고 학습한 모델'의 것을 써야 새 영상과 같은 조건이 된다 (외운 확률로 배우면 판별기가 확률만 믿음).

  .venv/bin/python tools/serve_clf.py --gpu cuda:0            # 영상 빼고 상태 모델 학습(영상 수 × 시드 3) → 판별기 검증 · 저장
  .venv/bin/python tools/serve_clf.py --probs 파일.npz         # 영상 빼고 낸 상태 확률(full_<영상> = [T,4])이 이미 있으면
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import state_model as SM4  # noqa: E402
import video_server_test as V  # noqa: E402
import video_train as T  # noqa: E402
from app import analysis as A  # noqa: E402
from app import state_net as N  # noqa: E402


def fit(X, y, l2=1.0, it=3000, lr=0.1):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd; w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(it):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        w -= lr * (Z.T @ (p - y) / len(y) + l2 * w / len(y)); b -= lr * (p - y).mean()
    return mu, sd, w, b


def auc(s, y):
    pos, neg = s[y == 1], s[y == 0]
    return ((pos[:, None] > neg[None]).sum() + .5 * (pos[:, None] == neg[None]).sum()) / max(1, len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", action="append", default=[])
    ap.add_argument("--gpu", default="cuda:0")
    ap.add_argument("--probs", default="", help="영상 빼고 낸 상태 확률 npz (full_<영상>)")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    SM4.POS_HALF = 1.2
    data = T.build(dict(s.split("=", 1) for s in a.tracks), ROOT / "data" / "video_train_cache.pkl")
    for v in data:
        v["marks"] = V.truth(v["vid"], v)
        v["x"], v["t"] = N.frame_feats(A.load_tracks(v["tr"]))
        v["y"] = SM4.labels4(v["t"], v["marks"])
    if a.probs:
        z = np.load(a.probs); P = {v["vid"]: z["full_" + v["vid"]] for v in data}
    else:
        import torch
        dev = torch.device(a.gpu if torch.cuda.is_available() else "cpu"); P = {}
        for v in data:
            t0 = time.time(); rest = [u for u in data if u["vid"] != v["vid"]]
            P[v["vid"]] = np.mean([SM4.predict(SM4.train(rest, dev, 1500, seed=s, k=4), v["x"], dev) for s in range(a.seeds)], 0)
            print(f"  상태 모델 (뺀 영상 {v['vid']}) {time.time() - t0:.0f}초", flush=True)
    F = {}
    for v in data:
        real = {k for _, k in V.match_events(v["marks"], v["cands"])}
        F[v["vid"]] = (N.cand_feats(v["t"], P[v["vid"]], v["cands"]), np.array([k in real for k in range(len(v["cands"]))], float))
    ya = np.concatenate([F[v["vid"]][1] for v in data])
    lovo = np.concatenate([N.clf_proba(F[v["vid"]][0], fit(np.concatenate([F[u["vid"]][0] for u in data if u is not v]),
                                                               np.concatenate([F[u["vid"]][1] for u in data if u is not v])))
                           for v in data])
    raw = np.concatenate([F[v["vid"]][0][:, 0] for v in data])
    print(f"후보 {len(ya)} (진짜 {int(ya.sum())} · 가짜 {int(len(ya) - ya.sum())})")
    print(f"진짜/가짜 가르기 AUC (영상 빼고): 상태 모델 서브 확률 {auc(raw, ya):.3f} → 판별기 {auc(lovo, ya):.3f}")
    mu, sd, w, b = fit(np.concatenate([F[v["vid"]][0] for v in data]), ya)
    print("무게:", " ".join(f"{n}{x:+.2f}" for n, x in zip(N.CLF_NAMES, w)))
    if not a.no_save:
        N.CLF.write_text(json.dumps({"names": N.CLF_NAMES, "mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "b": float(b),
                                     "videos": [v["vid"] for v in data], "n": int(len(ya)), "n_fake": int(len(ya) - ya.sum()),
                                     "lovo_auc": round(float(auc(lovo, ya)), 4), "at": time.strftime("%Y-%m-%dT%H:%M:%S")},
                                    ensure_ascii=False, indent=1), encoding="utf-8")
        print("저장", N.CLF)


if __name__ == "__main__":
    main()
