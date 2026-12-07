"""추적 규칙 실험 채점: tools/exp_track.py 로 만든 추적(data/generated/tmp/track/<cfg>/<vid>.npz)마다
사람 라벨 영상 13개로 '영상 하나 빼고' 상태 모델 학습(시드 3) → 후보 → 판별기(영상 빼고) → 점수 계산 → 맞음/놓침/가짜/서버.
운영·라벨 파일은 읽기만 한다.

  CUDA_VISIBLE_DEVICES=7 .venv/bin/python tools/exp_track_eval.py --cfgs base,re,lore,lorebs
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
import exp_full as F  # noqa: E402
import aug_experiment as X  # noqa: E402
import state_model as SM4  # noqa: E402
import exp_track as T  # noqa: E402
from serve_clf import fit  # noqa: E402
from app import analysis as A, state_net as N  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfgs", default="base")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    res = {}
    out = T.OUT / "eval.json"
    if out.exists():
        res = json.loads(out.read_text())
    for cfg in a.cfgs.split(","):
        def load(vid, cfg=cfg):
            c, _, _, _ = T.source(vid)
            return c, A.load_tracks(T.OUT / cfg / f"{vid}.npz")
        F.load = load
        D = F.base_data()
        P = {}
        for d in D:
            pp = T.OUT / cfg / f"P_{d['vid']}.npy"
            if not pp.exists():
                t0 = time.time()
                rest = [e for e in D if e is not d]
                np.save(pp, np.mean([SM4.predict(X.train(rest, dev, X.CONFIGS["base"], 1500, seed=s), d["x"], dev) for s in range(a.seeds)], 0))
                print(f"  [{cfg}] 상태 모델 (뺀 영상 {d['vid']}) {time.time() - t0:.0f}초", flush=True)
            P[d["vid"]] = np.load(pp)
        cache = {}
        C = [F.cands(d, A.Params(), cache) for d in D]
        Fe = [N.cand_feats(d["t"], P[d["vid"]], c) for d, (c, _) in zip(D, C)]
        Y = [y for _, y in C]
        res[cfg] = {}
        for i, d in enumerate(D):
            clf = fit(np.concatenate([Fe[j] for j in range(len(D)) if j != i]), np.concatenate([Y[j] for j in range(len(D)) if j != i]))
            res[cfg][d["vid"]] = F.score_one(d, C[i][0], Fe[i], clf)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        tf = np.sum([r["final"]["n"] for r in res[cfg].values()], 0); tn = np.sum([r["nofinal"]["n"] for r in res[cfg].values()], 0)
        print(f"[{cfg}] 최종 포함 {'/'.join(map(str, tf))} · 미포함 {'/'.join(map(str, tn))}  (맞음/놓침/가짜/서버)", flush=True)
    names = [c for c in a.cfgs.split(",")]
    print("\n영상별 (최종 포함 · 미포함)")
    for v in res[names[0]]:
        print(f"{v:18s} " + " | ".join(f"{n}: {'/'.join(map(str, res[n][v]['final']['n']))} · {'/'.join(map(str, res[n][v]['nofinal']['n']))}" for n in names))


if __name__ == "__main__":
    main()
