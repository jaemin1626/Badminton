"""추적 규칙 실험: 사람 라벨 영상 13개 + match17. 운영·라벨 파일은 읽기만 한다. 결과: data/generated/tmp/track/

  CUDA_VISIBLE_DEVICES=7 .venv/bin/python tools/exp_track.py run --cfgs "base:"

- 검출 결과(detections.npz)는 data/generated/tmp/track/det/<vid>.npz 에 따로 만든다 (라벨 쪽 것이 있으면 복사해서 씀)
- 설정마다 추적 → <cfg>/<vid>.npz 저장 + 추적 품질 수치:
    튐   = 연속 두 샘플 사이에 사람이 갈 수 없는 거리(7 m/s × 시간 + 0.8 m 초과)를 이동한 횟수
    밖   = 선수 위치가 라인 밖 0.5 m 넘게 찍힌 샘플 비율
    빔   = 선수를 못 찾은 샘플 비율
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import app.main as M  # noqa: E402
from app import analysis as A, court as C  # noqa: E402

VIDS = ["20161110_match5", "20261108_match1", "20261108_match2", "20261108_match3", "20261108_match4", "20261114_match7",
        "20261114_match8", "20261114_match9", "match", "20261114_match10", "20261114_match11", "20261114_match12",
        "20261120_match13", "20261120_match14", "20261130_match17"]
OUT = ROOT / "data" / "generated" / "tmp" / "track"


def source(vid):
    """eval_rules.load 와 같은 규칙: 운영 설정·추적이 있으면 그것, 없으면 라벨 쪽"""
    d = M.DATA / vid
    if (d / "match.json").exists() and (d / "tracks.npz").exists():
        return json.load(open(d / "match.json", encoding="utf-8")), d / "tracks.npz", d / "camera.json", d / "lab/detections.npz"
    L = d / "lab"
    return json.load(open(L / "config.json", encoding="utf-8")), L / "tracks.npz", L / "camera.json", L / "detections.npz"


def quality(tr):
    pos, t, occ = tr["pos"], tr["t"], tr["occ"]
    jumps, out, empty = 0, 0, 0
    S, N = pos.shape[:2]
    for k in range(N):
        p = pos[:, k]
        ok = ~np.isnan(p[:, 0])
        empty += int((~ok).sum())
        x, y = p[ok, 0], p[ok, 1]
        out += int(((np.maximum(0, np.maximum(-x, x - C.W)) + np.maximum(0, np.maximum(-y, y - C.L))) > 0.5).sum())
        idx = np.nonzero(ok & (occ[:, k] == 0))[0]
        if len(idx) > 1:
            dd = np.linalg.norm(np.diff(p[idx], axis=0), axis=1)
            jumps += int((dd > 7.0 * np.diff(t[idx]) + 0.8).sum())
    return dict(jumps=jumps, out=round(out / (S * N), 4), empty=round(empty / (S * N), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--cfgs", default="base:")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    cfgs = {}
    for s in a.cfgs.split(","):
        n, _, kv = s.partition(":")
        cfgs[n] = dataclasses.replace(A.Params(), **{k: float(v) for k, v in (x.split("=") for x in kv.split(";") if x)})
    vids = a.only.split(",") if a.only else VIDS
    from app.vision import get_models
    ms = get_models()
    (OUT / "det").mkdir(parents=True, exist_ok=True)
    res = json.loads((OUT / "quality.json").read_text()) if (OUT / "quality.json").exists() else {}
    for vid in vids:
        cfg, trp, camp, detp = source(vid)
        cache = OUT / "det" / f"{vid}.npz"
        if not cache.exists() and detp.exists():
            shutil.copy(detp, cache)
        cam = json.loads(camp.read_text(encoding="utf-8")) if camp.exists() else None
        old = A.load_tracks(trp)
        res.setdefault(vid, {})["운영"] = quality(old)
        for n, p in cfgs.items():
            t0 = time.time()
            tr = A.track(str(M.source_path(M.DATA / vid)), cfg, ms, params=p, cache=cache, cam=cam)
            (OUT / n).mkdir(exist_ok=True)
            A.save_tracks(tr, OUT / n / f"{vid}.npz")
            q = quality(tr)
            if n == "base" and tr["pos"].shape == old["pos"].shape:
                q["same_as_prod"] = round(float(np.nanmean(np.abs(tr["pos"] - old["pos"]) < 1e-3)), 4)
            res[vid][n] = q
            print(f"{vid:18s} {n:10s} {q}  ({time.time() - t0:.0f}초)", flush=True)
        print(f"{vid:18s} 운영       {res[vid]['운영']}", flush=True)
        (OUT / "quality.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
