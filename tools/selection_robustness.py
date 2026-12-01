"""선수·코트 지정이 달라지면 결과가 얼마나 바뀌나 — 저장해 둔 검출 결과(lab/detections.npz)로 매칭만 다시 돌려 비교.
운영·라벨 파일은 건드리지 않는다 (결과는 data/generated/tmp/robust/).

바꿔 보는 것 (영상마다)
  orig      : 지금 설정 그대로 (저장된 추적과 같아야 함 — 확인용)
  ref@…     : 다른 프레임에서 선수를 지정 (그 프레임 추적 박스 = 사용자가 정확히 고른 경우). 코트 교대 전 프레임만
  no_off    : 심판 지정 없음
  court±Npx : 코트 점·라인 픽셀을 N px 흔들어 다시 맞춤 (시드 3개)
점수: find_serves → serve_looks → 서브 팀 판단 → 상태 모델 p_serve(운영 모델) → score_events (최종 점수 포함·미포함)

  .venv/bin/python tools/selection_robustness.py --videos 20261114_match8,20261114_match9
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import app.main as M  # noqa: E402
import video_server_test as V  # noqa: E402
from app import analysis as A, lab as LAB, server_model as SM, state_net as N  # noqa: E402

OUT = ROOT / "data" / "generated" / "tmp" / "robust"


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def pick_frames(tr, t_max, n=5, skip=()):
    """4명 모두 직접 보이고(가려짐 없음) 박스가 서로 안 겹치고 같은 쪽 두 명이 1 m 넘게 떨어진 샘플 → 고르게 n개"""
    slots = [str(s) for s in tr["slots"]]
    ok = []
    for i in range(len(tr["t"])):
        if tr["t"][i] >= t_max or tr["frames"][i] in skip:
            continue
        p, b = tr["pos"][i], tr["box"][i]
        if np.isnan(p).any() or (tr.get("occ") is not None and tr["occ"][i].any()):
            continue
        if any(iou(b[x], b[y]) > 0 for x in range(4) for y in range(x + 1, 4)):
            continue
        sd = {s[:-1]: [] for s in slots}
        for k, s in enumerate(slots):
            sd[s[:-1]].append(k)
        if any(np.linalg.norm(p[a] - p[c]) < 1.0 for a, c in sd.values()):
            continue
        ok.append(i)
    if not ok:
        return []
    q = np.linspace(0.1, 0.9, n)
    return sorted({ok[int(x * (len(ok) - 1))] for x in q})


def cfg_at(cfg, tr, i):
    c = copy.deepcopy(cfg); c["ref_frame"] = int(tr["frames"][i])
    slots = [str(s) for s in tr["slots"]]
    for tm in c["teams"].values():
        ks = [k for k, s in enumerate(slots) if s.startswith(tm["side"])]
        tm["bboxes"] = [tr["box"][i, k].round(1).tolist() for k in ks]
        tm["court_pos"] = [tr["pos"][i, k].round(3).tolist() for k in ks]
    return c


def cfg_court(cfg, sd, seed):
    rng = np.random.default_rng(seed)
    pts = [LAB.CourtPoint(court=p["court"], px=(np.array(p["px"]) + rng.normal(0, sd, 2)).tolist()) for p in cfg.get("points", [])]
    lns = [LAB.CourtLine(line=l["line"], px=(np.array(l["px"]) + rng.normal(0, sd, np.shape(l["px"]))).tolist())
           for l in cfg.get("lines", [])]
    r = LAB.fit_court(pts, lns)
    c = copy.deepcopy(cfg)
    for k in ("homography", "h_court2px"):
        c[k] = r[k]
    # 코트가 얼마나 옮겨졌나: 코트 네 꼭짓점의 픽셀 이동(최대)
    H0, H1 = np.array(cfg["h_court2px"]), np.array(r["h_court2px"])
    cs = np.array([[0, 0, 1], [6.1, 0, 1], [6.1, 13.4, 1], [0, 13.4, 1]], float).T
    a, b = H0 @ cs, H1 @ cs
    return c, float(np.max(np.linalg.norm(a[:2] / a[2] - b[:2] / b[2], axis=0)))


def track_diff(tr0, tr1):
    """같은 쪽 두 명은 순서 무시하고, 위치가 0.5 m 넘게 다른 샘플 비율 · 한 명이라도 못 찾은 샘플 비율"""
    if len(tr0["t"]) != len(tr1["t"]):
        return None, None
    slots = [str(s) for s in tr0["slots"]]
    diff = np.zeros(len(tr0["t"]), bool)
    for side in ("far", "near"):
        ks = [k for k, s in enumerate(slots) if s.startswith(side)]
        a, b = tr0["pos"][:, ks], tr1["pos"][:, ks]
        d1 = np.nanmax(np.linalg.norm(a - b, axis=-1), axis=1)
        d2 = np.nanmax(np.linalg.norm(a - b[:, ::-1], axis=-1), axis=1)
        nan = np.isnan(a[..., 0]) != np.isnan(b[..., 0])
        diff |= (np.fmin(d1, d2) > 0.5) | nan.any(1)
    lost = np.isnan(tr1["pos"][..., 0]).any(1)
    return float(diff.mean()), float(lost.mean())


def score(vid, tr, cfg):
    d = M.DATA / vid
    setup, sides = M._setup_from(cfg)
    marks = V.truth(vid, {"setup": setup, "sides": sides})
    lab = json.load(open(ROOT / "data" / "labels" / f"{vid}.json", encoding="utf-8"))
    c = A.find_serves(tr, cfg.get("match", {}).get("mode", "doubles"))
    A.serve_looks(str(M.source_path(d)), tr, cfg, c)
    for i, x in enumerate(c):
        x["id"] = f"e{i:04d}"
    SM.apply(c, cfg.get("match", {}).get("server_judge") or "algorithm", lambda: tr)
    N.add_p_serve(tr, c)
    out = {"cands": len(c)}
    for name, fin in (("final", lab["final"]), ("nofinal", None)):
        sc, sm = A.score_events(copy.deepcopy(c), {**setup, "final": dict(fin) if fin else None}, sides)
        cnt = [e for e in sc if not e.get("removed") and not e.get("skipped") and e.get("kind", "serve") == "serve"
               and not e.get("start_mark")]
        pp = V.match_events(marks, cnt)
        out[name] = dict(hit=len(pp), miss=len(marks) - len(pp), fake=len(cnt) - len(pp),
                         srv=sum(cnt[k].get("server") == marks[i]["server"] for i, k in pp),
                         failed=bool(isinstance(sm, dict) and sm.get("final_failed")))
    return out


def switch_time(vid, cfg):
    setup, sides = M._setup_from(cfg)
    marks = V.truth(vid, {"setup": setup, "sides": sides})
    s0 = marks[0]["side"] if marks else None
    for m in marks:     # 정답 서버 쪽이 서버 팀 원래 쪽과 달라지는 첫 서브 = 교대 뒤
        orig = sides[m["server"]]
        if m["side"] != orig:
            return m["t"] - 5
    return 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="20261114_match8,20261114_match9")
    ap.add_argument("--frames", type=int, default=5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for vid in a.videos.split(","):
        L = M.DATA / vid / "lab"
        cfg = json.load(open(L / "config.json", encoding="utf-8"))
        tr_saved = A.load_tracks(L / "tracks.npz")
        cache = L / "detections.npz"
        run = lambda c: A.track(str(M.source_path(M.DATA / vid)), c, (None, None), cache=cache, cam=None)   # noqa: E731
        t0 = time.time(); tr0 = run(cfg)
        same = track_diff(tr_saved, tr0)
        print(f"\n== {vid}  orig 다시 추적 {time.time() - t0:.0f}초 · 저장된 추적과 다른 샘플 {same[0]:.1%}", flush=True)
        variants = [("orig", cfg, tr0, None)]
        tsw = switch_time(vid, cfg)
        for i in pick_frames(tr0, tsw, a.frames, skip={cfg["ref_frame"]}):
            c = cfg_at(cfg, tr0, i)
            variants.append((f"ref@{tr0['t'][i]:.0f}s", c, None, None))
        variants.append(("no_off", {**copy.deepcopy(cfg), "officials": []}, None, None))
        for sd in (2, 5):
            for s in range(3):
                c, mv = cfg_court(cfg, sd, s)
                variants.append((f"court±{sd}px#{s}", c, None, round(mv, 1)))
        rows = []
        for name, c, tr, mv in variants:
            tr = tr if tr is not None else run(c)
            dif, lost = track_diff(tr0, tr)
            r = score(vid, tr, c)
            r.update(name=name, diff=dif, lost=lost, move_px=mv)
            rows.append(r)
            f, nf = r["final"], r["nofinal"]
            print(f"  {name:16s} 추적 다름 {dif:6.1%} · 놓침 {lost:5.1%}{'' if mv is None else f' · 코트 꼭짓점 이동 최대 {mv}px':s}"
                  f" | 최종 포함 {f['hit']:3d}/{f['miss']:2d}/{f['fake']:2d} 서버 {f['srv']:3d}{' (최종 실패)' if f['failed'] else ''}"
                  f" | 미포함 {nf['hit']:3d}/{nf['miss']:2d}/{nf['fake']:2d} 서버 {nf['srv']:3d}", flush=True)
        res[vid] = rows
        (OUT / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장", OUT / "summary.json")


if __name__ == "__main__":
    main()
