"""코트 자동 찾기(app/court_auto.find) 평가: 사람이 지정한 코트(match.json · lab/config.json)와 비교.
운영 파일은 읽기만 한다. 결과·겹친 그림: data/generated/tmp/court_auto/

  CUDA_VISIBLE_DEVICES=7 .venv/bin/python tools/eval_court_auto.py [영상 ...] [--bg]

채점: 화면 안에 보이는 코트 라인 표본마다 (자동 위치 − 사람 위치) 거리 px 의 중앙값 · 90% 값.
  맞음 = 중앙값 ≤ 8px, 조금 틀림 ≤ 25px, 그 밖 = 틀림 (다른 코트와 섞임 · 뒤집힘 등)
--bg : 영상 여러 장면의 중앙값(사람 지운 배경)으로도 찾아 비교
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app.main as M  # noqa: E402
from app import court as C, court_auto as CA  # noqa: E402

OUT = ROOT / "data" / "generated" / "tmp" / "court_auto"


FIX = {"20261206_한체원결승전": ROOT / "data/generated/tmp/hanche/Hc_new.npy"}   # 사람 지정이 틀린 영상: 라인으로 다시 맞춘 값을 기준으로


def human(vid):
    d = M.DATA / vid
    if vid in FIX and FIX[vid].exists():
        cfg = json.load(open(d / "match.json", encoding="utf-8"))
        Hc = np.load(FIX[vid])
        return cfg, Hc / Hc[2, 2]
    for p in (d / "match.json", d / "lab" / "config.json"):
        if p.exists():
            cfg = json.load(open(p, encoding="utf-8"))
            if cfg.get("homography"):
                Hc = np.array(cfg["h_court2px"]) if cfg.get("h_court2px") else np.linalg.inv(np.array(cfg["homography"]))
                return cfg, Hc / Hc[2, 2]
    return None, None


def background(d, n=15):
    cap = cv2.VideoCapture(str(M.source_path(d)))
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fr = []
    for f in np.linspace(tot * 0.05, tot * 0.95, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, im = cap.read()
        if ok:
            fr.append(im)
    return np.median(np.array(fr), 0).astype(np.uint8)


def err(Ha, Hh, shape):
    h, w = shape[:2]
    qh, wh = CA.project(Hh[None], CA.MS); qa, wa = CA.project(Ha[None], CA.MS)
    qh, qa = qh[0], qa[0]
    ins = (wh[0] > 0) & (qh[:, 0] >= 0) & (qh[:, 1] >= 0) & (qh[:, 0] < w) & (qh[:, 1] < h)
    if not ins.any():
        return None
    e = np.linalg.norm(qa[ins] - qh[ins], axis=1)
    e = np.where(wa[0][ins] > 0, e, 1e4)
    return float(np.median(e)), float(np.percentile(e, 90))


def draw(im, Hs, path):
    ov = im.copy()
    for H, col in Hs:
        if H is None:
            continue
        for a, b in CA.model_lines():
            q, wz = CA.project(H[None], np.linspace(a, b, 60))
            q = q[0][(wz[0] > 0) & (np.abs(q[0]) < 5000).all(1)].astype(int)
            if len(q) > 1:
                cv2.polylines(ov, [q.reshape(-1, 1, 2)], False, col, 2)
    cv2.imwrite(str(path), cv2.resize(ov, (1280, int(1280 * im.shape[0] / im.shape[1]))))


def grade(e):
    return "없음" if e is None else "맞음" if e[0] <= 8 else "조금" if e[0] <= 25 else "틀림"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vids", nargs="*")
    ap.add_argument("--bg", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    vids = a.vids or sorted(p.name for p in M.DATA.iterdir() if p.is_dir() and human(p.name)[1] is not None)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for vid in vids:
        cfg, Hh = human(vid)
        d = M.DATA / vid
        img = M.read_frame(d, int(cfg.get("ref_frame", 0)))
        t0 = time.time()
        feet = [C.foot_point(np.array(p["box"]), np.array(p["kps"])) for p in M._detect(img)]
        Ha, info = CA.find(img, feet)
        e = err(Ha, Hh, img.shape) if Ha is not None else None
        alts = info.pop("alts", []) if isinstance(info, dict) else []
        ea = [err(x, Hh, img.shape) for x in alts]
        best = min([x for x in ea if x], default=None, key=lambda x: x[0])
        r = {"frame": {"err": e, "grade": grade(e), "info": info, "sec": round(time.time() - t0, 1),
                       "alt_best": best, "alt_grade": grade(best), "alt_rank": ea.index(best) + 1 if best else None}}
        draws = [(Hh, (0, 255, 0)), (Ha, (0, 0, 255))]
        if a.bg:
            bg = background(d)
            Hb, ib = CA.find(bg, feet)
            eb = err(Hb, Hh, bg.shape) if Hb is not None else None
            r["bg"] = {"err": eb, "grade": grade(eb), "info": ib}
            draw(bg, [(Hh, (0, 255, 0)), (Hb, (255, 0, 255))], OUT / f"{vid}{a.tag}_bg.jpg")
        draw(img, draws, OUT / f"{vid}{a.tag}.jpg")
        res[vid] = r
        print(f"{vid[:40]:40s} 한 장면: {r['frame']['grade']} {np.round(e, 1) if e else ''} · 후보 {len(alts)}개 중 최선 {r['frame']['alt_grade']} ({r['frame']['alt_rank']}번째) {info}"
              + (f" | 배경: {r['bg']['grade']} {np.round(r['bg']['err'], 1) if r['bg']['err'] else ''}" if a.bg else ""), flush=True)
    g = [r["frame"]["grade"] for r in res.values()]
    print("\n한 장면:", {k: g.count(k) for k in ("맞음", "조금", "틀림", "없음")})
    g = [r["frame"]["alt_grade"] for r in res.values()]
    print("후보 중 최선:", {k: g.count(k) for k in ("맞음", "조금", "틀림", "없음")})
    if a.bg:
        g = [r["bg"]["grade"] for r in res.values()]
        print("배경  :", {k: g.count(k) for k in ("맞음", "조금", "틀림", "없음")})
    (OUT / f"eval{a.tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
