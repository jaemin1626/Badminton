"""라벨(움직임 확인) 설정 자동 만들기: 코트 자동 찾기 + 선수·심판 자동 지정 → lab/config.json (사람 검수용 확인 이미지 포함).
돌고 있는 서버 API(검출·자세 모델)를 쓴다. 정답 라벨은 읽기만 한다.

1) 기준 프레임 후보 = 정답 라벨의 앞쪽 서브들 직전(서브 대형, 코트 교대 전)
2) 후보마다 코트 자동 찾기 → 고정 카메라라 프레임이 달라도 코트는 같아야 함 → 중앙값에 가장 가까운 것을 쓰고, 흩어짐(px)을 정확도 어림으로
3) 그 코트로 사람 검출 → 먼 쪽·가까운 쪽 각 2명(운영 '자동으로 1차 선수 지정'과 같은 규칙) + 네트 옆 사이드라인 밖 사람 = 심판
4) PUT /api/lab/{vid}/config (경기: 21점 단판, 첫 서브·최종 점수 = 정답 라벨) + 확인 이미지 data/generated/tmp/setup/<영상>.jpg

  .venv/bin/python tools/auto_setup.py 20261114_match10 20261114_match11 20261114_match12
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app.main  # noqa: E402,F401  (lab 이 main 을 먼저 불러야 함)
from app import court as C  # noqa: E402
from app.lab import CourtLine, CourtPoint, fit_court  # noqa: E402

API = "http://localhost:8000"
OUT = ROOT / "data" / "generated" / "tmp" / "setup"
W, L, NET = C.W, C.L, C.NET
CORNERS = np.array([[0, 0], [W, 0], [W, L], [0, L]], float)


def proj(Hc2p, pts):
    p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ np.asarray(Hc2p).T
    return p[:, :2] / p[:, 2:3]


def fit(pts, lns):
    return fit_court([CourtPoint(**p) for p in pts], [CourtLine(**l) for l in lns])


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def assign(people):
    """운영 autoAssign 과 같은 규칙 + 심판"""
    inp = [p for p in people if p.get("in_play") and p.get("court")]
    cen = lambda p: abs(p["court"][0] - W / 2) + max(0, -p["court"][1]) + max(0, p["court"][1] - L)  # noqa: E731
    far = sorted([p for p in inp if p["side"] == "far"], key=lambda p: (cen(p), -p["conf"]))[:2]
    near = sorted([p for p in inp if p["side"] == "near"], key=lambda p: (cen(p), -p["conf"]))[:2]
    used = {p["id"] for p in far + near}
    dx = lambda p: -p["court"][0] if p["court"][0] < 0 else p["court"][0] - W  # noqa: E731
    ref = sorted([p for p in people if p.get("court") and p["id"] not in used and not p.get("in_play")
                  and 0.1 < dx(p) < 3 and abs(p["court"][1] - NET) < 4], key=lambda p: abs(p["court"][1] - NET))[:1]
    return far, near, ref


def good(far, near):
    if len(far) < 2 or len(near) < 2:
        return False
    bs = [p["box"] for p in far + near]
    if any(iou(bs[i], bs[j]) > 0 for i in range(4) for j in range(i + 1, 4)):
        return False
    return all(np.hypot(*np.subtract(a["court"], b["court"])) > 1.0 for a, b in (far, near))


def read(src, f):
    cap = cv2.VideoCapture(str(src)); cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, im = cap.read(); cap.release()
    return im


def draw(im, Hc2p, far, near, ref, txt):
    im = im.copy()
    segs = [((0, 0), (W, 0)), ((W, 0), (W, L)), ((W, L), (0, L)), ((0, L), (0, 0)),
            ((C.SIDE_SGL, 0), (C.SIDE_SGL, L)), ((W - C.SIDE_SGL, 0), (W - C.SIDE_SGL, L)),
            ((0, NET - C.SHORT), (W, NET - C.SHORT)), ((0, NET + C.SHORT), (W, NET + C.SHORT)),
            ((0, C.LONG_DBL), (W, C.LONG_DBL)), ((0, L - C.LONG_DBL), (W, L - C.LONG_DBL)),
            ((W / 2, 0), (W / 2, NET - C.SHORT)), ((W / 2, NET + C.SHORT), (W / 2, L)), ((0, NET), (W, NET))]
    for a, b in segs:
        q = proj(Hc2p, np.linspace(a, b, 60))
        cv2.polylines(im, [q.astype(np.int32)], False, (0, 255, 255) if a[1] != NET or b[1] != NET else (255, 0, 255), 2)
    for lab, ps, col in (("A", far, (60, 60, 255)), ("B", near, (255, 140, 0)), ("R", ref, (0, 200, 0))):
        for i, p in enumerate(ps):
            x1, y1, x2, y2 = map(int, p["box"])
            cv2.rectangle(im, (x1, y1), (x2, y2), col, 3)
            cv2.putText(im, f"{lab}{i + 1 if lab != 'R' else ''}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 3)
    cv2.putText(im, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
    return im


def run(vid, n_try=8):
    d = ROOT / "data" / "videos" / vid
    meta = json.load(open(d / "meta.json")); fps = meta["fps"]
    lab = json.load(open(ROOT / "data" / "labels" / f"{vid}.json", encoding="utf-8"))
    marks = sorted(lab["marks"], key=lambda m: m["t"])
    frames = [int(round((m["t"] - 0.8) * fps)) for m in marks[:n_try]]
    courts = []
    for f in frames:
        r = requests.post(f"{API}/api/videos/{vid}/court/auto", json={"frame": f}, timeout=120)
        if r.status_code != 200:
            continue
        j = r.json()
        try:
            res = fit(j["points"], j["lines"])
        except Exception:  # noqa: BLE001
            continue
        courts.append({"frame": f, "points": j["points"], "lines": j["lines"], "sure": j.get("sure"), "res": res,
                       "corners": proj(res["h_court2px"], CORNERS)})
    if not courts:
        print(f"{vid}: 코트를 자동으로 못 찾음"); return None
    med = np.median(np.stack([c["corners"] for c in courts]), 0)
    for c in courts:
        c["dev"] = float(np.max(np.linalg.norm(c["corners"] - med, axis=1)))
    best = min(courts, key=lambda c: (not c["sure"], c["dev"]))
    spread = sorted(c["dev"] for c in courts)
    # 선수: 코트를 고른 프레임부터, 4명이 잘 보이는 서브 대형 프레임
    order = [best["frame"]] + [f for f in frames if f != best["frame"]]
    pick = None
    for f in order:
        ppl = requests.post(f"{API}/api/lab/{vid}/detect", json={"frame": f, "points": best["points"], "lines": best["lines"]},
                            timeout=120).json()["people"]
        far, near, ref = assign(ppl)
        if good(far, near):
            pick = (f, far, near, ref); break
    if pick is None:
        print(f"{vid}: 4명이 잘 보이는 프레임을 못 찾음"); return None
    f, far, near, ref = pick
    first = marks[0]["server"]
    body = {"ref_frame": f, "points": best["points"], "lines": best["lines"],
            "teams": {"A": {"name": "팀 A", "bboxes": [p["box"] for p in far]}, "B": {"name": "팀 B", "bboxes": [p["box"] for p in near]}},
            "officials": [p["box"] for p in ref],
            "match": {"mode": "doubles", "target": 21, "games_to_win": 1, "first": first, "game": 1, "scoreA": 0, "scoreB": 0,
                      "switch_manual": [], "start_t": None, "final": lab["final"]}}
    r = requests.put(f"{API}/api/lab/{vid}/config", json=body, timeout=60)
    r.raise_for_status()
    cfg = r.json()
    OUT.mkdir(parents=True, exist_ok=True)
    txt = f"{vid} #{f}  court spread {spread[len(spread) // 2]:.0f}px (n={len(courts)})"
    cv2.imwrite(str(OUT / f"{vid}.jpg"), draw(read(d / "source.mp4", f), cfg["h_court2px"], far, near, ref, txt))
    info = {"vid": vid, "ref_frame": f, "ref_t": round(f / fps, 1), "court_frame": best["frame"], "court_sure": best["sure"],
            "court_tries": len(courts), "court_spread_px": [round(x, 1) for x in spread],
            "far": [p["court"] for p in far], "near": [p["court"] for p in near], "referee": [p["court"] for p in ref],
            "teams_swapped": cfg["teams"]["1"]["side"] != "far", "first": cfg["match"]["first"], "final": cfg["match"]["final"]}
    print(json.dumps(info, ensure_ascii=False))
    return info


if __name__ == "__main__":
    out = [run(v) for v in sys.argv[1:]]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
