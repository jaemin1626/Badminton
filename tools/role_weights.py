"""서버·리시버 고르기 가중치(app/analysis.py ROLE_W) 다시 맞추기.

정답 라벨의 서브 순서 → 서브마다 서버 팀 점수 → 짝수면 오른쪽 칸 (서버·리시버 모두 자기 기준).
같은 쪽 두 사람이 서로 다른 칸에 섰을 때 '네트에 가까운 사람이 그 역할(서버·리시버)'인지를
[뒤−앞 네트 거리, 앞 센터라인 거리, 뒤 센터라인 거리, 앞 네트 거리, 뒤 네트 거리, 센터라인 거리 차] 로지스틱으로 맞춘다.
영상 하나씩 빼고 맞춘 정확도도 보여 준다.

  .venv/bin/python tools/role_weights.py [--tracks 영상=경로.npz]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import video_server_test as V  # noqa: E402
import video_train as T  # noqa: E402
from app import court as C  # noqa: E402


def rows_of(data):
    out = []
    for v in data:
        marks = v["marks"]; sc = {"A": int(v["setup"].get("scoreA", 0)), "B": int(v["setup"].get("scoreB", 0))}
        pairs = dict(V.match_events(marks, v["cands"]))
        for i, m in enumerate(marks):
            if i:
                sc[m["server"]] += 1          # 앞 랠리 승자 = 이번 서버
            if i not in pairs:
                continue
            want = "right" if sc[m["server"]] % 2 == 0 else "left"
            pos = v["cands"][pairs[i]].get("pos") or {}
            ss = m["side"]; rs = "far" if ss == "near" else "near"
            for role, side in (("srv", ss), ("rcv", rs)):
                pl = [p for k, p in pos.items() if k.startswith(side)]
                if len(pl) != 2:
                    continue
                a, b = sorted(pl, key=C.dist_to_net)
                ba, bb = C.service_box(side, a), C.service_box(side, b)
                if ba == bb:
                    continue
                xa, xb = abs(a[0] - C.W / 2), abs(b[0] - C.W / 2); da, db = C.dist_to_net(a), C.dist_to_net(b)
                out.append({"vid": v["vid"], "role": role, "x": [db - da, xa, xb, da, db, abs(xa - xb)], "y": float(ba == want)})
    return out


def fit(R):
    X = np.array([r["x"] for r in R]); y = np.array([r["y"] for r in R])
    mu, sd = X.mean(0), X.std(0) + 1e-9; Z = (X - mu) / sd
    f = lambda w: np.sum(np.logaddexp(0, Z @ w[:-1] + w[-1]) - y * (Z @ w[:-1] + w[-1])) + 0.5 * np.sum(w[:-1] ** 2)
    w = minimize(f, np.zeros(Z.shape[1] + 1), method="L-BFGS-B").x
    return (w[:-1] / sd).tolist(), float(w[-1] - (w[:-1] * mu / sd).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", action="append", default=[])
    a = ap.parse_args()
    data = T.build(dict(s.split("=", 1) for s in a.tracks), ROOT / "data" / "video_train_cache.pkl")
    for v in data:
        v["marks"] = V.truth(v["vid"], v)
    rows = rows_of(data)
    out = {}
    for role in ("rcv", "srv"):
        R = [r for r in rows if r["role"] == role]
        ok = 0
        for vid in {r["vid"] for r in R}:
            w, b = fit([r for r in R if r["vid"] != vid])
            for r in R:
                if r["vid"] == vid:
                    ok += (np.dot(w, r["x"]) + b >= 0) == (r["y"] > 0.5)
        print(f"{role}: 두 사람이 다른 칸 {len(R)}개 · 앞사람 규칙 {np.mean([r['y'] for r in R]):.0%} · 영상 빼고 맞춘 것 {ok / len(R):.0%}")
        out[role] = fit(R)
    fmt = lambda w: "([" + ", ".join(f"{x:.3f}" for x in w[0]) + f"], {w[1]:.3f})"
    print('\nROLE_W: dict = {"rcv": ' + fmt(out["rcv"]) + ',\n                 "srv": ' + fmt(out["srv"]) + "}")


if __name__ == "__main__":
    main()
