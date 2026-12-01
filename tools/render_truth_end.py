"""정답 라벨 기준 스코어보드 영상 — 점수는 랠리가 끝난 시각(라벨 E = marks[].end)에 1점씩 올린다.
→ data/videos/<영상>/<영상>.mp4 (+ truth_overlay.json). 라벨은 읽기만 한다.

득점 팀: j번째 서브의 server = 직전 랠리(j−1번째 서브로 시작한 랠리) 득점 팀. 마지막 랠리 = 최종 점수에서 남는 팀.
랠리 끝 라벨이 없는 서브는 경기 상태 모델(Viterbi)이 찾은 랠리 끝으로 어림하고, 그것도 없으면 다음 서브 준비 때 올린다.

  .venv/bin/python tools/render_truth_end.py 20261114_match10 ...
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.render import render_overlay  # noqa: E402

DATA = ROOT / "data"

GP = dict(tournament="가평자라섬 전국대회", event="혼복", ours_name="재민/민")
GJ = dict(tournament="광진구청장기", event="혼복", ours_name="재찬/채영")
JOBS = {   # 영상: (대회, 급수 · 라운드, 우리 팀)
    "20261114_match10": (GP, "초심 · 예선 1경기", "B"),
    "20261114_match11": (GP, "초심 · 8강", "B"),
    "20261114_match12": (GP, "초심 · 준결승", "A"),
    "20261114_match7": (GJ, "D조 · 예선 3경기", "A"),
    "20261114_match8": (GJ, "D조 · 예선 8경기", "A"),
    "20261114_match9": (GJ, "D조 · 예선 1경기", "A"),
}


def model_ends(vid: str, marks: list) -> dict:
    """라벨에 랠리 끝이 없을 때: 추적 결과 → 상태 모델 Viterbi 랠리 끝 (서브 시각 1.5초 안 짝)"""
    from app import analysis as A, state_net as N
    for p in (DATA / "videos" / vid / "lab" / "tracks.npz", DATA / "videos" / vid / "tracks.npz"):
        if p.exists():
            r = N.state_probs(A.load_tracks(p))
            if r is None:
                return {}
            ev = [e for e in N.decode(r[0], N.viterbi(*r)) if e["end"] is not None]
            out = {}
            for i, m in enumerate(marks):
                c = [e for e in ev if abs(e["t"] - m["t"]) <= 1.5]
                if c:
                    out[i] = min(c, key=lambda e: abs(e["t"] - m["t"]))["end"]
            return out
    return {}


def build(vid: str):
    info, div, ours = JOBS[vid]
    lab = json.load(open(DATA / "labels" / f"{vid}.json", encoding="utf-8"))
    meta = json.load(open(DATA / "videos" / vid / "meta.json", encoding="utf-8"))
    fps = float(meta.get("fps") or 30.0); dur = float(meta.get("duration") or 1e9)
    marks = sorted(lab["marks"], key=lambda m: m["t"])
    srv = [m["server"] for m in marks]
    fin = lab["final"]
    a, b = srv[1:].count("A"), srv[1:].count("B")
    last = "A" if (a + 1, b) == (fin["A"], fin["B"]) else "B" if (a, b + 1) == (fin["A"], fin["B"]) else None
    if last is None:
        raise SystemExit(f"{vid}: 서버 라벨 {a}:{b} 로 최종 점수 {fin} 를 못 맞춤")
    ends = {i: m["end"] for i, m in enumerate(marks) if m.get("end") is not None}
    est = {}
    if len(ends) < len(marks):
        est = {i: e for i, e in model_ends(vid, marks).items() if i not in ends}
        ends.update(est)
    events, sc = [], {"A": 0, "B": 0}
    for j, m in enumerate(marks):
        if j:
            sc[m["server"]] += 1
        f = int(round(m["t"] * fps))
        ev = {"t": m["t"], "frame": f, "frame_still": f, "server": m["server"], "score": dict(sc), "game": 1}
        if j in ends and ends[j] > m["t"]:
            ev["rally_end"] = round(float(ends[j]), 2)
        events.append(ev)
    final = dict(sc); final[last] += 1
    events[-1].update(won=last, score_after=final)
    if "rally_end" not in events[-1]:
        events[-1]["rally_end"] = round(min(marks[-1]["t"] + 8.0, dur - 1.0), 2)
    opp = "B" if ours == "A" else "A"
    setup = {"tournament": info["tournament"], "event": info["event"], "division": div, "ours": ours,
             f"name{ours}": info["ours_name"], f"name{opp}": "상대팀", "first": srv[0], "scoreA": 0, "scoreB": 0,
             "game": 1, "target": 21, "games_to_win": 1}
    return events, setup, len(marks) - len(ends), len(est)


def main(vids):
    for vid in vids:
        d = DATA / "videos" / vid
        events, setup, miss, nest = build(vid)
        fin = events[-1]["score_after"]
        print(f"{vid}: 서브 {len(events)} · 최종 {fin['A']}:{fin['B']} · {setup['tournament']} / {setup['event']} {setup['division']}"
              f" · A {setup['nameA']} vs B {setup['nameB']} · 랠리 끝 라벨 없음 {miss + nest}개 (모델 어림 {nest})", flush=True)
        src = d / json.load(open(d / "meta.json", encoding="utf-8")).get("file", "source.mp4")
        tmp, out = d / f"{vid}.tmp.mp4", d / f"{vid}.mp4"
        t0 = time.time()
        render_overlay(str(src), str(tmp), events, setup)
        tmp.replace(out)
        print(f"  → {out} ({out.stat().st_size / 1e6:.0f}MB, {time.time() - t0:.0f}초)", flush=True)
        json.dump({"events": events, "setup": setup}, open(d / "truth_overlay.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:] or list(JOBS))
