"""움직임 분석: 선수별 이동 거리 · 평균/최고 속도 · 네트 앞 비율, 랠리별 이동량, 미니맵용 위치.

선수 구분
  추적은 쪽(far/near) 슬롯 단위라, 같은 팀 두 사람이 엇갈리거나 코트를 바꾸면 슬롯과 사람이 바뀔 수 있다.
  서브 순간(모두 멈춰 잘 보임)마다 그 쪽 두 슬롯의 상체 옷 색을 설정 프레임에서 고른 선수의 옷 색과 비교해 짝을 정한다.
  색 차이가 작으면(같은 유니폼) 직전 짝을 유지하고 신뢰도를 낮게 표시한다.
랠리 중(서브 ~ 랠리 끝)만 센다. 위치는 1초 평활, 한 샘플 이동이 7 m/s 를 넘으면 튐으로 보고 뺀다.
결과는 data/videos/<영상>/movement.json 에 저장 (추적·결과·설정이 바뀌면 다시 계산).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import analysis as A
from . import court as C

SMOOTH = 1.0        # s, 거리용 위치 평활 (먼 쪽 흔들림이 거리를 부풀리지 않게)
SMOOTH_V = 0.45     # s, 속도용 평활 (1초 평활은 순간 속도를 너무 깎음)
MAX_STEP = 7.0      # m/s, 이보다 빠른 한 샘플 이동은 튐
MAX_SPEED = 8.0     # m/s, 속도 값 상한 (넘으면 버림)
FRONT_M = 2.5       # m, 네트에서 이 안이면 '네트 앞'
MAP_FPS = 5.0       # 미니맵 위치 샘플
ID_MARGIN = 0.04    # 옷 색 거리 차이가 이보다 작으면 구분 못 함 → 직전 짝 유지
V = 2               # 계산 방식이 바뀌면 올려서 저장본을 다시 만든다


def default_name(team: str, j: int) -> str:
    return f"{team}팀-선수{'AB'[j]}"


def player_names(cfg: dict) -> dict:
    out = {}
    for num, team in (("1", "A"), ("2", "B")):
        names = (cfg.get("teams", {}).get(num, {}) or {}).get("players") or []
        for j in range(2):
            n = (names[j] if j < len(names) else "") or ""
            out[f"{team}{j}"] = n.strip() or default_name(team, j)
    return out


def _key(d: Path) -> dict:
    return {f: (d / f).stat().st_mtime for f in ("tracks.npz", "result.json", "match.json") if (d / f).exists()} | {"v": V}


def _read(cap, f):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, im = cap.read()
    return im if ok else None


def compute(d: Path, video_path: str, force: bool = False) -> dict:
    cache = d / "movement.json"
    key = _key(d)
    if not force and cache.exists():
        try:
            z = json.loads(cache.read_text(encoding="utf-8"))
            if z.get("key") == key:
                z["names"] = player_names(json.loads((d / "match.json").read_text(encoding="utf-8")))   # 이름은 늘 최신
                return z
        except Exception:  # noqa: BLE001
            pass
    cfg = json.loads((d / "match.json").read_text(encoding="utf-8"))
    res = json.loads((d / "result.json").read_text(encoding="utf-8"))
    tr = A.load_tracks(d / "tracks.npz")
    t = tr["t"].astype(np.float64)
    slots = [str(s) for s in tr["slots"]]
    frames = np.asarray(tr["frames"])
    p, dt = A._interp_smooth(tr["pos"].astype(np.float64), t, SMOOTH)
    spd = A._speed(A._interp_smooth(tr["pos"].astype(np.float64), t, SMOOTH_V)[0], dt).astype(np.float64)
    spd[spd > MAX_SPEED] = np.nan
    step = np.linalg.norm(np.diff(p, axis=0), axis=-1)
    step = np.where(np.isnan(step) | (step > MAX_STEP * dt), 0.0, step)

    # ---- 선수 구분: 설정 프레임 옷 색 견본
    teams = {"A": cfg["teams"]["1"], "B": cfg["teams"]["2"]}
    cap = cv2.VideoCapture(video_path)
    ref = _read(cap, cfg["ref_frame"])
    sig, init = {}, {}
    for tm, tdat in teams.items():
        bbs = tdat.get("bboxes", [])[:2]
        sig[tm] = [A._hist(c) if ref is not None and (c := A._torso(ref, b)) is not None else None for b in bbs]
        # 추적 시작: 그 쪽 선수를 코트 x 순으로 slot 0,1 에 넣음 → 고른 순서 j 와 slot 번호 짝
        xs = [cp[0] for cp in tdat.get("court_pos", [])[:2]]
        order = sorted(range(len(xs)), key=lambda j: xs[j])
        init[tm] = {order[i]: i for i in range(len(order))}   # 선수 j → 슬롯 번호
    side0 = {"A": teams["A"]["side"], "B": teams["B"]["side"]}

    evs = [e for e in res.get("events", []) if not e.get("removed") and not e.get("skipped") and e.get("server")
           and e.get("kind", "serve") == "serve"]
    evs.sort(key=lambda e: e["t"])
    # 구간별 짝: [(시작 시각, {슬롯 index: 선수 id}, 신뢰)]
    def mapping(sides: dict, pair: dict) -> dict:
        m = {}
        for tm in "AB":
            sd = sides[tm]
            for j, si in pair[tm].items():
                k = slots.index(f"{sd}{si}") if f"{sd}{si}" in slots else None
                if k is not None:
                    m[k] = f"{tm}{j}"
        return m
    pair = {tm: dict(init[tm]) for tm in "AB"}
    segs = [(-1e9, mapping(side0, pair), True)]
    sure_n = tot_n = 0
    for e in evs:
        sides = e.get("sides") or side0
        f = int(e.get("frame_still") or e.get("frame") or round(e["t"] * float(tr["fps"])))
        i = int(np.argmin(np.abs(frames - f)))
        im = _read(cap, frames[i])
        sure = True
        for tm in "AB":
            sd = sides[tm]
            ks = [slots.index(f"{sd}{s}") for s in (0, 1) if f"{sd}{s}" in slots]
            hs = []
            for k in ks:
                b = tr["box"][i][k]
                c = None if im is None or np.isnan(b[0]) or tr["occ"][i][k] else A._torso(im, b)
                hs.append(A._hist(c) if c is not None else None)
            if len(ks) < 2 or any(h is None for h in hs) or len(sig[tm]) < 2 or any(h is None for h in sig[tm]):
                sure = False; continue
            keep = A._bd(hs[0], sig[tm][0]) + A._bd(hs[1], sig[tm][1])    # 슬롯0 = 선수0
            swap = A._bd(hs[0], sig[tm][1]) + A._bd(hs[1], sig[tm][0])
            tot_n += 1
            if abs(keep - swap) < ID_MARGIN:
                sure = False   # 같은 유니폼 등 → 직전 짝 유지 (쪽이 바뀌었으면 슬롯 번호 순서 그대로)
                continue
            sure_n += 1
            pair[tm] = {0: 0, 1: 1} if keep < swap else {0: 1, 1: 0}
        segs.append((float(e.get("t_still", e["t"])) - 0.5, mapping(sides, pair), sure))
    cap.release()
    seg_t = np.array([s[0] for s in segs])

    def who(i):
        return segs[int(np.searchsorted(seg_t, t[i], side="right") - 1)][1]

    # ---- 랠리
    pids = [f"{tm}{j}" for tm in "AB" for j in (0, 1)]
    acc = {pid: {"dist": 0.0, "time": 0.0, "front": 0.0, "speeds": []} for pid in pids}
    rallies = []
    for n, e in enumerate(evs):
        t0, t1 = float(e["t"]), e.get("rally_end")
        if not t1 or t1 <= t0:
            continue
        m = np.flatnonzero((t >= t0) & (t <= float(t1)))
        if len(m) < 2:
            continue
        per = {pid: 0.0 for pid in pids}
        mp = who(m[0])
        for k, pid in mp.items():
            dd = float(step[m[:-1], k].sum()); per[pid] += dd
            a = acc[pid]; a["dist"] += dd; a["time"] += float(t[m[-1]] - t[m[0]])
            q = p[m, k]; ok = ~np.isnan(q[:, 0])
            if ok.any():
                a["front"] += float((np.array([C.dist_to_net(x) for x in q[ok]]) < FRONT_M).mean() * (t[m[-1]] - t[m[0]]))
            s = spd[m, k]; a["speeds"] += s[~np.isnan(s)].tolist()
        won = evs[n + 1]["server"] if n + 1 < len(evs) else e.get("won")
        rallies.append({"n": len(rallies) + 1, "t0": round(t0, 2), "t1": round(float(t1), 2), "won": won,
                        "dist": {pid: round(v, 1) for pid, v in per.items()}})
    players = {}
    for pid, a in acc.items():
        sp = np.array(a["speeds"])
        players[pid] = {"team": pid[0], "dist": round(a["dist"]), "rally_time": round(a["time"]),
                        "avg": round(a["dist"] / a["time"], 2) if a["time"] else None,
                        "max": round(float(np.percentile(sp, 98)), 2) if len(sp) > 20 else None,
                        "front": round(a["front"] / a["time"], 2) if a["time"] else None}

    # ---- 미니맵 위치 (MAP_FPS)
    stride = max(1, int(round(1.0 / MAP_FPS / dt)))
    idx = np.arange(0, len(t), stride)
    pos = {pid: [] for pid in pids}
    for i in idx:
        mp = who(i)
        got = {pid: None for pid in pids}
        for k, pid in mp.items():
            if not np.isnan(p[i, k, 0]):
                got[pid] = [round(float(p[i, k, 0]), 1), round(float(p[i, k, 1]), 1)]
        for pid in pids:
            pos[pid].append(got[pid])
    out = {"key": key, "players": players, "rallies": rallies,
           "map": {"t": [round(float(x), 2) for x in t[idx]], "pos": pos},
           "id_conf": round(sure_n / tot_n, 2) if tot_n else None,
           "note": "랠리 중만 셈 · 위치 1초 평활 · 추정치"}
    cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    out["names"] = player_names(cfg)
    return out
