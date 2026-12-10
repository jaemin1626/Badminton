"""증강 실험: 경기 상태 모델을 추적 결과 증강(위·아래 코트 바꾸기 · 속도 바꾸기 · 위치 잡음/튐)으로 학습해
증강 없는 기준과 같은 조건(영상 하나 빼고 학습 → 뺀 영상 평가)으로 비교한다. 운영 파일(app/assets)은 건드리지 않는다.

평가 단계 (뺀 영상마다)
  1) 상태 모델: 나머지 영상으로 학습(시드 여러 개 평균) → 뺀 영상 상태 확률
  2) 서브 판별기: 나머지 영상의 (영상 빼고 낸) 확률 특징으로 학습 → 뺀 영상 후보 p_serve
  3) 점수 계산(score_events) → 정답 서브와 3초 안 1:1 짝: 맞음 / 놓침 / 가짜 · 서버 팀 맞음
     최종 점수 포함(정답 final) / 미포함 두 가지

  .venv/bin/python tools/aug_experiment.py --configs base,all --gpu cuda:7
  .venv/bin/python tools/aug_experiment.py --check-prod     # 운영 모델로 기준선(308/5/6 · 300/2/8) 재현 확인
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import state_model as SM4  # noqa: E402
import video_server_test as V  # noqa: E402
import video_train as T  # noqa: E402
from serve_clf import fit as clf_fit  # noqa: E402
from app import analysis as A  # noqa: E402
from app import state_net as N  # noqa: E402

OUT = ROOT / "data" / "generated" / "tmp" / "aug"
W, NET = 6.1, 6.7
DT = 1 / 15          # 상태 모델 입력 프레임 간격 (15 fps)
LAG = 3              # frame_feats 속도 lag (0.2초)

CONFIGS = {          # 증강 켜기: vflip 확률 · 속도 범위 · 잡음 확률 · 튐 확률
    "base":  dict(vflip=0.0, speed=0.0, noise=0.0, jump=0.0),
    "vflip": dict(vflip=0.5, speed=0.0, noise=0.0, jump=0.0),
    "speed": dict(vflip=0.0, speed=0.2, noise=0.0, jump=0.0),
    "noise": dict(vflip=0.0, speed=0.0, noise=0.5, jump=0.3),
    "all":   dict(vflip=0.5, speed=0.2, noise=0.5, jump=0.3),
    "focus": dict(vflip=0.0, speed=0.0, noise=0.0, jump=0.0, focus=0.5),   # 짧은 랠리 주변 구간을 절반 비율로
    # 카메라 각도 증강: 관절 모양을 다른 카메라에서 본 것처럼 (세로 눌림·기울기·잡음·관절 빠짐)
    "view":   dict(vflip=0.0, speed=0.0, noise=0.0, jump=0.0, view=0.8),
    # 자세 가리기: 선수 자세(관절) 특징을 구간째 지워 움직임만으로도 판단하게
    "pdrop":  dict(vflip=0.0, speed=0.0, noise=0.0, jump=0.0, pdrop=0.3),
    "view_pd": dict(vflip=0.0, speed=0.0, noise=0.0, jump=0.0, view=0.8, pdrop=0.3),
}


# ---------------------------------------------------------------- 증강 (입력 x [T,4,F], 라벨 y [T])
# 특징 순서 (app/state_net.frame_feats): 0 x · 1 y · 2 vx · 3 vy · 4 속력 · 5 known · 6 seen · 7 occ · 8 키 비율 · 9.. 관절
# 선수 순서: 0 먼 쪽 앞 · 1 먼 쪽 뒤 · 2 가까운 쪽 앞 · 3 가까운 쪽 뒤

def aug_vflip(x):
    """위·아래 코트 바꾸기: 코트 중심 180° 회전 (x·y·속도 부호 반대) + 먼 쪽 ↔ 가까운 쪽 선수 자리 바꿈.
    관절(화면 속 자세)은 그대로 둔다 — 먼 쪽은 앞모습·작게, 가까운 쪽은 뒷모습이라 정확히 바꿀 수 없음"""
    y = x[:, [2, 3, 0, 1]].copy()
    for c in (0, 1, 2, 3):
        y[..., c] = -y[..., c]
    return y


def aug_speed(x, y, r):
    """재생 속도 r 배 (r>1 빠르게): 프레임을 r 간격으로 다시 뽑고(가까운 프레임) 속도 특징 × r"""
    idx = np.clip(np.round(np.arange(0, len(x) - 1, r)).astype(int), 0, len(x) - 1)
    xs = x[idx].copy(); xs[..., 2:5] *= r
    return xs, y[idx]


def _offset_apply(x, off):
    """선수별 위치 어긋남 off [T,4,2] (m) 을 위치·속도 특징에 반영 (보이는 프레임만)"""
    known = x[..., 5:6] > 0.5
    off = np.where(known, off, 0)
    x[..., 0] += off[..., 0] / W; x[..., 1] += off[..., 1] / NET
    dv = np.zeros_like(off)
    dv[LAG:-LAG] = (off[2 * LAG:] - off[:-2 * LAG]) / (2 * LAG * DT)
    x[..., 2] += dv[..., 0] / 3; x[..., 3] += dv[..., 1] / 3
    x[..., 4] = np.hypot(x[..., 2], x[..., 3])
    return x


def aug_noise(x, rng, p_noise, p_jump):
    """위치 흔들림(먼 쪽 더 크게, 0.3초 평활) + 행인 같은 튐(한 선수가 0.3~2초 동안 2~6 m 옮겨 감)"""
    x = x.copy(); T_ = len(x)
    off = np.zeros((T_, 4, 2), np.float32)
    if rng.random() < p_noise:
        sd = np.array([0.25, 0.25, 0.10, 0.10])[None, :, None]       # m, 먼 쪽 · 가까운 쪽
        n = rng.normal(0, 1, (T_, 4, 2)).astype(np.float32)
        k = np.ones(5) / 5
        n = np.apply_along_axis(lambda s: np.convolve(s, k, "same"), 0, n) * np.sqrt(5)
        off += n * sd
    if rng.random() < p_jump:
        pk = rng.integers(4); a = rng.integers(0, max(1, T_ - 5)); b = min(T_, a + rng.integers(5, 30))
        ang = rng.uniform(0, 2 * np.pi); d = rng.uniform(2, 6)
        off[a:b, pk] += [d * np.cos(ang), d * np.sin(ang)]
    return _offset_apply(x, off)


K0 = 9                # 관절 특징 시작 (kx 17 · ky 17 · ok 17)


def aug_view(x, rng):
    """다른 카메라 각도 흉내: 선수마다 관절 좌표(박스 기준)를 세로 눌림/늘림 · 가로 배율 · 기울기 · 비틀림으로 바꾸고
    잡음과 관절 빠짐을 넣는다 (먼 쪽 선수는 더 심하게). 위치(m)·속도는 그대로"""
    x = x.copy()
    sy0 = rng.uniform(0.75, 1.2); sx0 = rng.uniform(0.85, 1.15)          # 카메라 높이 · 화면 비율 (영상 전체 공통)
    th0 = np.deg2rad(rng.uniform(-8, 8)); sh0 = rng.uniform(-0.12, 0.12)
    jit = rng.uniform(0, 0.03); pdj = rng.uniform(0, 0.2)
    for pk in range(4):
        far = pk < 2
        sy = sy0 * rng.uniform(0.93, 1.07); sx = sx0 * rng.uniform(0.95, 1.05)
        th = th0 + np.deg2rad(rng.uniform(-3, 3)); sh = sh0 + rng.uniform(-0.04, 0.04)
        kx = x[:, pk, K0:K0 + 17]; ky = x[:, pk, K0 + 17:K0 + 34]; ok = x[:, pk, K0 + 34:K0 + 51] > 0.5
        a, b = kx * sx + sh * ky * sy, ky * sy
        c, s_ = np.cos(th), np.sin(th)
        nx, ny = c * a - s_ * b, s_ * a + c * b
        f = 2.0 if far else 1.0
        nx = nx + rng.normal(0, jit * f, nx.shape); ny = ny + rng.normal(0, jit * f, ny.shape)
        drop = rng.random(ok.shape) < pdj * f
        ok2 = ok & ~drop
        x[:, pk, K0:K0 + 17] = np.where(ok2, nx, 0); x[:, pk, K0 + 17:K0 + 34] = np.where(ok2, ny, 0)
        x[:, pk, K0 + 34:K0 + 51] = ok2
        hr = x[:, pk, 8]                                                 # 키 비율도 살짝 흔들림
        x[:, pk, 8] = np.where(hr > 0, hr * (1 + rng.normal(0, 0.03 * f, hr.shape)), 0)
    return x


def aug_pdrop(x, rng, p):
    """선수마다 확률 p 로 자세 특징(관절)을 지움: 절반은 구간 전체, 절반은 1~6초 구간"""
    x = x.copy()
    for pk in range(4):
        if rng.random() < p:
            if rng.random() < 0.5:
                a, b = 0, len(x)
            else:
                a = rng.integers(0, len(x)); b = a + rng.integers(15, 90)
            x[a:b, pk, K0:K0 + 51] = 0
    return x


# ---------------------------------------------------------------- 학습 (tools/state_model.train 과 같은 설정 + 증강)

def train(vids, dev, aug: dict, steps=1500, crop=600, seed=0, player_drop=0.15, ch=64, drop=0.2, k=4):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    fin = vids[0]["x"].shape[-1]
    m = N.TCN(fin, ch=ch, drop=drop, k=k).to(dev); m.side = False; m.ks = k
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    cnt = np.bincount(np.concatenate([v["y"] for v in vids]), minlength=k).astype(np.float64)
    wt = (cnt.sum() / np.maximum(cnt, 1)) ** 0.5; wt /= wt.mean()
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(wt, dtype=torch.float32, device=dev))
    m.train()
    for _ in range(steps):
        xb, yb = [], []
        for _ in range(16):
            v = vids[rng.integers(len(vids))]
            r = rng.uniform(1 - aug["speed"], 1 + aug["speed"]) if aug["speed"] else 1.0
            span = int(crop * r) + 1
            s = rng.integers(0, max(1, len(v["y"]) - span))
            fi = v.get("focus_idx")
            if aug.get("focus") and fi is not None and len(fi) and rng.random() < aug["focus"]:
                # 짧은 랠리 집중: 짧은 랠리 서브가 구간 가운데쯤 오도록 자름
                c_ = int(fi[rng.integers(len(fi))])
                s = int(np.clip(c_ - rng.integers(span // 4, 3 * span // 4), 0, max(0, len(v["y"]) - span)))
            x = v["x"][s:s + span]; y = v["y"][s:s + span]
            if r != 1.0:
                x, y = aug_speed(x, y, r)
            x, y = x[:crop], y[:crop]
            if rng.random() < 0.5:
                x = N.flip_x(x)
            if aug["vflip"] and rng.random() < aug["vflip"]:
                x = aug_vflip(x)
            if aug["noise"] or aug["jump"]:
                x = aug_noise(x, rng, aug["noise"], aug["jump"])
            if aug.get("view") and rng.random() < aug["view"]:
                x = aug_view(x, rng)
            if aug.get("pdrop"):
                x = aug_pdrop(x, rng, aug["pdrop"])
            if player_drop:
                x = x.copy()
                for pk in range(4):
                    if rng.random() < player_drop:
                        a = rng.integers(0, len(x)); b = a + rng.integers(15, 90)
                        x[a:b, pk] = 0
            xb.append(x); yb.append(y)
        n = min(len(y) for y in yb)
        xb = torch.tensor(np.stack([x[:n] for x in xb]), device=dev)
        yb = torch.tensor(np.stack([y[:n] for y in yb]), device=dev)
        loss = lossf(m(xb), yb)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    m.eval()
    return m


# ---------------------------------------------------------------- 평가

def score_video(v, P, clf, final: bool):
    """한 영상: 상태 확률 P · 판별기 clf 로 p_serve → 점수 계산 → (맞음, 놓침, 가짜, 서버 맞음, 최종 점수 일치)"""
    c = copy.deepcopy(v["cands"])
    X = N.cand_feats(v["t"], P, c)
    pc = N.clf_proba(X, clf) if clf is not None and len(c) else X[:, 0]
    for e, x, q in zip(c, X, pc):
        e["p_state"] = round(float(x[0]), 3); e["p_serve"] = round(float(q), 3)
    setup = {**v["setup"], "final": dict(v["final"]) if final else None}
    sc, sm = A.score_events(c, setup, v["sides"])
    cnt = [e for e in sc if not e.get("removed") and not e.get("skipped") and e.get("kind", "serve") == "serve"
           and not e.get("start_mark")]
    pp = V.match_events(v["marks"], cnt)
    hit = len(pp)
    srv = sum(cnt[k].get("server") == v["marks"][i]["server"] for i, k in pp)
    fin = sm.get("final") if isinstance(sm, dict) else None
    return dict(hit=hit, miss=len(v["marks"]) - hit, fake=len(cnt) - hit, srv=srv, n=len(v["marks"]),
                final_failed=bool(isinstance(sm, dict) and sm.get("final_failed")))


def load_data(only=None):
    data = T.build({}, ROOT / "data" / ("video_train_cache_lab.pkl" if T.USE_LAB else "video_train_cache.pkl"), only)
    SM4.POS_HALF = 1.2
    for v in data:
        v["marks"] = V.truth(v["vid"], v)
        lab = json.load(open(ROOT / "data" / "labels" / f"{v['vid']}.json", encoding="utf-8"))
        v["final"] = lab["final"]
        v["x"], v["t"] = N.frame_feats(A.load_tracks(v["tr"]))
        v["y"] = SM4.labels4(v["t"], v["marks"])
        real = {k for _, k in V.match_events(v["marks"], v["cands"])}
        v["real"] = np.array([k in real for k in range(len(v["cands"]))], float)
    return data


def lovo_probs(data, dev, aug, seeds, steps, seed0=0):
    P = {}
    for v in data:
        t0 = time.time(); rest = [u for u in data if u["vid"] != v["vid"]]
        P[v["vid"]] = np.mean([SM4.predict(train(rest, dev, aug, steps, seed=s), v["x"], dev) for s in range(seed0, seed0 + seeds)], 0)
        print(f"    뺀 영상 {v['vid']} {time.time() - t0:.0f}초", flush=True)
    return P


def evaluate(data, P, lovo_clf=True):
    F = {v["vid"]: N.cand_feats(v["t"], P[v["vid"]], v["cands"]) for v in data}
    rows = {}
    for v in data:
        if lovo_clf:
            rest = [u for u in data if u is not v]
            clf = clf_fit(np.concatenate([F[u["vid"]] for u in rest]), np.concatenate([u["real"] for u in rest]))
        else:
            clf = N.load_clf()
        rows[v["vid"]] = {"final": score_video(v, P[v["vid"]], clf, True), "nofinal": score_video(v, P[v["vid"]], clf, False)}
    return rows


def show(name, rows):
    print(f"\n[{name}]  영상 | 최종 포함: 맞음 놓침 가짜 서버 | 미포함: 맞음 놓침 가짜 서버")
    tot = {k: np.zeros(4, int) for k in ("final", "nofinal")}
    for vid, r in rows.items():
        a, b = r["final"], r["nofinal"]
        print(f"  {vid:18s} | {a['hit']:3d} {a['miss']:3d} {a['fake']:3d} {a['srv']:3d}{' (최종 실패)' if a['final_failed'] else ''}"
              f" | {b['hit']:3d} {b['miss']:3d} {b['fake']:3d} {b['srv']:3d}")
        for k in tot:
            tot[k] += [r[k]["hit"], r[k]["miss"], r[k]["fake"], r[k]["srv"]]
    print(f"  {'합계':18s} | {' '.join(f'{x:3d}' for x in tot['final'])} | {' '.join(f'{x:3d}' for x in tot['nofinal'])}")
    return {k: v.tolist() for k, v in tot.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="base,all")
    ap.add_argument("--gpu", default="cuda:7")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seed0", type=int, default=0, help="시드 시작 번호 (다른 시드로 다시 돌릴 때)")
    ap.add_argument("--tag", default="", help="결과 파일 이름 꼬리 (동시에 여러 개 돌릴 때)")
    ap.add_argument("--with-lab", action="store_true", help="정식 분석 없는 라벨 영상(lab/)도 씀 (match10·11·12)")
    ap.add_argument("--check-prod", action="store_true", help="운영 모델(state_model.pt · serve_clf.json)로 점수 → 기준선 재현 확인")
    a = ap.parse_args()
    T.USE_LAB = a.with_lab
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_data()
    print("영상", len(data), [v["vid"] for v in data], flush=True)
    summary = {}
    if a.check_prod:
        P = {v["vid"]: N.state_probs(A.load_tracks(v["tr"]))[1] for v in data}
        summary["prod"] = {"tot": show("운영 모델 (9개 영상으로 학습 · 같은 영상 평가)", rows := evaluate(data, P, lovo_clf=False)),
                           "rows": rows}
    dev = torch.device(a.gpu if torch.cuda.is_available() else "cpu")
    for name in [c for c in a.configs.split(",") if c]:
        print(f"\n== {name} {CONFIGS[name]}", flush=True)
        P = lovo_probs(data, dev, CONFIGS[name], a.seeds, a.steps, a.seed0)
        np.savez(OUT / f"probs_{name}{a.tag}.npz", **P)
        rows = evaluate(data, P)
        summary[name] = {"aug": CONFIGS[name], "tot": show(name, rows), "rows": rows}
        (OUT / f"summary{a.tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장", OUT / f"summary{a.tag}.json")


if __name__ == "__main__":
    main()
