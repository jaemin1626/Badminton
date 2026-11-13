"""경기 상태 모델 (실험): 선수 4명의 위치·속도·관절 시계열 → 프레임마다 경기 상태.

--states 1 : '여기서 서브' 확률만 (서브 시각 라벨만 있을 때)
--states 4 : 대기 / 준비 / 서브 / 랠리 네 가지 (랠리 끝 E 라벨로). 프레임 상태는 라벨에서 만든다:
    서브 = 서브 시각 ± half, 준비 = 그 앞 READY 초, 랠리 = 서브 뒤 ~ 랠리 끝, 나머지 = 대기.
  모델 출력을 Viterbi 로 '대기→준비→서브→랠리→대기' 순서만 되게 풀어 서브 시각·랠리 끝을 뽑는다.
앞뒤 약 ±4초를 보는 TCN 이라, 랠리 도중 잠깐 멈춘 장면(가짜 서브)과 진짜 서브 준비를 앞뒤 흐름으로 구분하길 기대.

검증: 영상 하나를 빼고 학습 → 뺀 영상에서
  (a) 모델만으로 서브 찾기: 확률 봉우리 = 서브 → 정답과 3초 안 짝 (맞음 / 가짜 / 놓침), 지금 규칙과 비교
  (b) 지금 규칙의 서브 후보마다 모델 점수 → 진짜/가짜 가르기 (지금 규칙·간단 분류기와 비교)

  .venv/bin/python tools/state_model.py --tracks 20161110_match5=경로.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from app import analysis as A  # noqa: E402
import video_train as T  # noqa: E402

W, L, NET = 6.1, 13.4, 6.7
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]   # COCO 좌우 바꾸기
POS_HALF = 0.4      # s, 정답 서브 시각 ± 이만큼을 '서브' 프레임으로
MATCH_TOL = 3.0     # s, 정답과 짝 허용
READY = 2.0         # s, 서브 구간 앞 '준비'
STATES = ["대기", "준비", "서브", "랠리"]
WAIT, READY_S, SERVE, RALLY = range(4)


# ---------------------------------------------------------------- 입력

def frame_feats(tr: dict):
    """[T, 4, F] 선수별 특징 + [T, 2] 쪽 정보. 선수 순서 = 먼 쪽 앞·뒤, 가까운 쪽 앞·뒤 (네트 거리로 매 프레임 정렬)"""
    t = tr["t"].astype(np.float64)
    p, dt = A._interp_smooth(tr["pos"].astype(np.float64), t, 0.45)
    lag = max(1, int(round(0.2 / dt)))
    vel = np.zeros_like(p); vel[lag:-lag] = (p[2 * lag:] - p[:-2 * lag]) / (2 * lag * dt)
    vel = np.nan_to_num(vel)
    box = tr["box"].astype(np.float64); kps = tr["kps"].astype(np.float64)
    h = np.maximum(box[..., 3] - box[..., 1], 1.0)
    cx = (box[..., 0] + box[..., 2]) / 2; cy = (box[..., 1] + box[..., 3]) / 2
    kx = (kps[..., 0] - cx[..., None]) / h[..., None]; ky = (kps[..., 1] - cy[..., None]) / h[..., None]
    kc = kps[..., 2]; ok = kc >= 0.3
    kx = np.where(ok, kx, 0); ky = np.where(ok, ky, 0)
    seen = ~np.isnan(tr["pos"][..., 0])
    known = ~np.isnan(p[..., 0])
    occ = tr["occ"].astype(bool) if tr.get("occ") is not None else np.zeros(seen.shape, bool)
    # 키(박스 높이)를 그 선수 평소 키로 나눔: 웅크림·점프
    hm = np.array([np.nanmedian(np.where(seen[:, k], h[:, k], np.nan)) if seen[:, k].any() else 1.0 for k in range(h.shape[1])])
    hr = np.where(seen, h / np.maximum(hm, 1), 0)
    pp = np.nan_to_num(p)
    sp = np.linalg.norm(vel, axis=-1)
    F = np.concatenate([
        (pp[..., :1] / W - 0.5), ((pp[..., 1:] - NET) / NET), vel / 3, sp[..., None] / 3,
        known[..., None], seen[..., None], occ[..., None], hr[..., None],
        kx, ky, ok,
    ], -1).astype(np.float32)                                   # [T,4, 2+2+1+4+17*3]
    slots = [str(s) for s in tr["slots"]]
    far = [i for i, s in enumerate(slots) if s.startswith("far")]; near = [i for i, s in enumerate(slots) if s.startswith("near")]
    dn = np.where(known, np.abs(pp[..., 1] - NET), 99.0)
    out = np.zeros((len(t), 4, F.shape[-1]), np.float32)
    for j, side in enumerate((far, near)):
        if len(side) == 1:
            out[:, 2 * j] = F[:, side[0]]; continue
        a, b = side
        front_a = dn[:, a] <= dn[:, b]
        out[:, 2 * j] = np.where(front_a[:, None], F[:, a], F[:, b])
        out[:, 2 * j + 1] = np.where(front_a[:, None], F[:, b], F[:, a])
    return out, t


def flip_x(x: np.ndarray) -> np.ndarray:
    """좌우 뒤집기 (코트 x, 속도 x, 관절 x 와 좌우 관절 바꾸기)"""
    y = x.copy()
    y[..., 0] = -y[..., 0]; y[..., 2] = -y[..., 2]
    k0 = 9
    kx = y[..., k0:k0 + 17][..., FLIP]; ky = y[..., k0 + 17:k0 + 34][..., FLIP]; kc = y[..., k0 + 34:k0 + 51][..., FLIP]
    y[..., k0:k0 + 17] = -kx; y[..., k0 + 17:k0 + 34] = ky; y[..., k0 + 34:k0 + 51] = kc
    return y


def labels(t: np.ndarray, marks: list) -> np.ndarray:
    y = np.zeros(len(t), np.float32)
    for m in marks:
        y[np.abs(t - m["t"]) <= POS_HALF] = 1
    return y


def labels4(t: np.ndarray, marks: list) -> np.ndarray:
    """프레임 상태 (0 대기 · 1 준비 · 2 서브 · 3 랠리). 랠리 끝이 없는 서브는 다음 서브 1초 전까지(최대 8초)를 랠리로"""
    y = np.zeros(len(t), np.int64)
    ms = sorted(marks, key=lambda m: m["t"])
    for i, m in enumerate(ms):
        y[(t >= m["t"] - POS_HALF - READY) & (t < m["t"] - POS_HALF)] = READY_S
    for i, m in enumerate(ms):
        end = m.get("end")
        if end is None:
            nxt = ms[i + 1]["t"] - 1.0 if i + 1 < len(ms) else m["t"] + 8
            end = min(m["t"] + 8, nxt)
        y[(t > m["t"] + POS_HALF) & (t <= end)] = RALLY
    for m in ms:
        y[np.abs(t - m["t"]) <= POS_HALF] = SERVE
    return y


def side_labels(t: np.ndarray, marks: list) -> np.ndarray:
    """프레임마다 서브하는 쪽 (1 가까운 쪽 · 0 먼 쪽 · -1 모름/해당 없음). 준비~서브 구간에만"""
    y = np.full(len(t), -1, np.int64)
    for m in marks:
        if m.get("side") in ("near", "far"):
            y[(t >= m["t"] - POS_HALF - READY) & (t <= m["t"] + POS_HALF)] = int(m["side"] == "near")
    return y


def viterbi(t: np.ndarray, P: np.ndarray, mins=(0.3, 0.3, 0.6, 1.0), switch=4.0):
    """P [T,4] 상태 확률 → '대기→준비→서브→랠리→대기' 순서만 되는 상태 열. 상태마다 최소 길이(초).
    상태 하나를 최소 길이만큼의 칸으로 늘려 (마지막 칸만 머무를 수 있음) 짧게 튀는 것을 막는다. switch = 상태 바꿀 때 벌점"""
    dt = float(np.median(np.diff(t)))
    lp = np.log(np.clip(P, 1e-6, 1))
    n = [max(1, int(round(m / dt))) for m in mins]
    sid = [k for k in range(4) for _ in range(n[k])]          # 칸 → 상태
    first = np.cumsum([0] + n[:-1]); last = first + np.array(n) - 1
    S_ = len(sid); T_ = len(t)
    prev = np.full((T_, S_), -1, np.int32); score = np.full(S_, -np.inf)
    score[first[WAIT]:last[WAIT] + 1] = lp[0, WAIT]; score[first[RALLY]:last[RALLY] + 1] = lp[0, RALLY]
    e = lp[:, sid]
    for i in range(1, T_):
        new = np.full(S_, -np.inf); arg = np.full(S_, -1, np.int32)
        for k in range(4):
            a, b = first[k], last[k]
            if b > a:                                         # 칸 안에서 다음 칸으로
                new[a + 1:b + 1] = score[a:b]; arg[a + 1:b + 1] = np.arange(a, b)
            stay = score[b]                                   # 마지막 칸에 머무름
            if stay > new[b]:
                new[b] = stay; arg[b] = b
            pk = (k - 1) % 4                                  # 앞 상태 마지막 칸에서 들어옴
            enter = score[last[pk]] - switch
            if enter > new[a]:
                new[a] = enter; arg[a] = last[pk]
        score = new + e[i]; prev[i] = arg
    st = np.zeros(T_, np.int32); cur = int(np.argmax(score))
    for i in range(T_ - 1, -1, -1):
        st[i] = sid[cur]; cur = prev[i, cur] if i else cur
    return st


def decode(t, st):
    """상태 열 → 서브 시각(서브 구간 가운데)과 그 랠리 끝(뒤따르는 랠리 구간 끝)"""
    out = []; i = 0; T_ = len(st)
    while i < T_:
        if st[i] != SERVE:
            i += 1; continue
        j = i
        while j < T_ and st[j] == SERVE:
            j += 1
        k = j
        while k < T_ and st[k] == RALLY:
            k += 1
        out.append({"t": float((t[i] + t[j - 1]) / 2), "end": float(t[k - 1]) if k > j else None})
        i = k if k > j else j
    return out


# ---------------------------------------------------------------- 모델

class TCN(nn.Module):
    def __init__(self, fin: int, ch: int = 64, dil=(1, 2, 4, 8, 16, 32), drop: float = 0.2, k: int = 1):
        super().__init__()
        self.player = nn.Sequential(nn.Linear(fin, ch), nn.GELU(), nn.Dropout(drop), nn.Linear(ch, ch // 2), nn.GELU())
        self.inp = nn.Conv1d(4 * (ch // 2), ch, 1)
        self.blocks = nn.ModuleList()
        for d in dil:
            self.blocks.append(nn.Sequential(nn.Conv1d(ch, ch, 3, padding=d, dilation=d), nn.BatchNorm1d(ch), nn.GELU(), nn.Dropout(drop),
                                             nn.Conv1d(ch, ch, 1)))
        self.k = k
        self.out = nn.Conv1d(ch, k, 1)

    def forward(self, x):                      # x [B,T,4,F]
        B, Tn, P, Fn = x.shape
        z = self.player(x).reshape(B, Tn, -1).transpose(1, 2)   # [B, 4*ch/2, T]
        z = self.inp(z)
        for b in self.blocks:
            z = z + b(z)
        o = self.out(z)
        return o[:, 0] if self.k == 1 else o    # [B,T] logit · [B,K,T]


def train(vids: list, dev, steps: int = 1500, crop: int = 600, seed: int = 0, player_drop: float = 0.15, ch: int = 64, drop: float = 0.2, k: int = 1,
          side: bool = False):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    fin = vids[0]["x"].shape[-1]
    m = TCN(fin, ch=ch, drop=drop, k=k + side).to(dev); m.side = side; m.ks = k
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    if k == 1:
        pos = sum(v["y"].sum() for v in vids); tot = sum(len(v["y"]) for v in vids)
        lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((tot - pos) / pos / 3, device=dev))
    else:   # 드문 상태(서브·준비)에 무게: 빈도의 -1/2 제곱
        cnt = np.bincount(np.concatenate([v["y"] for v in vids]), minlength=k).astype(np.float64)
        wt = (cnt.sum() / np.maximum(cnt, 1)) ** 0.5; wt /= wt.mean()
        lossf = nn.CrossEntropyLoss(weight=torch.tensor(wt, dtype=torch.float32, device=dev))
    m.train()
    for _ in range(steps):
        xb, yb, sb = [], [], []
        for _ in range(16):
            v = vids[rng.integers(len(vids))]
            s = rng.integers(0, max(1, len(v["y"]) - crop))
            x = v["x"][s:s + crop]; y = v["y"][s:s + crop]
            if side:
                sb.append(v["ys"][s:s + crop])
            if rng.random() < 0.5:
                x = flip_x(x)
            if player_drop:
                x = x.copy()
                for pk in range(4):     # 선수 일부 구간 안 보임 흉내
                    if rng.random() < player_drop:
                        a = rng.integers(0, len(x)); b = a + rng.integers(15, 90)
                        x[a:b, pk] = 0
            xb.append(x); yb.append(y)
        n = min(len(y) for y in yb)
        xb = torch.tensor(np.stack([x[:n] for x in xb]), device=dev); yb = torch.tensor(np.stack([y[:n] for y in yb]), device=dev)
        o = m(xb)
        if side:   # 마지막 채널 = 서브하는 쪽 (가까운 쪽) logit, 라벨 있는 프레임만
            sy = torch.tensor(np.stack([y[:n] for y in sb]), device=dev)
            msk = sy >= 0
            loss = lossf(o[:, :k], yb)
            if msk.any():
                loss = loss + nn.functional.binary_cross_entropy_with_logits(o[:, k][msk], sy[msk].float())
        else:
            loss = lossf(o, yb)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    m.eval()
    return m


@torch.no_grad()
def predict(m, x: np.ndarray, dev) -> np.ndarray:
    """k=1: [T] 서브 확률 · k=4: [T,4] 상태 확률 (좌우 뒤집은 것과 평균)"""
    if getattr(m, "side", False):   # [T,5] = 상태 4 + 서브하는 쪽이 가까운 쪽일 확률
        f = lambda o: torch.cat([torch.softmax(o[:, :m.ks], 1)[0].T, torch.sigmoid(o[:, m.ks:])[0].T], 1)
    else:
        f = (lambda o: torch.sigmoid(o)[0]) if m.k == 1 else (lambda o: torch.softmax(o, 1)[0].T)
    p1 = f(m(torch.tensor(x[None], device=dev))).cpu().numpy()
    p2 = f(m(torch.tensor(flip_x(x)[None], device=dev))).cpu().numpy()
    return (p1 + p2) / 2


# ---------------------------------------------------------------- 평가

def peaks(t, p, thr, gap=3.5):
    """확률 봉우리 → 서브 시각 (gap 안에서는 큰 것 하나)"""
    idx = np.argsort(-p); keep = []
    for i in idx:
        if p[i] < thr:
            break
        if all(abs(t[i] - t[j]) >= gap for j in keep):
            keep.append(i)
    return sorted(t[i] for i in keep), [p[i] for i in sorted(keep, key=lambda i: t[i])]


def match(truth: list, found: list, tol=MATCH_TOL):
    """정답 시각·찾은 시각 1:1 짝 (가까운 것부터) → (맞음, 가짜, 놓침, 시각 오차들)"""
    pairs = sorted((abs(a - b), i, j) for i, a in enumerate(truth) for j, b in enumerate(found) if abs(a - b) <= tol)
    ui, uj, err = set(), set(), []
    for d, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); err.append(found[j] - truth[i])
    return len(ui), len(found) - len(uj), len(truth) - len(ui), err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", action="append", default=[])
    ap.add_argument("--videos", default="20261108_match1,20261108_match2,20261108_match3,20261108_match4,20161110_match5")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--gpu", default="cuda:0")
    ap.add_argument("--out", default="")
    ap.add_argument("--ch", type=int, default=64)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--half", type=float, default=POS_HALF)
    ap.add_argument("--states", type=int, default=1, choices=(1, 4))
    ap.add_argument("--ready", type=float, default=READY)
    ap.add_argument("--side", action="store_true", help="서브하는 쪽(먼/가까운) 채널도 학습 (--states 4)")
    a = ap.parse_args()
    globals()["POS_HALF"] = a.half; globals()["READY"] = a.ready
    K = a.states
    dev = torch.device(a.gpu if torch.cuda.is_available() else "cpu")
    over = dict(s.split("=", 1) for s in a.tracks)
    data = T.build(over, ROOT / "data" / "video_train_cache.pkl", set(a.videos.split(",")))
    vids = []
    for v in data:
        tr = A.load_tracks(v["tr"])
        x, t = frame_feats(tr)
        vids.append({"vid": v["vid"], "x": x, "t": t, "y": labels(t, v["marks"]) if K == 1 else labels4(t, v["marks"]),
                     "ys": side_labels(t, v["marks"]), "marks": v["marks"], "cands": v["cands"],
                     "pos": {r["k"] for r in v["rows"]}})
    print(f"입력 {vids[0]['x'].shape[-1]}개 특징 × 선수 4 · 영상 {len(vids)}", flush=True)

    res, full, sides = {}, {}, {}
    for v in vids:
        rest = [u for u in vids if u["vid"] != v["vid"]]
        ps = []
        for s in range(a.seeds):
            t0 = time.time()
            m = train(rest, dev, a.steps, seed=s, ch=a.ch, drop=a.drop, k=K, side=a.side)
            ps.append(predict(m, v["x"], dev))
        p = np.mean(ps, 0)
        if K == 4:
            full[v["vid"]] = p[:, :4]; p = p[:, SERVE]
            if a.side:
                sides[v["vid"]] = np.mean(ps, 0)[:, 4]
        res[v["vid"]] = p
        print(f"  {v['vid']} 학습 {time.time() - t0:.0f}초/회", flush=True)
    if a.out:
        np.savez(a.out, **res, **{f"full_{k}": p for k, p in full.items()}, **{f"side_{k}": p for k, p in sides.items()})
    if K == 4:
        eval_states(vids, full)
    if sides:
        eval_side(vids, sides)

    # (a) 모델만으로 서브 찾기
    print("\n(a) 모델 봉우리 = 서브 (정답과 3초 안 짝) · 지금 규칙 = 서브 후보(예비·시도 빼고)")
    base = [0, 0, 0]; berr = []
    for v in vids:
        tt = [m_["t"] for m_ in v["marks"]]
        c = [e["t"] for e in v["cands"] if not e.get("rescued") and not e.get("no_rally")]
        tp, fp, fn, er = match(tt, c); base[0] += tp; base[1] += fp; base[2] += fn; berr += er
    print(f"  지금 규칙        맞음 {base[0]:3d} · 가짜 {base[1]:3d} · 놓침 {base[2]:3d} · 시각 오차 중앙 {np.median(np.abs(berr)):.2f}초")
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
        s_ = [0, 0, 0]; er_all = []
        for v in vids:
            f, _ = peaks(v["t"], res[v["vid"]], thr)
            tp, fp, fn, er = match([m_["t"] for m_ in v["marks"]], f); s_[0] += tp; s_[1] += fp; s_[2] += fn; er_all += er
        print(f"  모델 (기준 {thr:.1f})  맞음 {s_[0]:3d} · 가짜 {s_[1]:3d} · 놓침 {s_[2]:3d} · 시각 오차 중앙 {np.median(np.abs(er_all)):.2f}초")

    # (b) 규칙 후보마다 모델 점수
    print("\n(b) 규칙 서브 후보(218개)마다 모델 점수 = 정지 구간 ±0.5초 안 최대 확률")
    sc, yy = [], []
    for v in vids:
        for i, e in enumerate(v["cands"]):
            msk = (v["t"] >= e["t_still"] - 0.5) & (v["t"] <= e["t_end"] + 0.5)
            sc.append(float(res[v["vid"]][msk].max()) if msk.any() else 0.0); yy.append(i in v["pos"])
    sc = np.array(sc); yy = np.array(yy)
    for thr in (0.2, 0.3, 0.4, 0.5):
        print(f"  기준 {thr:.1f}: 진짜→가짜 {((sc < thr) & yy).sum():2d} · 가짜→진짜 {((sc >= thr) & ~yy).sum():2d} · 합 {((sc >= thr) != yy).sum()}")
    for lo, hi in ((0.1, 0.7), (0.15, 0.6)):
        sure = (sc < lo) | (sc >= hi)
        print(f"  확신 구간(<{lo} 또는 ≥{hi}): {sure.sum()}개 중 틀림 {(sure & ((sc >= hi) != yy)).sum()} · 애매 {(~sure).sum()}")


def eval_side(vids, sides):
    """정답 서브마다 서브 시각 ±0.5초 평균 '가까운 쪽' 확률 → 쪽 맞힘 (규칙 판정 p_near_alg 와 비교)"""
    ok = n = sure = sure_ok = 0
    for v in vids:
        for m_ in v["marks"]:
            if m_.get("side") not in ("near", "far"):
                continue
            msk = np.abs(v["t"] - m_["t"]) <= 0.5
            p = float(sides[v["vid"]][msk].mean()); n += 1
            ok += (p >= 0.5) == (m_["side"] == "near")
            if abs(p - 0.5) >= 0.3:
                sure += 1; sure_ok += (p >= 0.5) == (m_["side"] == "near")
    print(f"\n(d) 서브하는 쪽 (정답 서브 시각에서): {ok}/{n} 맞음 · 확신(≥0.8 또는 ≤0.2) {sure}개 중 {sure_ok} 맞음")


def eval_states(vids, full):
    """상태 4개: 프레임 정확도 · Viterbi 로 푼 서브 시각과 랠리 끝"""
    print("\n(s) 상태 4개 · 프레임 맞힘 (정답 상태별 recall)")
    conf = np.zeros((4, 4), int)
    for v in vids:
        pr = full[v["vid"]].argmax(1)
        np.add.at(conf, (v["y"], pr), 1)
    for k in range(4):
        print(f"  {STATES[k]}: {conf[k, k] / max(1, conf[k].sum()):.1%}  (" + " · ".join(f"{STATES[j]} {conf[k, j]}" for j in range(4)) + ")")
    print(f"  전체 {np.trace(conf) / conf.sum():.1%}")
    for sw in (2.0, 4.0, 8.0):
        tot = [0, 0, 0]; er = []; ends = []; eok = [0, 0]
        for v in vids:
            st = viterbi(v["t"], full[v["vid"]], switch=sw)
            ev = decode(v["t"], st)
            truth = [m_["t"] for m_ in v["marks"]]
            tp, fp, fn, e_ = match(truth, [e["t"] for e in ev]); tot[0] += tp; tot[1] += fp; tot[2] += fn; er += e_
            # 랠리 끝: 정답 서브와 짝지은 서브의 끝 비교
            for m_ in v["marks"]:
                if m_.get("end") is None:
                    continue
                c = [e for e in ev if abs(e["t"] - m_["t"]) <= MATCH_TOL and e["end"] is not None]
                if not c:
                    continue
                e = min(c, key=lambda e: abs(e["t"] - m_["t"]))
                d = e["end"] - m_["end"]; ends.append(d); eok[0] += abs(d) <= 1.0; eok[1] += abs(d) <= 2.0
        ends = np.array(ends)
        print(f"  Viterbi (벌점 {sw:.0f}) 서브 맞음 {tot[0]:3d} · 가짜 {tot[1]:3d} · 놓침 {tot[2]:3d} · 시각 오차 중앙 {np.median(np.abs(er)):.2f}초"
              f" | 랠리 끝 {len(ends)}개: 오차 중앙 {np.median(np.abs(ends)):.2f}초 · 1초 안 {eok[0] / len(ends):.0%} · 2초 안 {eok[1] / len(ends):.0%}")


if __name__ == "__main__":
    main()
