"""경기 상태 모델 (대기 · 준비 · 서브 · 랠리): 선수 4명의 위치·속도·관절 시계열 → 프레임마다 상태 확률.

운영 분석에서는 서브 후보마다 '진짜 서브일 확률'(p_serve)을 붙여, 점수 계산(analysis._score_events)이
쓰기·빼기를 그 확률로 저울질하게 한다 (랠리 중 잠깐 멈춤 · 쉬는 중 서 있기 같은 가짜 서브를 줄임).
학습: tools/state_model.py (실험) · tools/state_train.py (정답 라벨 전부로 학습해 app/assets/state_model.pt 저장)
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

W, L, NET = 6.1, 13.4, 6.7
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]   # COCO 좌우 바꾸기
WAIT, READY_S, SERVE, RALLY = range(4)
MODEL = Path(__file__).parent / "assets" / "state_model.pt"


def frame_feats(tr: dict):
    """[T, 4, F] 선수별 특징 + [T, 2] 쪽 정보. 선수 순서 = 먼 쪽 앞·뒤, 가까운 쪽 앞·뒤 (네트 거리로 매 프레임 정렬)"""
    t = tr["t"].astype(np.float64)
    p, dt = _A()._interp_smooth(tr["pos"].astype(np.float64), t, 0.45)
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


def _A():
    from . import analysis   # analysis 가 이 모듈을 부를 수도 있어 늦게 불러온다
    return analysis


def flip_x(x: np.ndarray) -> np.ndarray:
    """좌우 뒤집기 (코트 x, 속도 x, 관절 x 와 좌우 관절 바꾸기)"""
    y = x.copy()
    y[..., 0] = -y[..., 0]; y[..., 2] = -y[..., 2]
    k0 = 9
    kx = y[..., k0:k0 + 17][..., FLIP]; ky = y[..., k0 + 17:k0 + 34][..., FLIP]; kc = y[..., k0 + 34:k0 + 51][..., FLIP]
    y[..., k0:k0 + 17] = -kx; y[..., k0 + 17:k0 + 34] = ky; y[..., k0 + 34:k0 + 51] = kc
    return y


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


@lru_cache(maxsize=1)
def load():
    """저장된 모델 묶음(시드 여러 개) → [TCN] (없으면 None). CPU 에서 돈다."""
    if not MODEL.exists():
        return None
    z = torch.load(MODEL, map_location="cpu", weights_only=False)
    ms = []
    for sd in z["models"]:
        m = TCN(z["fin"], ch=z.get("ch", 64), k=z.get("k", 4))
        m.load_state_dict(sd); m.eval(); ms.append(m)
    return ms


def state_probs(tr: dict):
    """추적 결과 → (t[T], P[T,4]) 상태 확률 (모델 여러 개 평균). 모델이 없으면 None"""
    ms = load()
    if not ms:
        return None
    x, t = frame_feats(tr)
    return t, np.mean([predict(m, x, torch.device("cpu")) for m in ms], 0)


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


def add_p_serve(tr: dict, cands: list, pad: float = 0.5, tol: float = 1.5) -> bool:
    """서브 후보마다
    p_serve   = (정지 시작 − pad ~ 서브 시각·정지 끝 + pad) 안 '서브' 상태 확률 최대
    rally_end = 상태 열(Viterbi)에서 이 후보에 짝지은 서브 뒤 랠리가 끝난 시각 (점수를 랠리 끝에 올리는 데 씀)
    모델 없으면 False"""
    r = state_probs(tr)
    if r is None:
        return False
    t, P = r
    ps = P[:, SERVE]
    for c in cands:
        lo, hi = c.get("t_still", c["t"]) - pad, max(c["t"], c.get("t_end", c["t"])) + pad
        m = (t >= lo) & (t <= hi)
        c["p_serve"] = round(float(ps[m].max()) if m.any() else 0.0, 3)
    ev = decode(t, viterbi(t, P))
    used = set()
    for c in sorted(cands, key=lambda c: -c["p_serve"]):   # 확률 높은 후보부터 가까운 모델 서브와 1:1
        lo, hi = c.get("t_still", c["t"]) - tol, max(c["t"], c.get("t_end", c["t"])) + tol
        best = min((k for k, e in enumerate(ev) if k not in used and lo <= e["t"] <= hi and e["end"] is not None),
                   key=lambda k: abs(ev[k]["t"] - c["t"]), default=None)
        if best is not None:
            used.add(best); c["rally_end"] = round(ev[best]["end"], 2)
    return True
