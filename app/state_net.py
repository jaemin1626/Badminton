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
IMG_MODEL = Path(__file__).parent / "assets" / "state_img.pt"   # 이미지도 보는 상태 모델 (tools/state_img_train.py). 있으면 MODEL 과 평균
CLF = Path(__file__).parent / "assets" / "serve_clf.json"   # 서브 후보 판별기 (tools/serve_clf.py: 규칙이 잡은 가짜 후보로 학습)
CLF_NAMES = ["p_serve", "log_p", "준비", "뒤 랠리", "앞 랠리", "정지 길이", "pre_rally", "view", "팀 확신", "예비", "no_rally",
             "앞 간격", "뒤 간격"]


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


class TCNImg(TCN):
    """TCN + 화면 이미지 특징(DINOv2 CLS, 영상 평균 뺌·표준화) 한 갈래를 더함"""
    def __init__(self, fin: int, ch: int = 64, drop: float = 0.2, k: int = 4, dimg: int = 384):
        super().__init__(fin, ch=ch, drop=drop, k=k)
        self.img = nn.Sequential(nn.Dropout(0.3), nn.Linear(dimg, ch), nn.GELU(), nn.Dropout(drop), nn.Linear(ch, ch))

    def forward(self, x, im):                  # x [B,T,4,F] · im [B,T,384]
        B, Tn, P, Fn = x.shape
        z = self.player(x).reshape(B, Tn, -1).transpose(1, 2)
        z = self.inp(z) + self.img(im).transpose(1, 2)
        for b in self.blocks:
            z = z + b(z)
        return self.out(z)


def img_feats(t: np.ndarray, scene: dict, mu: np.ndarray, sd: np.ndarray):
    """상태 모델 시각 t 에 맞춘 이미지 특징 (원본, 좌우 반전). 영상 평균을 빼고 학습 때 평균·표준편차로 맞춤"""
    st = np.asarray(scene["t"], np.float64)
    idx = np.clip(np.searchsorted(st, t), 0, len(st) - 1)
    e, ef = np.asarray(scene["emb"], np.float32), np.asarray(scene["emb_flip"], np.float32)
    c = e.mean(0)
    return (((e - c)[idx] - mu) / sd).astype(np.float32), (((ef - c)[idx] - mu) / sd).astype(np.float32)


@torch.no_grad()
def predict_img(m, x: np.ndarray, im: np.ndarray, im_f: np.ndarray, dev) -> np.ndarray:
    f = lambda a, b: torch.softmax(m(torch.tensor(a[None], device=dev), torch.tensor(b[None], device=dev)), 1)[0].T.cpu().numpy()
    return (f(x, im) + f(flip_x(x), im_f)) / 2


@lru_cache(maxsize=1)
def load_img():
    """이미지 상태 모델 묶음 → ([TCNImg], mu, sd) (없으면 None)"""
    if not IMG_MODEL.exists():
        return None
    z = torch.load(IMG_MODEL, map_location="cpu", weights_only=False)
    ms = []
    for sd_ in z["models"]:
        m = TCNImg(z["fin"], ch=z.get("ch", 64), k=z.get("k", 4))
        m.load_state_dict(sd_); m.eval(); ms.append(m)
    return ms, np.asarray(z["mu"], np.float32), np.asarray(z["sd"], np.float32)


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


def state_probs(tr: dict, scene: dict | None = None):
    """추적 결과 → (t[T], P[T,4]) 상태 확률 (모델 여러 개 평균). 모델이 없으면 None.
    화면 특징(scene)과 이미지 상태 모델이 있으면 관절 모델 확률과 이미지 모델 확률을 반씩 평균"""
    ms = load()
    if not ms:
        return None
    x, t = frame_feats(tr)
    dev = torch.device("cpu")
    P = np.mean([predict(m, x, dev) for m in ms], 0)
    mi = load_img() if scene is not None and len(scene.get("t", [])) else None
    if mi is not None:
        im, im_f = img_feats(t, scene, mi[1], mi[2])
        P = (P + np.mean([predict_img(m, x, im, im_f, dev) for m in mi[0]], 0)) / 2
    return t, P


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


def cand_feats(t: np.ndarray, P: np.ndarray, cands: list, pad: float = 0.5) -> np.ndarray:
    """서브 후보마다 진짜/가짜 가르는 특징 (CLF_NAMES 순서). 후보는 시각 순"""
    out = []
    for i, e in enumerate(cands):
        ts, te = e.get("t_still", e["t"]), max(e["t"], e.get("t_end", e["t"]))
        m = (t >= ts - pad) & (t <= te + pad)
        ma = (t > te) & (t <= te + 4)        # 서브 뒤 4초: 랠리가 이어지나
        mb = (t >= ts - 3) & (t < ts)        # 정지 앞 3초: 랠리 중이었나 (랠리 중 잠깐 멈춤)
        ps = float(P[m, SERVE].max()) if m.any() else 0.0
        out.append([ps, np.log(ps + 1e-3), P[m, READY_S].max() if m.any() else 0, P[ma, RALLY].mean() if ma.any() else 0,
                    P[mb, RALLY].mean() if mb.any() else 0, te - ts, e.get("pre_rally", 0.0), e.get("view", 1.0),
                    abs(e.get("p_near", .5) - .5) * 2, 1.0 if e.get("rescued") else 0.0, 1.0 if e.get("no_rally") else 0.0,
                    min(30, e["t"] - cands[i - 1]["t"]) / 30 if i else 1.0,
                    min(30, cands[i + 1]["t"] - e["t"]) / 30 if i + 1 < len(cands) else 1.0])
    return np.array(out, float).reshape(len(cands), len(CLF_NAMES))


@lru_cache(maxsize=1)
def load_clf():
    if not CLF.exists():
        return None
    import json
    z = json.load(open(CLF, encoding="utf-8"))
    return np.array(z["mu"]), np.array(z["sd"]), np.array(z["w"]), float(z["b"])


def clf_proba(X: np.ndarray, clf) -> np.ndarray:
    mu, sd, w, b = clf
    return 1 / (1 + np.exp(-(((X - mu) / sd) @ w + b)))


TCN_ADD_PS = 0.4      # 규칙이 놓친 서브를 상태 모델로 더할 때: 서브 상태 확률이 이 이상
TCN_ADD_RALLY = 2.0   #   그 뒤 랠리가 이 초 이상 이어짐
TCN_ADD_GAP = 3.0     #   기존 후보와 이 초 이상 떨어짐
IN_RALLY = 0.9        # 후보 정지 앞뒤 구간 '랠리' 확률 평균이 이 이상이면 랠리 한가운데 (점수 계산이 서브로 못 씀, 확률도 아주 낮을 때만)


def tcn_extra(tr: dict, cands: list, t: np.ndarray, P: np.ndarray) -> list:
    """규칙(find_serves)이 놓쳤지만 상태 모델이 확실히 서브(뒤에 랠리)로 본 곳 → 새 서브 후보.
    느슨한 규칙(1명 흔들림 허용)으로 그 근처 후보가 있으면 그것을 쓰고(서버 쪽 단서 있음), 없으면 쪽을 모르는 후보(p_near 0.5)."""
    A = _A()
    ev = [e for e in decode(t, viterbi(t, P)) if e["end"] is not None and e["end"] - e["t"] >= TCN_ADD_RALLY]
    have = [(c.get("t_still", c["t"]), max(c["t"], c.get("t_end", c["t"]))) for c in cands]
    new, rel = [], None
    for e in ev:
        m = np.abs(t - e["t"]) <= 1.0
        if not m.any() or P[m, SERVE].max() < TCN_ADD_PS:
            continue
        if any(a - TCN_ADD_GAP <= e["t"] <= b + TCN_ADD_GAP for a, b in have):
            continue
        if rel is None:
            import dataclasses
            rel = A.find_serves(tr, "doubles", dataclasses.replace(A.Params(), still_allow=1, rescue_gap=0, keep_alt=0.0))
        near = [c for c in rel if abs(c["t"] - e["t"]) <= 2.0 and not c.get("no_rally")]
        if near:
            c = dict(min(near, key=lambda c: abs(c["t"] - e["t"])))
        else:
            i = int(np.argmin(np.abs(tr["t"] - e["t"])))
            c = {"t": round(e["t"], 3), "t_still": round(e["t"] - 0.5, 3), "t_end": round(e["t"] + 0.3, 3),
                 "frame": int(tr["frames"][i]), "frame_still": int(tr["frames"][i]), "p_near": 0.5, "view": 0.0, "pre_rally": 0.0}
        c["rescued"] = True; c["tcn"] = True
        new.append(c); have.append((c.get("t_still", c["t"]), max(c["t"], c.get("t_end", c["t"]))))
    return new


def in_rally(t: np.ndarray, P: np.ndarray, c: dict, pad: float = 1.0) -> bool:
    m = (t >= c.get("t_still", c["t"]) - pad) & (t <= max(c["t"], c.get("t_end", c["t"])) + pad)
    return bool(m.any() and P[m, RALLY].mean() >= IN_RALLY)


def add_p_serve(tr: dict, cands: list, pad: float = 0.5, tol: float = 1.5, scene: dict | None = None) -> bool:
    """서브 후보마다
    p_state   = (정지 시작 − pad ~ 서브 시각·정지 끝 + pad) 안 '서브' 상태 확률 최대
    p_serve   = 진짜 서브일 확률. 판별기(serve_clf.json, 정답 영상의 가짜 후보로 학습)가 있으면 그 값, 없으면 p_state
    rally_end = 상태 열(Viterbi)에서 이 후보에 짝지은 서브 뒤 랠리가 끝난 시각 (점수를 랠리 끝에 올리는 데 씀)
    모델 없으면 False"""
    r = state_probs(tr, scene)
    if r is None:
        return False
    t, P = r
    extra = tcn_extra(tr, cands, t, P)          # 규칙이 놓친 서브를 상태 모델로 더함 (확실한 것만)
    if extra:
        cands.extend(extra); cands.sort(key=lambda c: c["t"])
    X = cand_feats(t, P, cands, pad)
    clf = load_clf()
    pc = clf_proba(X, clf) if clf is not None and len(cands) else X[:, 0]
    for c, x, q in zip(cands, X, pc):
        c["p_state"] = round(float(x[0]), 3); c["p_serve"] = round(float(q), 3)
        c["in_rally"] = in_rally(t, P, c)
    ev = decode(t, viterbi(t, P))
    used = set()
    for c in sorted(cands, key=lambda c: -c["p_state"]):   # 확률 높은 후보부터 가까운 모델 서브와 1:1
        lo, hi = c.get("t_still", c["t"]) - tol, max(c["t"], c.get("t_end", c["t"])) + tol
        best = min((k for k, e in enumerate(ev) if k not in used and lo <= e["t"] <= hi and e["end"] is not None),
                   key=lambda k: abs(ev[k]["t"] - c["t"]), default=None)
        if best is not None:
            used.add(best); c["rally_end"] = round(ev[best]["end"], 2)
    return True
