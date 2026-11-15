"""코트 자동 찾기: 프레임 한 장(+ 그 프레임 사람 발 위치) → 코트(m)→픽셀 호모그래피 → 코트 지정 화면용 점·라인.

사용자가 고치기 전 '1차' 값이다. 엔드라인 뒤·대각선에서 찍은 화면을 가정한다 (네트가 화면에서 가로).

1) 라인 후보 : Lab 각 채널의 top-hat / black-hat (가는 밝은·어두운 줄). 가는 줄(원본)과 굵은 줄(절반 해상도)을
               각각 주변 대비로 잘라 합친다. 색이 달라도(나무 바닥 초록 라인 · 초록 매트 흰 라인) 잡힌다
2) 바닥       : 화면 아래 가운데 색과 비슷하게 이어진 영역. 벽·천장·관중석 직선을 버린다
3) 직선       : Hough 선분 → 소실점 두 개로 두 묶음 (코트 세로 라인 · 가로 라인)
4) 후보       : 묶음마다 직선 2개 × 실제 코트 라인 값 대응 → 호모그래피 수만 개를 한꺼번에 계산
5) 고르기     : 코트 라인을 그려 라인 후보 위에 놓인 화면 길이(px) − 라인이 없는 바닥에 그은 길이,
               + 사람 발이 먼 쪽·가까운 쪽 반코트에 2명씩 들어가나. 상위 후보를 거리 변환으로 다듬어 다시 채점
"""
from __future__ import annotations

import itertools
import math

import cv2
import numpy as np

from . import court as C

W, L, NET = C.W, C.L, C.NET
XS = [0.0, C.SIDE_SGL, W / 2, W - C.SIDE_SGL, W]                          # 세로 라인 x
YS = [0.0, C.LONG_DBL, NET - C.SHORT, NET + C.SHORT, L - C.LONG_DBL, L]   # 가로 라인 y
PEOPLE_W = 0.08     # 사람 1명(반코트당 2명까지) 들어갈 때 점수(최고 점수 대비)
TOP = 30            # 다듬어 볼 후보 수


def model_lines():
    out = [((0, y), (W, y)) for y in YS]
    out += [((x, 0), (x, L)) for x in (0, C.SIDE_SGL, W - C.SIDE_SGL, W)]
    out += [((W / 2, 0), (W / 2, NET - C.SHORT)), ((W / 2, NET + C.SHORT), (W / 2, L))]
    return out


def _samples(n_per_m=3.0):
    pts, nxt = [], []
    for (a, b) in model_lines():
        k = max(4, int(math.hypot(b[0] - a[0], b[1] - a[1]) * n_per_m))
        s = np.linspace(0, 1, k)
        pts.append(np.stack([a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s], 1))
        nxt += [True] * (k - 1) + [False]
    return np.concatenate(pts), np.array(nxt)


MS, NEXT = _samples()   # 코트 라인 표본 (m), 같은 라인에서 다음 표본과 이어지는지


# ---------------------------------------------------------------- 1·2) 라인 후보 · 바닥 · 직선

def _ridge1(src, ks):
    r = np.zeros(src.shape[:2], np.float32)
    for k in ks:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        for c in range(3):
            ch = src[..., c]
            th = cv2.morphologyEx(ch, cv2.MORPH_TOPHAT, ker); bh = cv2.morphologyEx(ch, cv2.MORPH_BLACKHAT, ker)
            r = np.maximum(r, (1.0 if c == 0 else 2.0) * np.maximum(th, bh))
    bg = cv2.blur(r, (81, 81))
    return ((r / (bg + 3.0) > 2.5) & (r > 6)).astype(np.uint8)


def line_mask(im):
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2Lab).astype(np.float32)
    h, w = im.shape[:2]
    m = _ridge1(lab, (7, 13))
    sm = cv2.resize(lab, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    return m | cv2.resize(_ridge1(sm, (11, 21)), (w, h), interpolation=cv2.INTER_NEAREST)


def floor_mask(im, scale=4):
    h, w = im.shape[:2]
    sm = cv2.GaussianBlur(cv2.resize(im, (w // scale, h // scale), interpolation=cv2.INTER_AREA), (5, 5), 0)
    lab = cv2.cvtColor(sm, cv2.COLOR_BGR2Lab).astype(np.float32)
    hh, ww = lab.shape[:2]
    ref = lab[int(hh * 0.75):, int(ww * 0.2):int(ww * 0.8)].reshape(-1, 3)
    med = np.median(ref, 0); wt = np.array([0.5, 1.0, 1.0])
    d = np.linalg.norm((lab - med) * wt, axis=2)
    thr = max(10.0, np.percentile(np.linalg.norm((ref - med) * wt, axis=1), 90) * 1.8)
    m = cv2.morphologyEx((d < thr).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    _, cc, _, _ = cv2.connectedComponentsWithStats(m)
    bottom = cc[-3:, :].ravel(); bottom = bottom[bottom > 0]
    if not len(bottom):
        return np.ones((h, w), np.uint8)
    m = cc == np.bincount(bottom).argmax()
    top = np.where(m.any(0), m.argmax(0), hh)          # 열마다 가장 위 바닥 픽셀 아래는 모두 바닥 (사람·물건 구멍)
    m = (np.arange(hh)[:, None] >= top[None, :]).astype(np.uint8)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)


def hough_lines(mask):
    w = mask.shape[1]
    segs = cv2.HoughLinesP(mask * 255, 1, np.pi / 720, threshold=60, minLineLength=w * 0.05, maxLineGap=12)
    if segs is None:
        return np.zeros((0, 3)), np.zeros(0), np.zeros((0, 4))
    segs = segs.reshape(-1, 4).astype(np.float64)
    ln = np.cross(np.c_[segs[:, :2], np.ones(len(segs))], np.c_[segs[:, 2:], np.ones(len(segs))])
    ln /= np.linalg.norm(ln[:, :2], axis=1, keepdims=True)
    return ln, np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]), segs


# ---------------------------------------------------------------- 3) 소실점 · 묶음

def _consistent(segs, vp, tol_deg=1.5):
    """선분 방향과 (선분 가운데 → 소실점) 방향의 각도 차가 tol 안인 선분"""
    mid = (segs[:, :2] + segs[:, 2:]) / 2
    d = segs[:, 2:] - segs[:, :2]
    to = np.broadcast_to(vp[:2], mid.shape) if abs(vp[2]) < 1e-9 else vp[:2] / vp[2] - mid
    c = np.abs((d * to).sum(1)) / (np.linalg.norm(d, axis=1) * np.linalg.norm(to, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(c, -1, 1))) < tol_deg


def _vanishing(lines, wts, segs, exclude=None):
    idx = [i for i in np.argsort(-wts)[:40] if exclude is None or not exclude[i]]
    best, bv = -1.0, None
    for i, j in itertools.combinations(idx, 2):
        vp = np.cross(lines[i], lines[j])
        if np.linalg.norm(vp) < 1e-12:
            continue
        vp = vp / np.linalg.norm(vp)
        ok = _consistent(segs, vp)
        if exclude is not None:
            ok &= ~exclude
        s = wts[ok].sum()
        if s > best:
            best, bv = s, vp
    return bv


def _family(wts, segs, vp, merge_px=10.0):
    """소실점을 지나는 선분 → 같은 직선끼리 합친 대표 직선 [(line, weight)] (무게 큰 순)"""
    out = []
    for i in np.where(_consistent(segs, vp))[0]:
        mid = np.r_[(segs[i, :2] + segs[i, 2:]) / 2, 1.0]
        ln = np.cross(mid, vp); ln = ln / (np.linalg.norm(ln[:2]) + 1e-12)
        out.append((ln, wts[i], mid))
    out.sort(key=lambda o: math.atan2(o[0][1], o[0][0]) % math.pi)
    groups = []
    for o in out:
        if groups and abs(groups[-1][0][0] @ o[2]) < merge_px:
            groups[-1].append(o)
        else:
            groups.append([o])
    fam = [(max(g, key=lambda o: o[1])[0], sum(o[1] for o in g)) for g in groups]
    return sorted(fam, key=lambda f: -f[1])


# ---------------------------------------------------------------- 4) 후보

def _homs(src, dst):
    """src[N,4,2] (코트) → dst[N,4,2] (픽셀) 호모그래피 [N,3,3]"""
    N = len(src)
    A = np.zeros((N, 8, 8)); b = np.zeros((N, 8))
    z, o = np.zeros(N), np.ones(N)
    for k in range(4):
        X, Y = src[:, k, 0], src[:, k, 1]; x, y = dst[:, k, 0], dst[:, k, 1]
        A[:, 2 * k] = np.stack([X, Y, o, z, z, z, -x * X, -x * Y], 1)
        A[:, 2 * k + 1] = np.stack([z, z, z, X, Y, o, -y * X, -y * Y], 1)
        b[:, 2 * k] = x; b[:, 2 * k + 1] = y
    ok = np.abs(np.linalg.det(A)) > 1e-12
    h = np.zeros((N, 8)); h[ok] = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
    return np.concatenate([h, np.ones((N, 1))], 1).reshape(N, 3, 3)[ok]


def project(H, pts):
    """H[N,3,3], pts[M,2] → 픽셀 [N,M,2], 깊이 부호 [N,M]"""
    q = np.einsum("nij,mj->nmi", H, np.c_[pts, np.ones(len(pts))])
    w = q[..., 2]
    return q[..., :2] / np.where(np.abs(w) < 1e-9, 1e-9, w)[..., None], w


def _hypotheses(famA, famB, n=6):
    """famA = 코트 세로 라인(x 값) 묶음, famB = 가로 라인(y 값) 묶음"""
    src, dst = [], []
    A, B = famA[:n], famB[:n]
    for i, j in itertools.combinations(range(len(A)), 2):
        for k, l in itertools.combinations(range(len(B)), 2):
            P = [np.cross(A[a][0], B[b][0]) for a in (i, j) for b in (k, l)]
            if any(abs(p[2]) < 1e-9 for p in P):
                continue
            P = [p[:2] / p[2] for p in P]
            for xa, xb in itertools.permutations(XS, 2):
                for ya, yb in itertools.permutations(YS, 2):
                    src.append([[xa, ya], [xa, yb], [xb, ya], [xb, yb]]); dst.append(P)
    return _homs(np.array(src, float), np.array(dst, float)) if src else np.zeros((0, 3, 3))


def _sane(H, shape):
    """가까운 쪽 엔드라인이 아래, 왼쪽이 왼쪽, 모두 카메라 앞, 볼록, 크기 그럴듯"""
    h, w = shape
    q, wz = project(H, np.array([[0, 0], [W, 0], [W, L], [0, L], [0, NET], [W, NET]], float))
    ok = (wz > 0).all(1)
    ok &= (q[:, 2, 1] + q[:, 3, 1]) > (q[:, 0, 1] + q[:, 1, 1])
    ok &= (q[:, 1, 0] > q[:, 0, 0]) & (q[:, 2, 0] > q[:, 3, 0])
    P = q[:, :4]
    cr = np.stack([(P[:, (k + 1) % 4, 0] - P[:, k, 0]) * (P[:, (k + 2) % 4, 1] - P[:, (k + 1) % 4, 1])
                   - (P[:, (k + 1) % 4, 1] - P[:, k, 1]) * (P[:, (k + 2) % 4, 0] - P[:, (k + 1) % 4, 0]) for k in range(4)], 1)
    ok &= (cr > 0).all(1) | (cr < 0).all(1)
    nb = np.linalg.norm(q[:, 2] - q[:, 3], axis=1)
    return ok & (nb > 0.15 * w) & (nb < 8 * w)


# ---------------------------------------------------------------- 5) 채점 · 다듬기

def _score(H, hit, floor, miss):
    """코트 라인이 라인 후보 위에 놓인 화면 길이(px) − miss × 라인 없는 바닥에 그은 길이"""
    h, w = hit.shape
    q, wz = project(H, MS)
    x, y = q[..., 0], q[..., 1]
    inside = (wz > 0) & (x >= 0) & (y >= 0) & (x < w - 1) & (y < h - 1)
    xi = np.clip(x, 0, w - 1).astype(int); yi = np.clip(y, 0, h - 1).astype(int)
    inside &= floor[yi, xi]
    on = hit[yi, xi] & inside
    d = np.where(NEXT[None, :-1], np.linalg.norm(np.diff(q, axis=1), axis=2), 0.0)
    z = np.zeros((len(q), 1))
    wt = np.minimum(np.maximum(np.concatenate([d, z], 1), np.concatenate([z, d], 1)), 60.0)
    return (wt * on).sum(1) - miss * (wt * (inside & ~on)).sum(1)


def _players(Hs, feet, margin=0.3):
    """발 위치(px)가 코트 안 먼 쪽·가까운 쪽에 몇 명 (반코트당 2명까지, 최고 4)"""
    if not len(feet):
        return np.zeros(len(Hs))
    q, wz = project(np.linalg.inv(Hs), np.asarray(feet, float))
    ok = (wz > 0) & (q[..., 0] > -margin) & (q[..., 0] < W + margin) & (q[..., 1] > -margin) & (q[..., 1] < L + margin)
    return np.minimum((ok & (q[..., 1] < NET)).sum(1), 2) + np.minimum((ok & (q[..., 1] >= NET)).sum(1), 2)


def _refine(H0, dist):
    """거리 변환(라인 후보까지 px) 위에서 표본 거리 최소화 (멀리 떨어진 표본은 cap 으로 잘라 강건하게)"""
    from scipy.optimize import least_squares
    h, w = dist.shape

    def res(p, cap):
        q, wz = project(np.r_[p, 1.0].reshape(1, 3, 3), MS)
        q = q[0]; ins = (wz[0] > 0) & (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < w - 1) & (q[:, 1] < h - 1)
        x = np.clip(q[:, 0], 0, w - 1.001); y = np.clip(q[:, 1], 0, h - 1.001)
        x0 = x.astype(int); y0 = y.astype(int); fx = x - x0; fy = y - y0
        d = (dist[y0, x0] * (1 - fx) * (1 - fy) + dist[y0, x0 + 1] * fx * (1 - fy)
             + dist[y0 + 1, x0] * (1 - fx) * fy + dist[y0 + 1, x0 + 1] * fx * fy)
        return np.where(ins, np.minimum(d, cap), 0.0)

    p = (H0 / H0[2, 2]).reshape(-1)[:8].copy()
    for cap in (12.0, 5.0):
        p = least_squares(res, p, args=(cap,), x_scale="jac", max_nfev=200).x
    return np.r_[p, 1.0].reshape(3, 3)


def _chunks(fn, Hs, n=5000):
    return np.concatenate([fn(Hs[i:i + n]) for i in range(0, len(Hs), n)]) if len(Hs) else np.zeros(0)


def find(im: np.ndarray, feet=()) -> tuple[np.ndarray | None, dict]:
    """BGR 프레임 → (h_court2px 3x3 또는 None, 정보). feet = 그 프레임 사람 발 위치 [[x,y],...] (px)"""
    h, w = im.shape[:2]
    floor = cv2.dilate(floor_mask(im), np.ones((21, 21), np.uint8)).astype(bool)
    mask = line_mask(im) & floor
    lines, wts, segs = hough_lines(mask)
    if len(segs):
        e = segs.astype(int)
        cx = lambda v: np.clip(v, 0, w - 1); cy = lambda v: np.clip(v, 0, h - 1)
        keep = floor[cy(e[:, 1]), cx(e[:, 0])] & floor[cy(e[:, 3]), cx(e[:, 2])]
        lines, wts, segs = lines[keep], wts[keep], segs[keep]
    if len(lines) < 4:
        return None, {"why": "바닥에서 코트 라인을 거의 찾지 못했어요"}
    vp1 = _vanishing(lines, wts, segs)
    vp2 = _vanishing(lines, wts, segs, exclude=_consistent(segs, vp1)) if vp1 is not None else None
    if vp2 is None:
        return None, {"why": "코트 라인 방향을 두 가지로 나누지 못했어요"}
    f1, f2 = _family(wts, segs, vp1), _family(wts, segs, vp2)
    Hs = np.concatenate([_hypotheses(f1, f2), _hypotheses(f2, f1)])
    Hs = Hs[_chunks(lambda x: _sane(x, (h, w)), Hs, 20000).astype(bool)] if len(Hs) else Hs
    if not len(Hs):
        return None, {"why": "그럴듯한 코트 후보가 없어요"}
    hit = cv2.dilate(mask, np.ones((7, 7), np.uint8)).astype(bool)
    hit_c = cv2.dilate(mask, np.ones((15, 15), np.uint8)).astype(bool)
    feet = np.asarray(feet, float).reshape(-1, 2)
    # 1차: 넉넉한 허용(±7px)으로 채점 + 사람
    sc = _chunks(lambda x: _score(x, hit_c, floor, 0.5), Hs)
    rank = sc / max(sc.max(), 1e-6) + PEOPLE_W * _chunks(lambda x: _players(x, feet), Hs)
    picked = []
    sub = MS[::7]
    for i in np.argsort(-rank)[: TOP * 4]:
        qi = project(Hs[i:i + 1], sub)[0][0]
        if all(np.abs(qi - project(Hs[j:j + 1], sub)[0][0]).mean() > 15 for j in picked):
            picked.append(i)
        if len(picked) >= TOP:
            break
    # 2차: 다듬고 빡빡하게(±3px, 빈 곳 벌점 1) 다시 채점 + 사람
    dist = cv2.distanceTransform((1 - mask).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float64)
    cands = []
    for i in picked:
        Hr = _refine(Hs[i], dist)
        if _sane(Hr[None], (h, w))[0]:
            cands.append((Hr, float(_score(Hr[None], hit, floor, 1.0)[0]), int(_players(Hr[None], feet)[0])))
    if not cands or max(c[1] for c in cands) <= 0:
        return None, {"why": "코트 라인과 잘 겹치는 후보가 없어요"}
    smax = max(c[1] for c in cands)
    Hb, sb, pb = max(cands, key=lambda c: c[1] / smax + PEOPLE_W * c[2])
    # 확인용: 화면 안 바닥에 그린 코트 라인 중 실제 라인 위에 놓인 비율
    q, wz = project(Hb[None], MS)
    x, y = q[0, :, 0], q[0, :, 1]
    ins = (wz[0] > 0) & (x >= 0) & (y >= 0) & (x < w - 1) & (y < h - 1)
    ins &= floor[np.clip(y, 0, h - 1).astype(int), np.clip(x, 0, w - 1).astype(int)]
    on = ins & hit[np.clip(y, 0, h - 1).astype(int), np.clip(x, 0, w - 1).astype(int)]
    return Hb, {"players": pb, "line_ratio": round(float(on.sum() / max(ins.sum(), 1)), 2), "candidates": int(len(Hs))}


# ---------------------------------------------------------------- 코트 지정 화면용 점·라인

OUTER = [((0, 0), (0, L)), ((W, 0), (W, L)), ((0, 0), (W, 0)), ((0, L), (W, L))]   # 왼쪽·오른쪽 사이드, 먼·가까운 엔드
WIDE = [(0, 0), (0.25, 0.45), (0.5, 1.0), (1.0, 2.0)]   # 화면 밖 여백 (app.js WIDE 와 같게)


def handles(H: np.ndarray, w: int, h: int) -> dict:
    """호모그래피 → {points, lines}: 바깥 네 라인을 라인마다 2곳 + 화면 안에 보이는 네트 기둥 바닥.
    라인 위 2곳은 보이는 구간 양 끝 안쪽. 화면 밖이면 가장 좁은 화면 밖 여백 안쪽 구간에서 고른다."""
    lines = []
    for a, b in OUTER:
        s = np.linspace(0, 1, 400)
        pts = np.stack([a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s], 1)
        q, wz = project(H[None], pts); q = q[0]
        for fx, fy in WIDE:
            ok = (wz[0] > 0) & (q[:, 0] >= -w * fx) & (q[:, 0] <= w * (1 + fx)) & (q[:, 1] >= -h * fy) & (q[:, 1] <= h * (1 + fy))
            idx = np.where(ok)[0]
            if len(idx) >= 2 and np.linalg.norm(q[idx[-1]] - q[idx[0]]) >= 0.08 * w:
                break
        else:
            continue
        i0, i1 = idx[0], idx[-1]
        k0, k1 = int(round(i0 + (i1 - i0) * 0.1)), int(round(i1 - (i1 - i0) * 0.1))
        lines.append({"line": [list(a), list(b)], "px": [[round(float(v), 1) for v in q[k0]], [round(float(v), 1) for v in q[k1]]]})
    points = []
    for c in ((0, NET), (W, NET)):
        q, wz = project(H[None], np.array([c], float))
        x, y = q[0, 0]
        if wz[0, 0] > 0 and 0 <= x < w and 0 <= y < h:
            points.append({"court": [float(c[0]), float(c[1])], "px": [round(float(x), 1), round(float(y), 1)]})
    return {"points": points, "lines": lines}
