"""분석 파이프라인.

1) track()          : 검출 → 설정 프레임에서 지정한 선수·심판으로 앞뒤 추적 → 선수만 Pose
2) find_serves()    : 4명 정지 구간 → 서브 대형 확인 → 서버 쪽(far/near) 단서 계산
3) score_events()   : 점수 상태머신 (랠리포인트, 짝/홀 위치 규칙, 게임 종료·코트 교대)

팀은 '네트 어느 쪽에 있는가'로 정한다. 같은 게임 안에서는 팀이 네트를 넘지 않으므로
슬롯은 위치(far/near) 기준으로 추적하고, 위치 → 팀 매핑은 점수 상태머신이 게임별로 정한다.
"""
from __future__ import annotations

import csv
import json
import dataclasses
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from . import court as C

# ---------------------------------------------------------------- 파라미터
def _saved_weights() -> dict:
    """서브 팀 판단 가중치: tools/video_train.py --save 가 영상 정답 라벨로 맞춘 값 (app/assets/serve_weights.json). 없으면 {}"""
    try:
        return json.loads((Path(__file__).parent / "assets" / "serve_weights.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


_SW = _saved_weights()


@dataclass
class Params:
    sample_fps: float = 15.0      # 분석 프레임레이트 (원본보다 크면 원본 사용)
    det_conf: float = 0.30
    det_iou: float = 0.65         # 사람 NMS. 서브 때 앞뒤로 겹쳐 선 팀원이 지워지지 않게 0.5보다 높게
    batch: int = 8
    still_speed: float = 0.55     # m/s, 이보다 느리면 정지
    still_min: float = 0.3        # s, 정지가 이만큼 지속되면 서브 후보 (실제 서브 41개 기준 0.3~0.5초짜리가 많았다)
    merge_gap: float = 0.5        # s, 짧은 끊김은 하나의 정지 구간으로
    rally_speed: float = 1.6      # m/s, 서브 사이에 랠리(빠른 움직임)가 있었는지
    min_serve_gap: float = 3.5    # s, 서브 이벤트 최소 간격
    rally_window: float = 2.5     # s, 정지가 끝나고 이 안에 랠리가 시작돼야 서브
    box_front: float = 0.7        # m, 서비스 코트 앞쪽 여유 (숏 서비스 라인보다 네트 쪽으로)
    box_back: float = 0.4         # m, 서비스 코트 뒤쪽 여유 (복식 롱 서비스 라인보다 뒤로)
    require_diagonal: float = 0.0  # 1이면 서버·리시버가 대각선이어야 서브로 인정 (match.mp4에서 진짜 서브 9개를 버려서 기본은 끔)
    serve_lag: float = 1.4        # s, 서브 시각 = 정지가 끝난 때 − serve_lag (실제 서브는 정지 끝보다 평균 1.4초 앞)
    smooth: float = 0.45          # s, 위치 평활 창
    occ_max: float = 3.0          # s, '가려짐'(다른 사람 뒤에 숨음)으로 볼 최대 시간
    occ_overlap: float = 0.3      # 마지막 박스가 지금 검출 박스에 이만큼(자기 면적 대비) 덮이면 가려짐
    occ_reappear: float = 1.0     # m, 다시 나온 위치가 이보다 멀면 가려진 동안 움직인 것 → 추정 취소
    rally_min: float = 0.5        # s, 두 정지 구간 사이 빠른 움직임이 이보다 짧으면 랠리가 아니라 서브 준비 중 자리 잡기
    # 서버 쪽(가까운/먼) 판단 가중치. serve_weights.json 이 있으면 그 값 (영상 정답 라벨로 로지스틱 회귀, 영상 하나씩 빼고 검증)
    # 괄호 안 기본값 = 예전에 라벨 영상 3개로 손으로 맞춘 값
    w_xc: float = _SW.get("w_xc", 1.8)          # 앞사람이 센터라인에 붙어 섰나 (서버는 센터라인 가까이) — 양쪽 차이, m
    w_pdx: float = _SW.get("w_pdx", 1.2)        # 팀원이 앞사람 바로 뒤 일직선에 섰나 (좌우 거리) — 양쪽 차이, m
    w_dnet: float = _SW.get("w_dnet", 0.5)      # 앞사람이 네트에 더 가까이 섰나 — 양쪽 차이, m
    w_form: float = _SW.get("w_form", 1.8)      # 대형 점수(팀원이 바로 뒤 · 가려짐 포함) 차이
    w_pose: float = _SW.get("w_pose", 0.0)      # 서브 자세
    w_onset: float = _SW.get("w_onset", 0.0)    # 정지 끝에 손목 먼저 움직인 쪽
    short_still: float = 0.6      # s, 서브 사이가 너무 가까울 때 앞 정지가 이보다 짧고 뒤 정지가 2배 넘게 길면 뒤쪽을 서브로
    facing_max: float = 0.05      # 가까운 쪽 두 명이 서로 짝 쪽을 보는 정도(코가 어깨 중심에서 짝 쪽으로, 키 대비)가 둘 다 이보다 크면 서브 아님 (쉬며 마주 보고 이야기). 1이면 끔
    rear_drop: float = 0.0        # (실험 중 · 기본 끔) 1이면 팀원과 겹친 뒷사람 위치를 서브 판정에서 버리고 보간 (발 위치가 튀어 가짜 움직임이 생김)
    # 추적 후보: 발이 코트 안(약간의 여유)인 사람만
    court_side: float = 0.5       # m, 사이드라인 밖 허용
    court_end: float = 1.0        # m, 엔드라인 뒤 허용
    edge_px: int = 4              # 박스가 화면 가장자리에서 이만큼 안이면 '잘림' → 발 위치를 모르니 후보 제외
    max_speed: float = 7.0        # m/s, 한 샘플 사이 이동 한계 = max_speed × 지난 시간 + gate_noise
    gate_noise: float = 0.8       # m, 발 위치 오차 여유
    gate_max: float = 4.0         # m, 오래 놓쳐도 한 번에 이보다 멀리 건너뛰지 않음 (2초 넘게 놓치면 다시 찾기)
    still_allow: float = 0.0      # 정지 판단에서 빨라도 되는 사람 수 (기본 0 · 다시 찾기 단계에서만 1)
    rescue_gap: float = 15.0      # s, 서브 사이가 이보다 길게 비면 그 안에서 1명 흔들림을 허용해 다시 찾기 (0이면 끔)
    no_rally: float = 1.0         # 1이면 서브 대형은 맞는데 뒤에 랠리가 없는 정지도 '서브 시도'로 남김 (서브 실수 · 다시 서브). 0이면 버림
    retry_gap: float = 8.0        # s, 랠리 없는 서브 시도 뒤 이 안에 다시 서브 대형이면 같은 서브를 다시 한 것 → 앞 시도 하나로 묶음
    front_amb: float = 0.5        # m, 한쪽 두 명의 네트 거리 차이가 이보다 작으면 앞사람이 애매 → 반대쪽 앞사람과 대각선인 사람을 앞사람으로 (0이면 끔)
    still_occ: float = 0.0        # 1이면 가려진 선수와 다시 나타난 직후는 정지 판단에서 뺌 (실험 중)
    still_px: float = 0.0         # 1이면 정지 판단에 화면 속 움직임(키 대비)도 써서 먼 쪽 위치 흔들림을 무시 (실험 중)
    lost_out: float = 0.1         # m, 마지막 위치가 라인 밖으로 이보다 멀면 '놓침'으로 보고 다시 찾기 (먼 쪽은 앞뒤 위치가 흔들려 라인 바로 뒤로 찍히기도 함)
    off_radius: float = 1.0       # m, 지정한 심판 자리 주변은 항상 선수 후보에서 제외
    # (실험 중 · 기본 끔) 1이면 규칙이 지우던 후보를 지우지 않고 '예비'(alt)로 남긴다. 쓸지는 서브 확률·점수 계산이 정한다.
    #   A: 짧은 랠리를 랠리로 못 봐서 두 정지 중 하나로 묶거나 대체하던 것, B: 직전 서브와 min_serve_gap 안이라 버리던 것
    keep_alt: float = 0.0


def slots_for(mode: str):
    return ["far0", "far1", "near0", "near1"] if mode == "doubles" else ["far0", "near0"]


# ---------------------------------------------------------------- 1) 추적
def _iou(a, b) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0]); ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    i = iw * ih
    return float(i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9))


def _read_samples(cap, total: int, step: int, batch: int, stop=None):
    """샘플 프레임을 batch개씩 (이미지 목록, 프레임 번호 목록)으로 돌려준다."""
    fidx, imgs, idx = 0, [], []
    while True:
        if stop is not None and stop.is_set():
            raise InterruptedError("취소됨")
        if fidx % step == 0:
            ok, img = cap.read()
            if not ok:
                break
            imgs.append(img); idx.append(fidx)
            if len(imgs) == batch:
                yield imgs, idx
                imgs, idx = [], []
        elif not cap.grab():
            break
        fidx += 1
    if imgs:
        yield imgs, idx


def track(video_path: str, cfg: dict, models, progress=None, params: Params = Params(), stop=None, cache=None, cam=None):
    """선수 추적. 반환: dict(frames, t, pos[S,N,2], box[S,N,4], conf[S,N], kps[S,N,17,3], occ[S,N],
    slots, fps, step, off_box[S,K,4]).

    1) 검출 패스  : 샘플 프레임마다 사람 검출 + 코트 근처 사람만 Pose. cache 경로를 주면 결과를 저장해 두고
                    다음부터는 영상을 다시 읽지 않는다 (매칭 규칙만 바꿔 다시 돌릴 때 수십 초).
    2) 매칭       : 설정 프레임(ref_frame)에서 사용자가 지정한 선수·심판 박스로 시작해
                    앞으로 한 번, 뒤로 한 번 추적한다. 심판 자리 사람은 선수 후보에서 뺀다.
    3) 발 위치    : 매칭된 선수는 발목 관절로 발 위치를 보정

    occ=1 은 '가려짐' 추정값: 직접 보이지 않지만 마지막 박스가 다른 사람 박스에 덮여 있어
    그 자리에 그대로 서 있다고 본 것 (예: 복식 서브 때 서버 뒤에 선 팀원).

    cam = camera.load_or_solve 결과: 중간에 카메라가 움직였으면 구간마다 다른 화면→코트 변환을 쓴다.
    """
    from . import camera as CAM
    det, pose = models
    H = np.array(cfg["homography"], np.float64)
    mode = cfg.get("match", {}).get("mode", "doubles")
    slots = slots_for(mode)
    per_side = len(slots) // 2
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or cfg.get("fps", 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps / params.sample_fps))
    prog = progress or (lambda p, m: None)

    # ---- 설정 프레임에서 지정한 선수(슬롯)·심판 박스
    init_box, default = {}, {}
    for side in ("far", "near"):
        pl = []
        for tm in cfg.get("teams", {}).values():
            if tm.get("side") == side:
                pl += list(zip([tuple(p) for p in tm.get("court_pos", [])], tm.get("bboxes", [])))
        pl.sort(key=lambda p: p[0][0])
        base_y = C.NET / 2 if side == "far" else C.NET * 1.5
        for i in range(per_side):
            s = f"{side}{i}"
            if i < len(pl):
                default[s] = np.array(pl[i][0], float); init_box[s] = np.array(pl[i][1], float)
            else:
                default[s] = np.array((C.W * (i + 1) / (per_side + 1), base_y), float)
    officials = [o for o in cfg.get("officials", []) if o.get("bbox")]
    K = len(officials)

    # ---- 1) 검출 패스 (+ 코트 근처 사람 Pose). 같은 영상·같은 검출 설정이면 저장해 둔 결과를 쓴다
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    key = {"total": total, "step": step, "det_conf": params.det_conf, "det_iou": params.det_iou, "size": [fw, fh], "v": 1}
    data = None
    if cache is not None:
        try:
            z = np.load(cache, allow_pickle=False)
            if json.loads(str(z["key"])) == key:
                data = {k: z[k] for k in ("frames", "det", "det_si", "kp", "posed")}
        except Exception:  # noqa: BLE001  (없거나 깨졌으면 새로 만든다)
            data = None
    if data is None:
        frames_l, det_l, si_l, kp_l, posed_l = [], [], [], [], []
        si = 0
        for imgs, idx in _read_samples(cap, total, step, params.batch, stop):
            ds = det(imgs, conf=params.det_conf, iou=params.det_iou)
            # Pose는 코트 근처(넉넉히)에 발이 있는 사람만 (관중석 사람까지 돌리면 느리다). 묶음 전체를 한 번에 추론
            nears = []
            for d, Hf in zip(ds, CAM.homography_for(cam, idx, H)):
                cxy = C.to_court(Hf, np.c_[(d[:, 0] + d[:, 2]) / 2, d[:, 3]]) if len(d) else np.zeros((0, 2))
                nears.append([j for j in range(len(d)) if C.in_play(cxy[j])])
            kps_b = pose.multi([(img, d[nr]) for img, d, nr in zip(imgs, ds, nears)])
            for d, nr, kb in zip(ds, nears, kps_b):
                kp = np.zeros((len(d), 17, 3), np.float32); posed = np.zeros(len(d), bool)
                if nr:
                    kp[nr] = kb; posed[nr] = True
                det_l.append(d[:, :5]); si_l.append(np.full(len(d), si, np.int32)); kp_l.append(kp); posed_l.append(posed)
                si += 1
            frames_l += idx
            prog(0.95 * min(idx[-1] / max(total, 1), 1.0), f"사람 찾기 · 자세 추정 {idx[-1]:,} / {total:,} 프레임")
        data = {"frames": np.array(frames_l, np.int32),
                "det": np.concatenate(det_l) if det_l else np.zeros((0, 5), np.float32),
                "det_si": np.concatenate(si_l) if si_l else np.zeros(0, np.int32),
                "kp": np.concatenate(kp_l).astype(np.float16) if kp_l else np.zeros((0, 17, 3), np.float16),
                "posed": np.concatenate(posed_l) if posed_l else np.zeros(0, bool)}
        if cache is not None:
            np.savez_compressed(cache, key=json.dumps(key), **data)
    else:
        prog(0.9, "저장해 둔 검출 결과를 씀 (영상 다시 읽지 않음)")
    cap.release()
    frames = list(data["frames"])
    starts = np.searchsorted(data["det_si"], np.arange(len(frames) + 1))
    Hs = CAM.homography_for(cam, np.array(frames), H)   # 샘플마다 화면→코트 (카메라가 움직였으면 구간별)
    dets = []
    for si in range(len(frames)):
        d = data["det"][starts[si]:starts[si + 1]]
        cxy = C.to_court(Hs[si], np.c_[(d[:, 0] + d[:, 2]) / 2, d[:, 3]]) if len(d) else np.zeros((0, 2))
        dets.append((d, cxy))
    S, N = len(frames), len(slots)
    frames = np.array(frames, np.int32)
    pos = np.full((S, N, 2), np.nan, np.float32)
    box = np.full((S, N, 4), np.nan, np.float32)
    conf = np.zeros((S, N), np.float32)
    kps = np.zeros((S, N, 17, 3), np.float32)
    occ = np.zeros((S, N), np.uint8)
    src = np.full((S, N), -1, np.int64)          # 가려짐 추정값이 어느 샘플 위치를 복사했나
    jidx = np.full((S, N), -1, np.int64)         # 매칭된 검출 번호 (샘플 안에서)
    off_box = np.full((S, K, 4), np.nan, np.float32)
    if S == 0:
        return dict(frames=frames, t=frames / fps, pos=pos, box=box, conf=conf, kps=kps, occ=occ,
                    slots=np.array(slots), fps=np.float32(fps), step=np.int32(step), off_box=off_box)

    ref = int(np.clip(round(int(cfg.get("ref_frame", 0)) / step), 0, S - 1))
    occ_n = max(1, int(round(params.occ_max * fps / step)))
    gap_n = max(1, int(round(2.0 * fps / step)))

    # ---- 2) 매칭: ref에서 앞으로, ref-1에서 뒤로
    dt_s = step / fps
    off_fixed = [np.array(o["court_pos"], float) if o.get("court_pos") else
                 C.to_court(H, [[(o["bbox"][0] + o["bbox"][2]) / 2, o["bbox"][3]]])[0] for o in officials]

    def in_court(xy) -> bool:
        x, y = xy
        return -params.court_side <= x <= C.W + params.court_side and -params.court_end <= y <= C.L + params.court_end

    def outside(xy) -> float:   # 코트 라인 밖으로 나간 거리 (m, 안이면 0)
        x, y = xy
        return max(0.0, -x, x - C.W) + max(0.0, -y, y - C.L)

    def cut(b) -> bool:   # 화면 가장자리에서 잘린 박스: 발 위치를 알 수 없다
        e = params.edge_px
        return b[0] <= e or b[2] >= fw - e or b[3] >= fh - e

    def run(order):
        last = {s: (default[s], ref) for s in slots}         # 마지막 위치(추정 포함), 샘플
        seen = {s: (ref, default[s], init_box[s]) if s in init_box else None for s in slots}
        for si in order:
            d, cxy = dets[si]
            used = set()
            # (a) 심판: 지정한 자리 주변(off_radius)에서만 찾는다. 기준 자리는 옮기지 않는다
            #     (마지막 위치를 따라가게 하면 옆을 지나간 선수에게 심판이 옮겨 가 버린다)
            for k, (fp, ob) in enumerate(zip(off_fixed, (np.array(o["bbox"], float) for o in officials))):
                best, bc = None, 1e9
                for j in range(len(d)):
                    if j in used:
                        continue
                    dd = float(np.linalg.norm(cxy[j] - fp)); ov = _iou(ob, d[j])
                    if dd < params.off_radius or ov > 0.4:
                        c = dd - 2 * ov
                        if c < bc:
                            best, bc = j, c
                if best is not None:
                    used.add(best); off_box[si, k] = d[best, :4]
            near_off = lambda j: any(np.linalg.norm(cxy[j] - fp) < params.off_radius for fp in off_fixed)
            # (b) 설정 프레임: 지정한 박스와 가장 많이 겹치는 검출을 그대로 쓴다
            if si == ref:
                for s, ib in init_box.items():
                    ov = [(_iou(ib, d[j]), j) for j in range(len(d)) if j not in used]
                    if ov and max(ov)[0] > 0.3:
                        j = max(ov)[1]; k = slots.index(s); used.add(j)
                        box[si, k] = d[j, :4]; conf[si, k] = d[j, 4]; pos[si, k] = cxy[j]; jidx[si, k] = j
                        last[s] = (cxy[j], si); seen[s] = (si, cxy[j].copy(), d[j, :4].copy())
            # (c) 나머지 슬롯: 쪽마다 헝가리안
            for side in ("far", "near"):
                ss = [s for s in slots if s.startswith(side) and np.isnan(box[si, slots.index(s), 0])]
                # 후보: 발이 코트 안(여유 포함)이고, 화면에서 잘리지 않았고, 심판 자리가 아닌 사람
                cand = [j for j in range(len(d)) if j not in used and not near_off(j) and not cut(d[j])
                        and in_court(cxy[j]) and C.side_of(cxy[j][1]) == side]
                if not ss or not cand:
                    continue
                cost = np.zeros((len(ss), len(cand)))
                for a, s in enumerate(ss):
                    lp, ls = last[s]
                    # 라인 밖에 머물던 칸은 '놓친 상태'로 보고 다시 찾는다 (라인 옆에 가만히 선 사람에게 계속 붙는 것 방지)
                    recent = abs(si - ls) <= gap_n and outside(lp) < params.lost_out
                    ref_p = lp if recent else default[s]
                    # 지난 시간 동안 사람이 갈 수 있는 거리 안에서만 잇는다 (2초 넘게 놓쳤으면 코트 안 누구든 다시 찾기)
                    gate = min(params.max_speed * dt_s * max(1, abs(si - ls)) + params.gate_noise, params.gate_max)
                    for b, j in enumerate(cand):
                        dd = float(np.linalg.norm(cxy[j] - ref_p))
                        if recent and dd > gate:
                            cost[a, b] = 1e6
                        else:
                            cost[a, b] = (dd if recent else 0.4 * dd) + (1 - d[j, 4]) + 3.0 * outside(cxy[j])
                r, c = linear_sum_assignment(cost)
                for a, b in zip(r, c):
                    if cost[a, b] >= 1e6:
                        continue
                    j = cand[b]; k = slots.index(ss[a]); used.add(j)
                    box[si, k] = d[j, :4]; conf[si, k] = d[j, 4]; pos[si, k] = cxy[j]; jidx[si, k] = j
                    last[ss[a]] = (cxy[j], si); seen[ss[a]] = (si, cxy[j].copy(), d[j, :4].copy())
            # (d) 못 찾은 선수: 마지막 박스가 지금 누군가의 박스에 덮여 있으면 '가려짐'
            for k, sl in enumerate(slots):
                if not np.isnan(box[si, k, 0]) or seen[sl] is None or not len(d):
                    continue
                s_seen, p_seen, b_seen = seen[sl]
                if abs(si - s_seen) > occ_n:
                    continue
                if max(_covered(b_seen, b) for b in d[:, :4]) >= params.occ_overlap:
                    pos[si, k] = p_seen; box[si, k] = b_seen; occ[si, k] = 1; src[si, k] = s_seen
                    last[sl] = (p_seen, si)

    run(range(ref, S))
    run(range(ref - 1, -1, -1))
    prog(0.62, "선수 매칭 완료")

    # ---- 3) 발 위치: 매칭된 선수는 1)에서 구한 관절로 발목 기준 보정
    for si, k in zip(*np.nonzero(jidx >= 0)):
        g = starts[si] + jidx[si, k]
        if occ[si, k] == 0 and data["posed"][g]:
            kk = data["kp"][g].astype(np.float32)
            kps[si, k] = kk
            fx, fy = C.foot_point(box[si, k], kk)
            pos[si, k] = C.to_court(Hs[si], [[fx, fy]])[0]
    prog(1.0, "추적 완료")
    # 가려짐 추정 위치도 발목 보정이 끝난 위치로 맞춘다 (경계에서 가짜 속도가 생기지 않게)
    for s_i, k in zip(*np.nonzero(occ)):
        if src[s_i, k] >= 0:
            pos[s_i, k] = pos[src[s_i, k], k]
    _check_reappear(pos, box, occ, params.occ_reappear)
    return dict(frames=frames, t=frames / fps, pos=pos, box=box, conf=conf, kps=kps, occ=occ,
                slots=np.array(slots), fps=np.float32(fps), step=np.int32(step), off_box=off_box)


def rear_overlap(tr: dict, overlap: float) -> np.ndarray:
    """[S,N] 같은 쪽 팀원과 박스가 겹친 샘플 중 카메라에서 더 먼 사람(가려지는 사람).

    카메라는 near 쪽 끝(y > 13.4) 뒤에 있으므로 코트 y가 작은 사람이 더 멀다:
    far 쪽은 네트에서 먼 사람, near 쪽은 네트에 가까운 사람. 이 사람은 다리가 앞사람에 가려져 박스 아래쪽이나 발목을 앞사람 것으로 읽기 쉽다 → 발 위치가 프레임마다
    1~1.5 m씩 튀어 가짜 속도가 생긴다. 서브 판정에서는 이 샘플 위치를 버리고 앞뒤 값으로 보간한다.
    """
    box, pos, occ = tr["box"], tr["pos"], tr["occ"]
    S, N = occ.shape
    side = [str(s).rstrip("0123456789") for s in tr["slots"]]
    out = np.zeros((S, N), bool)
    for k in range(N):
        for j in range(k + 1, N):
            if side[j] != side[k]:
                continue
            for i in np.flatnonzero(~np.isnan(box[:, k, 0]) & ~np.isnan(box[:, j, 0])):
                if max(_covered(box[i, k], box[i, j]), _covered(box[i, j], box[i, k])) < overlap:
                    continue
                if np.isnan(pos[i, k, 0]) or np.isnan(pos[i, j, 0]):
                    continue
                rear = k if pos[i, k, 1] < pos[i, j, 1] else j
                out[i, rear] = True
    return out & (occ == 0)


def _covered(a, b) -> float:
    """박스 a 면적 중 박스 b에 덮인 비율."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    return float(iw * ih / max((a[2] - a[0]) * (a[3] - a[1]), 1e-6))


def _check_reappear(pos, box, occ, max_move: float):
    """가려짐 구간 뒤에 다시 나온 위치가 멀면, 가려진 동안 움직인 것이므로 추정값을 지운다."""
    S, N = occ.shape
    for k in range(N):
        for a, b in _runs(occ[:, k] == 1):
            # 앞뒤 추적 모두 지원: 양쪽 이웃 중 하나라도 멀리 있으면 그 사이에 움직인 것
            for nb in (a - 1, b + 1):
                if 0 <= nb < S and not np.isnan(pos[nb, k, 0]) and np.linalg.norm(pos[nb, k] - pos[a, k]) > max_move:
                    pos[a:b + 1, k] = np.nan; box[a:b + 1, k] = np.nan; occ[a:b + 1, k] = 0
                    break


def save_tracks(tr: dict, path: Path):
    np.savez_compressed(path, **tr)


def load_tracks(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def write_players_csv(tr: dict, path: Path):
    slots = list(tr["slots"])
    occ = tr.get("occ", np.zeros(tr["pos"].shape[:2], np.uint8))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        head = ["frame", "t", "slot", "side", "occluded", "conf", "x1", "y1", "x2", "y2", "court_x", "court_y"]
        for k in range(17):
            head += [f"kp{k}_x", f"kp{k}_y", f"kp{k}_c"]
        w.writerow(head)
        for i in range(len(tr["frames"])):
            for k, s in enumerate(slots):
                if np.isnan(tr["pos"][i, k, 0]):
                    continue
                row = [int(tr["frames"][i]), round(float(tr["t"][i]), 3), s, s[:-1] if s[-1].isdigit() else s,
                       int(occ[i, k]), round(float(tr["conf"][i, k]), 3), *[round(float(v), 1) for v in tr["box"][i, k]],
                       round(float(tr["pos"][i, k, 0]), 3), round(float(tr["pos"][i, k, 1]), 3)]
                row += [round(float(v), 2) for v in tr["kps"][i, k].ravel()]
                w.writerow(row)


# ---------------------------------------------------------------- 2) 서브 후보
def _interp_smooth(pos: np.ndarray, t: np.ndarray, win: float, max_gap: float = 0.8):
    """[S,N,2] 결측 보간(짧은 구간만) + 이동평균."""
    out = pos.copy()
    S, N, _ = pos.shape
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1 / 15
    w = max(1, int(round(win / dt)))
    for k in range(N):
        for d in range(2):
            v = out[:, k, d]
            good = ~np.isnan(v)
            if good.sum() < 2:
                continue
            gi = np.flatnonzero(good)
            filled = np.interp(np.arange(S), gi, v[gi])
            # 너무 긴 결측은 NaN 유지
            nxt = np.searchsorted(gi, np.arange(S))
            prv = np.clip(nxt - 1, 0, len(gi) - 1)
            nxt = np.clip(nxt, 0, len(gi) - 1)
            gap = (t[gi[nxt]] - t[gi[prv]])
            filled[(~good) & (gap > max_gap)] = np.nan
            if w > 1:
                ker = np.ones(w) / w
                nan = np.isnan(filled)
                f0 = np.where(nan, 0, filled)
                num = np.convolve(f0, ker, "same"); den = np.convolve((~nan).astype(float), ker, "same")
                filled = np.where(nan | (den < 0.5), np.nan, num / np.maximum(den, 1e-9))
            out[:, k, d] = filled
    return out, dt


def _speed(p: np.ndarray, dt: float, lag: float = 0.4):
    L = max(1, int(round(lag / dt / 2)))
    v = np.full(p.shape[:2], np.nan, np.float32)
    v[L:-L] = np.linalg.norm(p[2 * L:] - p[:-2 * L], axis=-1) / (2 * L * dt)
    return v


def _runs(mask: np.ndarray):
    runs, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            runs.append((start, i - 1)); start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _pose_serve_score(kp: np.ndarray) -> tuple[float, float]:
    """한 선수의 관절(17,3)로 '서브 자세' 점수와 신뢰도. 높을수록 서버 같다.

    서버: 셔틀을 든 손과 라켓 손이 허리 앞에서 모여 있음.
    리시버: 라켓을 어깨 위로 들고 대기하는 경우가 많음.
    """
    sh = kp[[5, 6]]; hp = kp[[11, 12]]; wr = kp[[9, 10]]
    c = float(min(sh[:, 2].mean(), hp[:, 2].mean(), wr[:, 2].mean()))
    if c < 0.2:
        return 0.0, 0.0
    msh, mhp = sh[:, :2].mean(0), hp[:, :2].mean(0)
    torso = float(np.linalg.norm(msh - mhp)) + 1e-6
    gap = float(np.linalg.norm(wr[0, :2] - wr[1, :2])) / torso
    raised = float(np.clip((msh[1] - wr[:, 1].min()) / torso, -1, 1.5))  # 손목이 어깨보다 위면 +
    low = float(np.clip((wr[:, 1].mean() - msh[1]) / torso, -1, 1.5))    # 손목이 어깨보다 아래면 +
    score = 1.2 * (0.9 - min(gap, 1.8)) + 0.8 * low - 1.5 * max(raised, 0)
    return score, c


def _wrist_onset(kps_k: np.ndarray, t: np.ndarray, i0: int, i1: int, thr: float = 2.5):
    """i0~i1 구간에서 손목이 몸통 대비 빠르게 움직이기 시작한 시각 (없으면 inf)."""
    for i in range(max(i0, 1), i1):
        a, b = kps_k[i - 1], kps_k[i]
        if min(a[[5, 6, 9, 10, 11, 12], 2].min(), b[[5, 6, 9, 10, 11, 12], 2].min()) < 0.2:
            continue
        torso = np.linalg.norm(a[[5, 6], :2].mean(0) - a[[11, 12], :2].mean(0)) + 1e-6
        ca, cb = a[[11, 12], :2].mean(0), b[[11, 12], :2].mean(0)
        d = max(np.linalg.norm((b[j, :2] - cb) - (a[j, :2] - ca)) for j in (9, 10)) / torso
        if d / max(t[i] - t[i - 1], 1e-3) > thr:
            return float(t[i])
    return math.inf


def _behind_score(mp, ks, front, occ_tail) -> float:
    """앞사람 바로 뒤에 팀원이 서 있는 정도 (0~1). 팀원이 앞사람에게 가려졌으면 1."""
    others = [k for k in ks if k != front]
    if not others:
        return 0.0
    k = others[0]
    if occ_tail[:, k].mean() >= 0.5:
        return 1.0
    dx = abs(mp[k][0] - mp[front][0])
    dd = C.dist_to_net(mp[k]) - C.dist_to_net(mp[front])
    return float(np.clip(1.2 - dx, 0, 1) * np.clip(dd / 1.0, 0, 1))


def _stance(mp, ks, front) -> dict:
    """선 자리: 앞사람과 센터라인 거리(xc), 팀원과 앞사람의 좌우 거리(pdx), 앞사람과 네트 거리(dnet). 모르면 중간값."""
    xc = abs(float(mp[front][0]) - C.W / 2)
    others = [k for k in ks if k != front and not np.isnan(mp[k][0])]
    pdx = abs(float(mp[others[0]][0]) - float(mp[front][0])) if others else 1.2
    return {"xc": xc, "pdx": pdx, "dnet": float(C.dist_to_net(mp[front]))}


TRY_LAG = 0.5   # s, 랠리 없는 서브 시도의 서브 시각 = 정지 시작 + 이만큼


def _insert_tries(out: list, tries: list, fast, dt: float, params, note) -> list:
    """랠리 없는 서브 시도(서브 대형은 맞는데 뒤에 랠리가 없음)를 서브 목록에 끼워 넣는다.

    1) retry_gap 안에 랠리 없이 이어진 시도들은 한 묶음 (옆 코트 셔틀 · 준비 안 됨으로 다시 서브).
    2) 묶음 바로 뒤(retry_gap 안, 사이 랠리 없음)에 랠리 있는 서브가 오면 같은 서브를 다시 한 것 → 뒤쪽 서브 하나로.
    3) 앞 서브 뒤에 랠리 없이 이어진 시도면 앞 랠리 끝나고 서 있는 것 → 버림.
    4) 나머지는 '서브 시도'(no_rally) 로 남김 → 서브 실수 후보. 묶음이면 가장 오래 멈춘 시도(실제 서브)의 자세·시각을 쓴다.
       점수 계산이 최종 점수로 셀지 정한다.
    """
    if not tries:
        return out

    def moved(i_a, i_b):
        return i_b > i_a and float(fast[i_a:i_b].sum()) * dt >= params.rally_min
    groups = []
    for n in tries:
        g = groups[-1] if groups else None
        if g and n["t_still"] - g[-1]["t_end"] <= params.retry_gap and not moved(g[-1]["i1"], n["i0"]):
            g.append(n)
        else:
            groups.append([n])
    add = []
    for g in groups:
        n, last = g[0], g[-1]
        if any(s_["t_still"] < last["t_end"] and s_["t_end"] > n["t_still"] for s_ in out):
            continue
        nxt = next((s_ for s_ in out if s_["t_still"] >= last["t_end"]), None)
        prv = next((s_ for s_ in reversed(out) if s_["t_end"] <= n["t_still"]), None)
        if nxt is not None and nxt["t_still"] - last["t_end"] <= params.retry_gap and not moved(last["i1"], nxt["i0"]):
            # 서브 준비 중 한 번 멈췄다가 다시 자리 잡은 것도 여기에 든다 (아주 흔함) → 서브 시각은 랠리가 시작된 뒤쪽 그대로
            note(n["i0"], last["i1"], "C", f"서브 시도 뒤 {nxt['t_still']:.1f}초에 다시 서브 → 뒤쪽 서브 하나로 묶음")
            nxt["retry"] = len(g) + 1
            if params.keep_alt >= 0.5:   # 예비: 짧은 랠리(서브 실수 · 2구)였을 수도
                m_ = dict(max(g, key=lambda x: x["t_end"] - x["t_still"]))
                ts_ = min(m_["t_still"] + TRY_LAG, m_["t_end"])
                m_.update(t=ts_, frame=int(round(ts_ * (m_["frame"] / max(m_["t"], 1e-6)))) if m_["t"] > 0 else m_["frame_still"],
                          alt=True, alt_why="A 서브 시도 → 뒤 서브로 묶임")
                add.append(m_)
            continue
        if prv is not None and (not moved(prv["i1"], n["i0"]) or n["t_still"] - prv["t_end"] < params.min_serve_gap):
            note(n["i0"], last["i1"], "C", f"끝나고 {params.rally_window}초 안에 랠리 없음 · 앞 서브 랠리 끝나고 서 있음")
            continue
        # 실제 서브 = 묶음에서 가장 오래 멈춘 시도 (중단된 시도는 짧고, 서브 실수 뒤에는 다들 멈춰서 봐서 길다).
        # 서브 실수면 서브 뒤에도 서 있어서 '정지 끝 = 서브'가 늦으므로 서브 시각은 그 시도의 정지 시작 조금 뒤
        n = dict(max(g, key=lambda x: x["t_end"] - x["t_still"]))
        ts = min(n["t_still"] + TRY_LAG, n["t_end"])
        n.update(t=ts, frame=int(round(n["frame"] + (ts - n["t"]) * (n["frame"] - n["frame_still"]) / max(n["t"] - n["t_still"], 1e-6)))
                 if n["t"] > n["t_still"] else n["frame_still"])
        if len(g) > 1:
            n["retry"] = len(g)
        add.append(n)
    return sorted(out + add, key=lambda c: c["t"])


def _serve_changed(a: dict, b: dict) -> bool:
    """두 서브 후보 사이에 점수가 났다고 볼 만한가: 서브하는 쪽이 확실히 바뀌었거나, 양쪽 앞사람이 모두 다른 칸으로 옮겼다."""
    pa, pb = a.get("p_near", .5), b.get("p_near", .5)
    if min(abs(pa - .5), abs(pb - .5)) >= 0.3 and (pa > .5) != (pb > .5):
        return True
    ba, bb = a.get("boxes") or {}, b.get("boxes") or {}
    return (ba.get("far") == ba.get("near") and bb.get("far") == bb.get("near")
            and ba.get("far") is not None and ba.get("far") != bb.get("far"))


def _live_checks(p, v, known, still, t, far, near, params) -> dict:
    """매 샘플마다 서브 조건(A 정지 · B 대형)을 검사한 값. 실험 페이지에서 '지금 왜 서브가 아닌지' 보여 주는 용도.

    서브 판정(find_serves)은 정지 구간 끝쪽 평균 위치로 B를 보지만, 여기서는 그 순간 위치로 본다.
    """
    S = len(t)
    vv = np.where(known, v, -1.0)
    fast_k = vv.argmax(1)
    fast_v = vv.max(1)
    # 지금까지 정지가 이어진 시간
    run_s = np.zeros(S)
    for i in range(1, S):
        run_s[i] = run_s[i - 1] + (t[i] - t[i - 1]) if still[i] and still[i - 1] else 0.0
    lo, hi = C.SHORT - params.box_front, C.NET - C.LONG_DBL + params.box_back
    front = np.full((S, 2), -1, int)
    dist = np.full((S, 2), np.nan)
    box = [[None, None] for _ in range(S)]
    for i in range(S):
        for j, (side, ks) in enumerate((("far", far), ("near", near))):
            kk = [k for k in ks if not np.isnan(p[i, k, 0])]
            if not kk:
                continue
            k = min(kk, key=lambda k: C.dist_to_net(p[i, k]))
            front[i, j] = k
            dist[i, j] = C.dist_to_net(p[i, k])
            box[i][j] = C.service_box(side, p[i, k])
    in_box = (dist >= lo) & (dist <= hi)
    xs = np.array([[p[i, front[i, j], 0] if front[i, j] >= 0 else np.nan for j in range(2)] for i in range(S)])
    return dict(fast_k=fast_k, fast_v=fast_v, run_s=run_s, front=front, dist=dist, box=box,
                in_box=in_box, x=xs, box_range=(lo, hi))


def _facing_partner(tr: dict, near: list, tail: slice):
    """가까운 쪽 두 선수가 서로를 보는 정도 중 작은 값. 각자 코가 어깨 중심에서 짝 방향으로 얼마나 나왔나(키 대비).
    둘 다 +면 마주 봄. 얼굴을 못 보면 None."""
    kps, box = tr.get("kps"), tr.get("box")
    if kps is None or box is None or len(near) != 2:
        return None
    out = []
    for k in near:
        o = near[1] if k == near[0] else near[0]
        r = []
        for i in range(tail.start, tail.stop):
            kp, bk, bo = kps[i][k], box[i][k], box[i][o]
            if kp[0][2] < .3 or kp[5][2] < .3 or kp[6][2] < .3 or np.isnan(bk[0]) or np.isnan(bo[0]):
                continue
            h = bk[3] - bk[1]
            if h <= 1:
                continue
            d = np.sign((bo[0] + bo[2]) / 2 - (bk[0] + bk[2]) / 2)
            r.append((kp[0][0] - (kp[5][0] + kp[6][0]) / 2) / h * d)
        if not r:
            return None
        out.append(float(np.median(r)))
    return min(out)


def find_serves(tr: dict, mode: str = "doubles", params: Params = Params(), debug: dict | None = None):
    """서브 후보 리스트. 각 후보: 시각, 서비스 코트(right/left), near 쪽이 서버일 확률 등.

    debug에 dict를 주면 실험 페이지용 정보를 채운다:
      v[S,N] 선수별 속도, still[S] 정지 여부, runs = 모든 정지 구간과 통과/탈락 이유
    """
    t = tr["t"].astype(np.float64)
    if len(t) < 5:
        return []
    log = [] if debug is not None else None

    def note(a, b, stage, reason, **kw):
        if log is not None:
            log.append(dict(i0=int(a), i1=int(b), t0=float(t[a]), t1=float(t[b]), stage=stage, reason=reason, **kw))
    slots = list(tr["slots"])
    p, dt = _interp_smooth(tr["pos"].astype(np.float64), t, params.smooth)
    if params.rear_drop >= 0.5:   # 속도(정지 판단)만: 팀원과 겹친 뒷사람의 튀는 발 위치를 빼고 보간한 위치로 잰다
        raw = tr["pos"].astype(np.float64).copy(); raw[rear_overlap(tr, params.occ_overlap)] = np.nan
        v = _speed(_interp_smooth(raw, t, params.smooth)[0], dt)
    else:
        v = _speed(p, dt)
    v_rally = v   # 랠리(빠른 움직임) 판단은 m/s 그대로
    if params.still_px >= 0.5 and tr.get("box") is not None:
        # 정지 판단: 화면에서 키 대비 움직인 정도(키 1.7 m 로 환산)도 본다. 먼 쪽은 앞뒤 위치가 몇 픽셀 오차로도
        # 0.5 m 넘게 흔들려 서 있어도 움직이는 것처럼 보이므로, 두 값 중 작은 쪽으로 정지를 판단한다
        bx = tr["box"].astype(np.float64)
        hgt = bx[..., 3] - bx[..., 1]
        foot = np.stack([(bx[..., 0] + bx[..., 2]) / 2, bx[..., 3]], -1) / np.maximum(hgt, 1)[..., None] * 1.7
        foot[np.isnan(p[..., 0])] = np.nan
        fp_, _ = _interp_smooth(foot, t, params.smooth)
        vb = _speed(fp_, dt)
        v = np.where(np.isnan(vb), v, np.fmin(v, vb))
    occ = tr.get("occ")
    occ = np.zeros(p.shape[:2], bool) if occ is None else occ.astype(bool)
    hgt_all = None
    hgt_med = np.full(len(slots), np.nan)
    if tr.get("box") is not None:
        hgt_all = (tr["box"][..., 3] - tr["box"][..., 1]).astype(np.float64)
        hgt_all[occ] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            hgt_med = np.nanmedian(hgt_all, 0)
    far = [i for i, s in enumerate(slots) if s.startswith("far")]
    near = [i for i, s in enumerate(slots) if s.startswith("near")]
    # 정지: 위치를 아는 사람(직접 보임 + 가려짐 추정)은 모두 느려야 하고, 양쪽에 최소 1명씩은 있어야 한다.
    # 위치를 모르는 사람은 판단에서 빼되, 서브마다 '몇 명을 봤는지'로 신뢰도를 낮춘다.
    known = ~np.isnan(v)
    vs = v
    if params.still_occ >= 0.5:
        # 가려진 선수(위치는 추정값)와 다시 나타난 직후(0.5초)는 정지 판단에서 뺀다. 다시 나타날 때 위치가 튀어 가짜 속도가 생긴다
        hid = occ.copy()
        n_after = max(1, int(round(0.5 / dt)))
        for k in range(hid.shape[1]):
            for a_, b_ in _runs(occ[:, k]):
                hid[b_ + 1:b_ + 1 + n_after, k] = True
        vs = np.where(hid, np.nan, v)
    # 정지: 위치를 아는 사람이 모두 느려야 한다 (still_allow 명까지는 빨라도 됨 — 다시 찾기 단계에서만 1)
    calm = (~np.where(~np.isnan(vs), vs < params.still_speed, True)).sum(1) <= int(params.still_allow)
    still = calm & known[:, far].any(1) & known[:, near].any(1)

    # 짧은 끊김 메우기
    gap = int(round(params.merge_gap / dt))
    runs = _runs(still)
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= gap:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    for a, b in merged:
        if 0.3 <= t[b] - t[a] < params.still_min:
            note(a, b, "A", f"정지 {t[b] - t[a]:.1f}초 (기준 {params.still_min}초 미만)")
    runs = [(a, b) for a, b in merged if t[b] - t[a] >= params.still_min]
    if debug is not None:
        debug.update(p=p, v=v, still=still, known=known, live=_live_checks(p, v, known, still, t, far, near, params))

    vfast = np.nan_to_num(v_rally, nan=0.0).max(1)
    fast = vfast > params.rally_speed
    cands = []
    for a, b in runs:
        # 서브 직후 2.5초 안에 랠리(빠른 움직임)가 시작돼야 서브다. 랠리 뒤 잠깐 멈춘 장면을 거른다.
        no_rally = not fast[b:min(len(t), b + int(params.rally_window / dt) + 1)].any()
        if no_rally and params.no_rally < 0.5:
            note(a, b, "C", f"끝나고 {params.rally_window}초 안에 랠리 없음")
            continue
        # 자세는 정지 구간 안쪽(끝 0.3초 전까지)에서 읽는다. 서브 동작이 섞이지 않게.
        tail = slice(max(a, b - int(1.0 / dt)), max(a + 1, b - int(0.3 / dt)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # 모르는 선수는 NaN
            mp = np.nanmean(p[tail], 0)  # [N,2]
        kn = ~np.isnan(mp[:, 0])
        kf, kn_ = [k for k in far if kn[k]], [k for k in near if kn[k]]
        if not kf or not kn_:
            if no_rally:
                note(a, b, "C", f"끝나고 {params.rally_window}초 안에 랠리 없음")
            else:
                note(a, b, "B", "한쪽 코트 선수 위치를 모름")
            continue
        # 앞사람(서버/리시버) = 각 쪽에서 네트에 가장 가까운 사람. 슬롯 번호와 무관.
        # 앞사람은 직접 보이는 사람 중에서 (가려짐 추정 위치는 다른 사람에게 옮겨 붙었을 수 있다). 다 가려졌으면 전체에서
        occ_m = occ[tail].mean(0) if occ is not None else np.zeros(len(slots))
        fi = min([k for k in kf if occ_m[k] < 0.5] or kf, key=lambda k: C.dist_to_net(mp[k]))
        ni = min([k for k in kn_ if occ_m[k] < 0.5] or kn_, key=lambda k: C.dist_to_net(mp[k]))
        # 몇 명을 봤나: 직접 보임 / 가려짐 추정 / 모름
        vis = [k for k in range(len(slots)) if kn[k] and occ[tail, k].mean() < 0.5]
        hid = [k for k in range(len(slots)) if kn[k] and k not in vis]
        n_all = len(slots)
        if len(vis) == n_all:
            view = 1.0
        elif len(vis) + len(hid) == n_all:
            view = 0.8
        elif len(vis) + len(hid) == n_all - 1:
            view = 0.6
        else:
            view = 0.35
        reasons = []
        ok = True
        for k in (fi, ni):
            d = C.dist_to_net(mp[k])
            if (not (C.SHORT - params.box_front <= d <= C.NET - C.LONG_DBL + params.box_back)
                    or not (-0.4 <= mp[k][0] <= C.W + 0.4)):
                ok = False; reasons.append(f"{slots[k]} 서비스 코트 밖 (네트에서 {d:.2f} m)")
        # 앞사람이 애매할 때(두 명이 네트에서 거의 같은 거리에 나란히 섬, 혼복 리시브 등):
        # 반대쪽 앞사람이 확실하면 그 사람과 대각선이 되는 쪽을 앞사람으로 고른다 (서버와 리시버는 대각선)
        if params.front_amb > 0:
            def gap(ks, f):
                o = [k for k in ks if k != f]
                return (min(C.dist_to_net(mp[k]) for k in o) - C.dist_to_net(mp[f])) if o else 9.0
            gf, gn = gap(kf, fi), gap(kn_, ni)
            if gn < params.front_amb <= gf:
                want = C.service_box("far", mp[fi])
                m_ = [k for k in kn_ if C.service_box("near", mp[k]) == want]
                if len(m_) == 1:
                    ni = m_[0]
            elif gf < params.front_amb <= gn:
                want = C.service_box("near", mp[ni])
                m_ = [k for k in kf if C.service_box("far", mp[k]) == want]
                if len(m_) == 1:
                    fi = m_[0]
        bf, bn = C.service_box("far", mp[fi]), C.service_box("near", mp[ni])
        # 칸 판정 믿음 재료: 센터라인에서 떨어진 거리(m) · 그 사람 박스 키(px, 클수록 가까워 위치가 정확) ·
        # 평소 키보다 1.5배 넘게 크거나 0.6배 아래면 '이상한 박스'(관중에게 옮겨 붙음 · 둘이 겹침)
        boxq = {}
        for side_, k_ in (("far", fi), ("near", ni)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                bh_ = float(np.nanmedian(hgt_all[tail, k_])) if hgt_all is not None else float("nan")
            odd = bool(np.isfinite(bh_) and np.isfinite(hgt_med[k_]) and not (0.6 * hgt_med[k_] <= bh_ <= 1.5 * hgt_med[k_]))
            boxq[side_] = {"m": round(abs(float(mp[k_][0]) - C.W / 2), 2), "h": round(bh_, 1) if np.isfinite(bh_) else None, "odd": odd}
        if bf != bn and params.require_diagonal >= 0.5:
            ok = False; reasons.append("대각선 아님")
        # 가까운 쪽 두 명이 서로 마주 보고 서 있으면 쉬는 중 (코트 교대 휴식 등). 서브 때는 둘 다 네트 쪽을 본다
        fc = _facing_partner(tr, near, tail)
        if fc is not None and fc > params.facing_max:
            ok = False; reasons.append(f"가까운 쪽 두 명이 서로 마주 봄 ({fc:.3f})")
        if not ok and no_rally:   # 랠리도 없고 서브 대형도 아님 → 예전처럼 C 로 기록
            note(a, b, "C", f"끝나고 {params.rally_window}초 안에 랠리 없음 · " + " · ".join(reasons))
            continue
        if not ok:
            note(a, b, "B", " · ".join(reasons), front={"far": slots[fi], "near": slots[ni]},
                 pos={s_: [round(float(x), 2) for x in mp[k]] for k, s_ in enumerate(slots) if kn[k]})
            continue
        # 서버 쪽 단서 1: 자세
        sf = sn = 0.0; wf = wn = 0.0
        for i in range(tail.start, tail.stop):
            s1, c1 = _pose_serve_score(tr["kps"][i, fi]); sf += s1 * c1; wf += c1
            s2, c2 = _pose_serve_score(tr["kps"][i, ni]); sn += s2 * c2; wn += c2
        sf = sf / wf if wf else 0.0
        sn = sn / wn if wn else 0.0
        # 서버 쪽 단서 2: 정지가 끝날 때 먼저 손목을 움직인 사람
        e1 = min(len(t) - 1, b + int(0.8 / dt))
        of = _wrist_onset(tr["kps"][:, fi], t, b - int(0.2 / dt), e1)
        on = _wrist_onset(tr["kps"][:, ni], t, b - int(0.2 / dt), e1)
        onset = 0.0
        if math.isfinite(of) or math.isfinite(on):
            onset = 1.0 if on < of else -1.0
        # 서버 쪽 단서 3 (복식): 대형. 서브하는 팀은 팀원이 서버 바로 뒤에 선다(가려지기도 함).
        form = {"far": _behind_score(mp, kf, fi, occ[tail]), "near": _behind_score(mp, kn_, ni, occ[tail])}
        # 서버 쪽 단서 4 (선 자리): 서버는 센터라인에 붙어 서고, 팀원은 바로 뒤 일직선에 선다
        stance = {"far": _stance(mp, kf, fi), "near": _stance(mp, kn_, ni)}
        st_d = {k: stance["far"][k] - stance["near"][k] for k in ("xc", "pdx", "dnet")}
        logit = (params.w_pose * (sn - sf) + params.w_onset * onset + params.w_form * (form["near"] - form["far"])
                 + params.w_xc * st_d["xc"] + params.w_pdx * st_d["pdx"] + params.w_dnet * st_d["dnet"])
        p_near = 1 / (1 + math.exp(-logit))
        cands.append(dict(
            # 서브 시각: 정지가 끝난 때보다 serve_lag 앞 (단, 정지 시작보다 앞으로는 가지 않음)
            i0=int(a), i1=int(b), t_still=float(t[a]), t=float(max(t[a], t[b] - params.serve_lag)), t_end=float(t[b]),
            frame=int(round(max(t[a], t[b] - params.serve_lag) * float(tr["fps"]))), frame_still=int(tr["frames"][a]),
            # 좌우(서비스 코트): 양쪽 앞사람 각각의 판정. 점수 계산은 리시버 쪽 값을 쓴다
            # (서버는 혼복 등에서 센터라인 근처·먼 곳 어디서든 서므로 리시버가 더 믿을 만하다).
            boxes={"far": bf, "near": bn},
            box=bf if bf == bn else (bf if p_near >= 0.5 else bn), p_near=round(p_near, 3), view=view,
            seen={"visible": [slots[k] for k in vis], "hidden": [slots[k] for k in hid]},
            front={"far": slots[fi], "near": slots[ni]},
            pos={s: [round(float(x), 2) for x in mp[k]] for k, s in enumerate(slots) if kn[k]},  # 모르는 선수(NaN)는 뺀다
            cues={"pose_far": round(sf, 2), "pose_near": round(sn, 2),
                  "onset": "near" if onset > 0 else ("far" if onset < 0 else None),
                  "formation": {k: round(v_, 2) for k, v_ in form.items()},
                  "stance": {sd: {k: round(v_, 2) for k, v_ in d_.items()} for sd, d_ in stance.items()},
                  "boxq": boxq},
            **({"no_rally": True} if no_rally else {}),
        ))

    # 랠리 없는 서브 시도는 따로 두고, 랠리가 있는 서브부터 예전 규칙대로 정리한다
    tries = [c for c in cands if c.get("no_rally")]
    cands = [c for c in cands if not c.get("no_rally")]
    # 랠리 잠금: 앞 후보 뒤에 랠리가 없었으면 같은 서브 준비 → 뒤쪽 유지.
    # 랠리가 있었는데 너무 가까우면 랠리 중 멈춤 → 앞쪽 유지.
    out = []
    alts = []   # keep_alt: 지우던 후보를 예비로

    def keep(c_, why_):
        if params.keep_alt >= 0.5:
            alts.append(dict(c_, alt=True, alt_why=why_))
    for c in cands:
        if out:
            prev = out[-1]
            # 사이 랠리: 빠른 움직임이 rally_min초 이상 있어야 랠리로 본다 (자리 잡으며 한두 발 움직인 건 랠리 아님)
            moved = float(fast[prev["i1"]:c["i0"]].sum()) * dt >= params.rally_min
            # 서브 실수 등 랠리가 거의 없던 경우: 서브하는 쪽이나 서브 칸이 확실히 바뀌었으면 점수가 난 것 → 다른 서브
            if not moved and _serve_changed(prev, c):
                moved = True
            if not moved:
                # 뒤 정지가 잠깐(short_still 미만)이고 앞 정지가 2배 넘게 길면, 앞쪽이 서브 준비이고 뒤쪽은 랠리 중 잠깐 멈춤
                d_prev, d_c = prev["t_end"] - prev["t_still"], c["t_end"] - c["t_still"]
                if d_c < params.short_still and d_prev >= 2 * max(d_c, 0.1):
                    note(c["i0"], c["i1"], "C", f"{d_c:.1f}초 잠깐 멈춤 · 앞의 {d_prev:.1f}초 정지가 서브 준비",
                         **{k: c[k] for k in ("box", "boxes", "p_near", "view", "cues", "front")})
                    keep(c, "A 잠깐 멈춤")
                    continue
                note(prev["i0"], prev["i1"], "C", f"사이에 랠리 없이 {c['t_still']:.1f}초에 다시 멈춤 → 뒤쪽 정지로 대체",
                     **{k: prev[k] for k in ("box", "boxes", "p_near", "view", "cues", "front")})
                keep(prev, "A 뒤쪽 정지로 대체됨")
                out[-1] = c
                continue
            if c["t_still"] - prev["t_end"] < params.min_serve_gap:
                # 앞 정지가 아주 짧고(잠깐 섬) 뒤 정지가 훨씬 길면, 뒤쪽이 진짜 서브 준비 → 뒤쪽으로 바꿈
                d_prev, d_c = prev["t_end"] - prev["t_still"], c["t_end"] - c["t_still"]
                if d_prev < params.short_still and d_c >= 2 * max(d_prev, 0.1):
                    note(prev["i0"], prev["i1"], "C", f"{d_prev:.1f}초 잠깐 멈춤 → {c['t_still']:.1f}초부터 {d_c:.1f}초 멈춘 쪽이 서브 준비",
                         **{k: prev[k] for k in ("box", "boxes", "p_near", "view", "cues", "front")})
                    keep(prev, "B 잠깐 멈춤 · 뒤쪽이 서브 준비")
                    out[-1] = c
                    continue
                note(c["i0"], c["i1"], "C", f"직전 서브와 {c['t_still'] - prev['t_end']:.1f}초 (기준 {params.min_serve_gap}초) → 랠리 중 멈춤",
                     **{k: c[k] for k in ("box", "boxes", "p_near", "view", "cues", "front")})
                keep(c, "B 직전 서브와 가까움")
                continue
        out.append(c)
    out = _insert_tries(out, tries, fast, dt, params, note)
    if alts:   # 예비는 정식 후보와 같은 시각이면 빼고 붙인다 (같은 정지가 두 번 들어가지 않게)
        alts = [a_ for a_ in alts if not any(abs(a_["t_still"] - o["t_still"]) < 0.05 for o in out)]
        for a_ in alts:
            note(a_["i0"], a_["i1"], "OK", f"예비 서브 ({a_['alt_why']})")
        out = sorted(out + alts, key=lambda c: c["t"])
    for c in out:
        if c.get("alt"):
            continue
        why = "서브 시도 · 뒤에 랠리 없음 (서브 실수 후보)" if c.get("no_rally") else "서브" + (" (다시 서브)" if c.get("retry") else "")
        note(c["i0"], c["i1"], "OK", why, **{k: c[k] for k in ("box", "boxes", "p_near", "view", "cues", "front", "seen", "pos")})
    for c in out:
        # 정지 직전 4초 동안 누군가 랠리 속도로 뛰던 비율. 높으면 랠리 도중 잠깐 멈춘 것일 수 있다 (최종 점수 맞추기에서 빼기 쉬운 쪽)
        w0 = max(0, c["i0"] - int(round(4.0 / dt)))
        c["pre_rally"] = round(float(fast[w0:c["i0"]].mean()), 2) if c["i0"] > w0 else 0.0
        c.pop("i0"); c.pop("i1")
    # 다시 찾기: 서브 사이가 rescue_gap초 넘게 비면 그 안에서 '4명 중 1명은 흔들려도 됨'으로 한 번 더 찾는다.
    # 한 명만 튀어도(관중에게 옮겨 붙음 · 가려졌다 나타남 · 먼 쪽 위치 흔들림) 정지가 깨져 서브를 통째로 놓치는 것을 줄인다.
    # 전체를 느슨하게 하면 랠리 중 멈춤까지 잡히므로, 비정상적으로 긴 빈 구간에서만 쓴다.
    if params.rescue_gap > 0 and params.still_allow == 0 and out:
        rel = find_serves(tr, mode, dataclasses.replace(params, still_allow=1, rescue_gap=0, keep_alt=0.0))
        t_last = float(t[-1])
        main = [o for o in out if not o.get("alt")] or out
        bounds = [(a_["t_end"], b_["t_still"]) for a_, b_ in zip(main, main[1:])] + [(main[-1]["t_end"], t_last)]
        add = []
        for lo, hi in bounds:
            if hi - lo < params.rescue_gap:
                continue
            for c in rel:
                if c.get("no_rally"):
                    continue
                if lo + params.min_serve_gap <= c["t_still"] and c["t_end"] + params.min_serve_gap <= hi:
                    c = dict(c, rescued=True)
                    add.append(c)
                    lo = c["t_end"]   # 한 빈 구간에 여러 개면 서로도 떨어져 있어야
        if add:
            for c in add:
                note(int(np.searchsorted(t, c["t_still"])), int(np.searchsorted(t, c["t_end"])), "OK",
                     "서브 (긴 빈 구간에서 다시 찾음: 1명 흔들림 허용)")
            out = sorted(out + add, key=lambda c: c["t"])
    if debug is not None:
        debug["runs"] = sorted(log, key=lambda r: r["t0"])
    return out


# ---------------------------------------------------------------- 3) 점수 상태머신
# 게임 규칙. deuce=False면 target 점수를 먼저 내면 끝, True면 2점 차(최대 cap).
# switch_at: 마지막 게임(단판이면 그 게임)에서 한쪽이 이 점수에 먼저 닿으면 코트 교대.
# 경기는 늘 단판 (한 영상 = 한 게임). 예전 설정의 games_to_win 은 무시한다.
RULES = {
    21: dict(deuce=True, cap=30, games_to_win=1, switch_at=11),   # 21점 단판 · 20:20부터 2점 차 · 30점 끝 · 11점 교대
    25: dict(deuce=False, cap=25, games_to_win=1, switch_at=13),  # 25점 단판 · 듀스 없음 · 13점 교대
}
FREE = dict(deuce=False, cap=10 ** 6, games_to_win=1, switch_at=None)   # 자유: 점수 제한 없음 · 점수로 교대 안 함


def rules_for(target, s: dict | None = None) -> dict:
    t = int(target or 0)
    if t <= 0:
        return dict(FREE)
    r = dict(RULES.get(t, dict(deuce=True, cap=t + 9, games_to_win=1, switch_at=(t + 1) // 2)))
    for k in ("deuce", "cap", "switch_at"):   # 설정에서 바꿀 수 있게 (예: {"deuce": true})
        if s and s.get(k) is not None:
            r[k] = type(r[k])(s[k])
    r["games_to_win"] = 1
    return r


def game_over(a: int, b: int, target, rules: dict | None = None) -> bool:
    if not target or int(target) <= 0:   # 자유
        return False
    r = rules or rules_for(target)
    hi, lo = max(a, b), min(a, b)
    if not r["deuce"]:
        return hi >= target
    return hi >= r["cap"] or (hi >= target and hi - lo >= 2)


class Match:
    """경기 상태. 팀 'A'/'B', 위치 'far'/'near'."""

    def __init__(self, s: dict, sides: dict):
        self.target = int(s.get("target", 21) or 0)   # 0 = 자유
        self.rules = rules_for(self.target, s)
        self.games_to_win = self.rules["games_to_win"]
        self.score = {"A": int(s.get("scoreA", 0)), "B": int(s.get("scoreB", 0))}
        self.game = int(s.get("game", 1))
        self.games = []  # 끝난 게임 [{A,B,winner}]
        self.side = dict(sides)  # 팀 → 'far'/'near'
        self.switched_mid = False
        self.started = False
        self.server = s.get("first", "A")
        self.over = False
        self.last_t = None     # 직전에 센 서브 시각 (너무 붙은 두 서브를 둘 다 세지 않게)
        self.last_box = None   # 직전에 센 서브의 (서브 팀, 확실한 칸) — 같은 팀 연속 서브가 같은 칸인지 보는 데
        # 코트 교대 시각(초) 목록. None이면 규칙대로 점수(11·13점 등)로 바꾼다
        sw = s.get("switch_times")
        self.fixed_sw = sorted(float(x) for x in sw) if isinstance(sw, (list, tuple)) and len(sw) else None
        self.sw_i = 0

    def at_time(self, t: float):
        """시각 t의 이벤트를 처리하기 전에, 지나간 교대 시각만큼 코트를 바꾼다."""
        while self.fixed_sw is not None and self.sw_i < len(self.fixed_sw) and t > self.fixed_sw[self.sw_i]:
            self._swap(); self.sw_i += 1

    def clone(self):
        m = Match.__new__(Match)
        m.__dict__ = {k: (v.copy() if isinstance(v, (dict, list)) else v) for k, v in self.__dict__.items()}
        return m

    def team_at(self, side: str) -> str:
        return "A" if self.side["A"] == side else "B"

    def point(self, winner: str):
        """winner가 랠리를 이김. 경기가 끝난 뒤에는 점수를 더 올리지 않는다 (끝난 뒤 장면을 서브로 잘못 본 것)."""
        if self.over:
            return
        self.score[winner] += 1
        self.server = winner
        a, b = self.score["A"], self.score["B"]
        # 마지막 게임(단판이면 그 게임) 중간 코트 교대: 21점 11점, 15점 8점, 25점 13점
        last_game = 2 * self.games_to_win - 1
        if (self.fixed_sw is None and self.rules["switch_at"] and self.game == last_game and not self.switched_mid
                and max(a, b) >= self.rules["switch_at"]):
            self._swap(); self.switched_mid = True
        if game_over(a, b, self.target, self.rules):
            self.games.append({"A": a, "B": b, "winner": winner})
            wins = sum(g["winner"] == winner for g in self.games)
            if wins >= self.games_to_win:
                self.over = True
                return
            self.game += 1
            self.score = {"A": 0, "B": 0}
            self.switched_mid = False
            if self.fixed_sw is None:
                self._swap()

    def _swap(self):
        self.side = {"A": self.side["B"], "B": self.side["A"]}

    def expected_box(self, team: str) -> str:
        return "right" if self.score[team] % 2 == 0 else "left"


# ---------------------------------------------------------------- 코트 교대 자동 감지 (옷 색)
def _torso(img, b):
    """선수 박스에서 상체(가슴~배) 부분."""
    x1, y1, x2, y2 = (float(v) for v in b[:4])
    w, h = x2 - x1, y2 - y1
    c = img[max(int(y1 + h * .18), 0):max(int(y1 + h * .48), 1), max(int(x1 + w * .25), 0):max(int(x2 - w * .25), 1)]
    return c if c.size and c.shape[0] >= 6 and c.shape[1] >= 4 else None


def _hist(c):
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    return (h / (h.sum() + 1e-9)).astype(np.float32)


def _bd(h1, h2) -> float:
    return float(cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA))


def serve_looks(video_path: str, tr: dict, cfg: dict, events: list, cache: dict | None = None) -> list:
    """서브마다 ev['look'] = 옷 색으로 본 '팀 A가 가까운 쪽' 정도 (+면 A가 가까운 쪽 같음).

    설정 프레임에서 고른 팀별 선수 상체 색을 견본으로, 서브 직전 정지 순간 선수 상체 색과 비교한다.
    가까운 쪽은 조명·크기 탓에 늘 한쪽으로 치우치므로 값 자체가 아니라 '경기 중 한 번 뚝 바뀌는 때'를 쓴다.
    cache: {프레임 번호(str): look} — 기준값만 바꿔 다시 계산할 때 영상을 다시 읽지 않게.
    """
    teams = cfg.get("teams") or {}
    if not events or "1" not in teams or "2" not in teams or cfg.get("ref_frame") is None:
        return events
    cache = cache if cache is not None else {}
    todo = []
    for e in events:
        f = int(e.get("frame_still", e.get("frame", 0)))
        if str(f) in cache:
            e["look"] = cache[str(f)]
        else:
            todo.append((f, e))
    if not todo:
        return events
    cap = cv2.VideoCapture(video_path)

    def read(f):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, im = cap.read(); return im if ok else None
    ref = read(cfg["ref_frame"])
    sig = {}
    for no, k in (("1", "A"), ("2", "B")):
        sig[k] = [_hist(c) for b in teams[no].get("bboxes", []) if ref is not None and (c := _torso(ref, b)) is not None]
    if not sig["A"] or not sig["B"]:
        cap.release(); return events
    frames = np.asarray(tr["frames"]); slots = [str(x) for x in tr["slots"]]
    for f, e in sorted(todo, key=lambda x: x[0]):
        i = int(np.argmin(np.abs(frames - f)))
        im = read(frames[i])
        tot = 0.0; n = 0
        if im is not None:
            for k, sl in enumerate(slots):
                b = tr["box"][i][k]
                if b is None or np.isnan(b[0]) or tr["occ"][i][k]:
                    continue
                c = _torso(im, b)
                if c is None:
                    continue
                h = _hist(c)
                d = min(_bd(h, x) for x in sig["B"]) - min(_bd(h, x) for x in sig["A"])   # +면 A 같음
                tot += d if sl.startswith("near") else -0.5 * d; n += 1
        e["look"] = round(tot, 3) if n else None
        cache[str(f)] = e["look"]
    cap.release()
    return events


SWITCH_MIN_RATIO = 1.5   # 교대 앞뒤 옷 색 차이 / 흔들림 이 이상이어야 자동 교대로 믿는다


def detect_switch(events: list, setup: dict, sides: dict) -> dict:
    """코트 교대 시각을 정한다.
    1) 설정에 교대 시각이 있으면 그대로 (mode='manual')
    2) 단판 경기면 옷 색(look)이 한 번 뚝 바뀌는 서브 사이를 교대로 (mode='auto')
    3) 아니면 규칙대로 점수로 (mode='score')"""
    man = setup.get("switch_manual")
    if isinstance(man, (list, tuple)) and len(man):
        return {"mode": "manual", "times": sorted(float(x) for x in man)}
    if setup.get("switch_auto") is False:   # 옷 색 교대가 점수와 안 맞아 버림 → 점수 규칙
        return {"mode": "score"}
    rules = rules_for(setup.get("target", 21), setup)
    evs = [e for e in sorted(events, key=lambda e: e["t"]) if not e.get("removed") and e.get("kind", "serve") == "serve" and e.get("look") is not None]
    if rules["games_to_win"] != 1 or len(evs) < 8:
        return {"mode": "score"}
    x = np.array([e["look"] for e in evs], float); n = len(x)
    best = None
    for c in range(3, n - 2):   # 앞뒤 각각 서브 3개 이상
        sse = ((x[:c] - x[:c].mean()) ** 2).sum() + ((x[c:] - x[c:].mean()) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, c)
    sse, c = best
    diff = x[c:].mean() - x[:c].mean()
    noise = max(np.sqrt(sse / max(n - 2, 1)), 1e-3)
    ratio = abs(diff) / noise
    want = 1.0 if sides.get("A") == "far" else -1.0   # 교대하면 A가 가까운 쪽으로 오면 look이 올라가야 한다
    info = {"ratio": round(float(ratio), 2), "between": [round(evs[c - 1]["t"], 2), round(evs[c]["t"], 2)]}
    if np.sign(diff) != want or ratio < SWITCH_MIN_RATIO:
        return {"mode": "score", **info}
    # 교대는 두 서브 사이 가장 긴 쉬는 때: 앞 서브 랠리가 끝난 뒤라 뒤 서브 직전으로 둔다
    t_sw = evs[c]["t"] - 1.0
    return {"mode": "auto", "times": [round(float(t_sw), 2)], **info}


def suspect_of(ev: dict, prev_t: float | None) -> tuple[float, list]:
    """이 서브가 잘못 판정됐을 가능성 (클수록 의심). 사람이 확인·수정한 것은 0."""
    if ev.get("confirmed") or ev.get("override") or ev.get("kind") == "point" or ev.get("manual"):
        return 0.0, []
    sc, why = 0.0, []
    if ev.get("skipped"):
        sc += 3.0; why.append("최종 점수에 맞추려고 뺀 서브")
    pr = float(ev.get("pre_rally") or 0)
    if pr > 0.3:
        sc += 2.0 * min((pr - 0.3) / 0.3, 1.0); why.append(f"멈추기 직전까지 랠리 중 ({round(pr * 100)}%)")
    c = ev.get("conf")
    if c is not None and c < 0.9 and not ev.get("skipped"):
        sc += 2.0 * (1 - c); why.append(f"서브 팀 불확실 ({round(c * 100)}%)")
    if "서브 위치가 점수 짝/홀과 다름" in (ev.get("flags") or []):
        sc += 1.0; why.append("서브 위치가 점수 짝/홀과 다름")
    v = float(ev.get("view", 1.0))
    if v < 1.0:
        sc += 0.8 * (1 - v); why.append("선수 일부가 안 보임")
    if prev_t is not None and ev["t"] - prev_t < 8.5:
        sc += 1.0; why.append(f"직전 서브와 {ev['t'] - prev_t:.1f}초")
    if prev_t is None:
        sc += 0.5; why.append("첫 서브 (경기 전 장면일 수 있음)")
    return round(sc, 2), why


def count_check(out: list, fin: dict | None) -> dict:
    """찾은 서브 수와 최종 점수로 본 랠리 수 비교 + 서브마다 의심 점수(suspect·why)를 매긴다."""
    serves = [e for e in out if not e.get("removed") and e.get("kind", "serve") == "serve"
              and not ((e.get("rescued") or e.get("no_rally")) and e.get("skipped"))]
    prev = None
    for e in serves:
        e["suspect"], e["why"] = suspect_of(e, prev)
        if not e.get("skipped"):
            prev = e["t"]
    found = len(serves)
    res = {"found": found, "expected": None, "extra": None, "gaps": []}
    if fin:
        res["expected"] = fin["A"] + fin["B"]
        res["extra"] = found - res["expected"]
    # 서브가 빠졌을 만한 긴 빈 구간 (덜 셌을 때 보려고)
    live = [e["t"] for e in serves if not e.get("skipped")]
    gaps = sorted(((b - a, a, b) for a, b in zip(live, live[1:]) if b - a >= 22), reverse=True)[:6]
    res["gaps"] = [[round(a, 2), round(b, 2)] for _, a, b in gaps]
    return res


START_TOL = 3.0      # s, 첫 서브 시각과 이만큼 안이면 같은 서브로 본다
SPARE_ALWAYS = False   # True면 최종 점수가 있을 때 예비 서브를 늘 후보로 (진짜 서브를 대신 빼는 경우가 생겨 끔)
RESCUE_SKIP = 0.3    # 예비 서브를 쓰지 않을 때 감점 (작게: 모자랄 때만 꺼내 쓰도록)
NO_RALLY_SKIP = 0.3  # 랠리 없는 서브 시도를 서브로 안 셀 때 감점 (작게)
NO_RALLY_USE = 2.0   # 랠리 없는 서브 시도를 서브(실수)로 셀 때 감점 (match1~5 로 맞춤)
BOX_PX = 12.0        # 칸 판정 위치 오차 (픽셀). 0이면 끔(예전처럼 늘 같은 감점)
SRV_BOX_W = 0.3      # 서버 쪽 칸 감점 비중 (0이면 리시버 쪽만)
# 같은 쪽 두 사람이 다른 칸일 때 '앞사람(네트에 가까운 사람)이 그 역할'일 로지스틱 [가중치, 절편].
# 재료 = [뒤−앞 네트 거리, 앞 센터라인 거리, 뒤 센터라인 거리, 앞 네트 거리, 뒤 네트 거리, 센터라인 거리 차] (m)
# 정답 라벨 7개 영상(서브 순서 → 점수 짝/홀 → 실제 칸)으로 맞춤. None 이면 예전처럼 앞사람
ROLE_W: dict = {"rcv": ([0.579, 3.547, -4.392, 0.765, 0.627, -3.940], -1.164),
                 "srv": ([1.555, -5.424, 2.189, -0.191, 1.242, 1.174], -6.149)}
ODD_REL = 0.3        # 이상한 박스(평소 키와 크게 다름)일 때 칸 판정 믿음 배율
PS_W = 1.5          # 상태 모델 서브 확률(p_serve) 무게: 쓰면 PS_W·log p, 빼면 PS_W·log(1−p)
PS_MIN = 0.02       # 확률을 이보다 작게는 안 씀 (한 후보가 흐름 전체를 막지 않게)
MIN_GAP = 6.0       # 센 서브 둘이 이보다 가까우면 둘 다 셀 수 없음 (정답 15개 영상의 최소 간격 6.7초)
PS_BLOCK = 0.02     # 랠리 한가운데(in_rally) 후보가 서브 확률도 이보다 낮으면 서브로 아예 안 씀 (최종 점수 맞추기용으로도)
SKIP_COST = 4.0      # 최종 점수에 맞추려고 서브 하나를 '가짜'로 뺄 때 log-확률 감점 (짝/홀 어긋남 하나보다 크게)
PARITY_PENALTY = 2.2   # 서브 위치가 점수 짝/홀과 다를 때 log-확률 감점
ALT_NEED_FINAL = True  # 예비 후보(alt)는 최종 점수가 있을 때만 후보로 (없으면 가짜만 늘었음)
# 같은 팀이 연달아 서브했는데(그 팀이 득점 → 칸이 바뀌어야 함) 두 서브 모두 서버·리시버 칸 판정이 같은 칸으로 일치하면,
# 둘을 함께 세는 흐름에 감점. 앞·뒤 중 어느 쪽이 가짜인지 모르니 둘 다 의심 → 하나를 빼면 감점이 사라짐 (다른 근거로 고름)
SAME_BOX_PEN = 2.0     # 정답 9개 영상: 2.0 까지는 그대로, 2.5 부터 화질 낮은 2016 영상(칸 판정 쌍 10개 중 3개 틀림)이 나빠짐
BEAM = 64


def _role_pick(ev: dict, side: str, role: str):
    """side 쪽 두 사람 중 누가 role(srv 서버 · rcv 리시버)인지 → (칸, 확신 0~1, 센터라인 거리 m) 또는 None(예전 방식).
    두 사람이 같은 칸이면 그 칸·확신 1. 다른 칸이면 ROLE_W 로지스틱(네트 거리·센터라인 거리)으로 앞사람이 그 역할일 확률.
    혼복처럼 서버 앞·옆에 팀원이 서거나, 리시브 쪽 팀원이 T 근처에 서면 '앞사람 = 서버·리시버'가 틀린다."""
    w = ROLE_W.get(role)
    pos = ev.get("pos") or {}
    pl = [p for k, p in pos.items() if k.startswith(side)]
    if w is None or len(pl) != 2:
        return None
    a, b = sorted(pl, key=C.dist_to_net)          # a = 네트에 가까운 사람
    ba, bb = C.service_box(side, a), C.service_box(side, b)
    xa, xb = abs(a[0] - C.W / 2), abs(b[0] - C.W / 2)
    if ba == bb:
        return ba, 1.0, max(xa, xb)
    da, db = C.dist_to_net(a), C.dist_to_net(b)
    z = float(np.dot(w[0], [db - da, xa, xb, da, db, abs(xa - xb)]) + w[1])
    p = 1 / (1 + math.exp(-max(min(z, 30), -30)))
    return (ba, 2 * p - 1, xa) if p >= 0.5 else (bb, 1 - 2 * p, xb)


def _ev_box(ev: dict, side: str):
    """서버가 side 쪽일 때 관측한 서브 위치 = 리시버(반대쪽) 판정. 옛 이벤트는 box 하나."""
    r = _role_pick(ev, "far" if side == "near" else "near", "rcv")
    if r is not None:
        return r[0]
    bx = ev.get("boxes")
    if bx:
        return bx.get("far" if side == "near" else "near")
    return ev.get("box")


def _ev_loglik(ev: dict, mm: "Match", team: str) -> float:
    """mm(= team이 서브하는 상태)에서 이벤트 관측값의 log-가능도."""
    side = mm.side[team]
    view = float(ev.get("view", 1.0))  # 서브 때 선수를 몇 명이나 봤나 (1=4명 모두)
    pn = 0.5 + (float(ev.get("p_near", 0.5)) - 0.5) * view
    p_side = pn if side == "near" else 1 - pn
    lp = math.log(min(max(p_side, 0.02), 0.98))
    exp = mm.expected_box(team)
    rcv = "far" if side == "near" else "near"
    ob = _ev_box(ev, side)
    if ob not in (None, exp):
        lp -= PARITY_PENALTY * (1.0 if view >= 0.6 else 0.5) * _box_rel(ev, rcv, "rcv")
    # 서버 쪽 칸도 (서버는 짝/홀 칸에 선다). 혼복 등에서 서버가 센터라인 근처에 서는 일이 많아 약하게
    if SRV_BOX_W > 0:
        r = _role_pick(ev, side, "srv")
        sb = r[0] if r is not None else (ev.get("boxes") or {}).get(side)
        if sb is not None and sb != exp:
            lp -= PARITY_PENALTY * SRV_BOX_W * (1.0 if view >= 0.6 else 0.5) * _box_rel(ev, side, "srv")
    return lp


def _sure_box(ev: dict, side: str):
    """서버가 side 쪽일 때 서버 칸 판정과 리시버 칸 판정이 같으면 그 칸 (정답 영상에서 97.5% 맞음), 아니면 None"""
    if float(ev.get("view", 1.0)) < 0.6:
        return None
    rb = _ev_box(ev, side)
    r = _role_pick(ev, side, "srv")
    sb = r[0] if r is not None else (ev.get("boxes") or {}).get(side)
    return rb if rb is not None and rb == sb else None


def _box_rel(ev: dict, side: str, role: str = "rcv") -> float:
    """그 쪽 서버·리시버 칸 판정을 믿을 정도 (0~1). 센터라인에 붙어 있을수록, 화면에서 작을수록(멀수록) 낮다.
    위치 오차(m) ≈ BOX_PX 픽셀 × (키 1.7 m / 박스 키 px). 이상한 박스면 크게 낮춘다. 재료가 없으면(예전 결과) 1.
    두 사람 중 누가 그 역할인지 애매하면(_role_pick 확신) 그만큼 더 낮춘다."""
    q = ((ev.get("cues") or {}).get("boxq") or {}).get(side)
    pk = _role_pick(ev, side, role)
    if (not q and pk is None) or BOX_PX <= 0:
        return 1.0
    r = 1.0
    m = pk[2] if pk is not None else (float(q["m"]) if q else None)
    if q and q.get("h") and m is not None:
        sig = BOX_PX * 1.7 / max(float(q["h"]), 1.0)
        r = math.erf(m / (sig * math.sqrt(2)))   # = 2Φ(m/σ) − 1
    if q and q.get("odd"):
        r *= ODD_REL
    if pk is not None:
        r *= pk[1]
    return max(0.0, min(1.0, r))


def _state_key(m: "Match"):
    return (m.score["A"], m.score["B"], m.game, m.server, m.side["A"], m.started, m.switched_mid,
            tuple((g["A"], g["B"]) for g in m.games), m.last_box)


SWITCH_SCORE_TOL = 1   # 옷 색으로 찾은 교대 직후 서브 점수가 교대 점수(11·13 등)와 이만큼 넘게 다르면 버리고 점수 규칙으로


def score_events(events: list, setup: dict, sides: dict):
    """_score_events 결과에서 옷 색 자동 교대가 점수와 안 맞으면(예: 18:13 에 교대) 점수 규칙 교대로 다시 계산한다."""
    out, summary = _score_events(events, setup, sides)
    sw = summary.get("switch") or {}
    if sw.get("mode") == "auto" and sw.get("times") and rules_for(setup.get("target", 21), setup)["switch_at"]:
        rules = rules_for(setup.get("target", 21), setup)
        t_sw = sw["times"][0]
        nxt = [e for e in out if e["t"] > t_sw and not e.get("removed") and not e.get("skipped")
               and e.get("kind", "serve") == "serve" and e.get("score")]
        if nxt:
            sc = nxt[0]["score"]
            if abs(max(int(sc["A"]), int(sc["B"])) - rules["switch_at"]) > SWITCH_SCORE_TOL:
                out, summary = _score_events(events, {**setup, "switch_auto": False}, sides)
                summary["switch"] = {**(summary.get("switch") or {}), "rejected": {"time": t_sw, "score": sc, "ratio": sw.get("ratio")}}
    return out, summary


def _score_events(events: list, setup: dict, sides: dict):
    """events(시간순)에 점수를 매긴다.

    서버 팀 판단은 이벤트 하나씩이 아니라 경기 전체에서 가장 그럴듯한 흐름을 고른다(빔 서치).
    뒤쪽 서브 위치(짝/홀)가 앞쪽 판단을 바로잡을 수 있다.
    수동 수정(override, removed, kind='point')은 고정값으로 반영한다.

    event 필드: t, frame, box, p_near, [override: 'A'|'B'], [removed], [kind: 'serve'|'point']
    결과 필드:  server(팀), auto, conf, score{A,B}, game, games, side, flags[]
    """
    evs = sorted((dict(e) for e in events if not e.get("start_mark")), key=lambda e: e["t"])
    for e in evs:
        for k in ("skipped", "fit_won", "suspect", "why"):
            e.pop(k, None)
        if e.pop("pre_start", None):   # 지난번 첫 서브 시각으로 뺀 것은 되돌리고 이번 시각으로 다시 판단
            e.pop("removed", None)
    # 첫 서브 시각을 알면: 그 전(START_TOL초 넘게 앞) 장면은 경기 전 준비라 빼고, 그 근처에 잡힌 서브가 없으면 첫 서브를 넣는다
    st = setup.get("start_t")
    st = float(st) if isinstance(st, (int, float)) and st >= 0 else None
    if st is not None:
        for e in evs:
            if e.get("kind", "serve") == "serve" and not e.get("removed") and e["t"] < st - START_TOL:
                e["removed"] = True; e["pre_start"] = True
        if not any(not e.get("removed") and not e.get("rescued") and abs(e["t"] - st) <= START_TOL for e in evs):
            evs.append({"id": "start", "t": st, "frame": None, "kind": "serve", "start_mark": True, "manual": True})
            evs.sort(key=lambda e: e["t"])
    # 최종 점수를 알면: 서브 하나하나를 '가짜일 수도 있음'(X)으로 두고, 끝 점수가 맞는 흐름 중 가장 그럴듯한 것을 고른다
    fin = setup.get("final") if isinstance(setup.get("final"), dict) else None
    if fin and not all(str(fin.get(k, "")).strip().isdigit() for k in ("A", "B")):
        fin = None
    fin = {"A": int(fin["A"]), "B": int(fin["B"])} if fin else None
    # 예비 서브(긴 빈 구간에서 느슨하게 다시 찾은 것): 최종 점수가 있고 서브가 모자랄 때만 쓴다. 사람이 고른 것은 그대로
    def soft(e):   # 상태 모델이 '진짜 서브일 확률'(p_serve)을 준 후보: 쓰기·빼기를 그 확률로 저울질 (최종 점수 없어도)
        return e.get("p_serve") is not None and not e.get("override") and not e.get("confirmed") and e.get("kind", "serve") == "serve"

    def spare(e):
        return e.get("rescued") and not e.get("override") and not e.get("confirmed") and not soft(e)

    # 랠리 없는 서브 시도(서브 실수 후보): 최종 점수를 알 때만 맞춰 보고 쓴다. 안 써도 감점 거의 없음
    def weak(e):
        return e.get("no_rally") and not e.get("override") and not e.get("confirmed") and not soft(e)
    n_main = sum(1 for e in evs if not e.get("removed") and e.get("kind", "serve") == "serve" and not spare(e) and not weak(e))
    use_spare = bool(fin) and (SPARE_ALWAYS or n_main < fin["A"] + fin["B"])
    # 예비 후보(keep_alt: 규칙이 지우던 것)는 최종 점수를 알 때만 맞춰 보고 쓴다 (ALT_NEED_FINAL)
    active = [i for i, e in enumerate(evs) if not e.get("removed") and (use_spare or not spare(e)) and (fin or not weak(e))
              and (fin or not ALT_NEED_FINAL or not e.get("alt") or e.get("override") or e.get("confirmed"))]
    sw = detect_switch([e for e in evs if not spare(e) and not weak(e) and (not soft(e) or e["p_serve"] >= 0.5)], setup, sides)
    setup = {**setup, "switch_times": sw.get("times")}
    width = BEAM * 4 if fin else BEAM

    # ---- 빔 서치: 각 가설 = (logp, Match, choices)
    beam = [(0.0, Match(setup, sides), [])]
    n_serves_left = [0] * (len(active) + 1)   # active[j] 뒤에 남은 서브 수 (최종 점수 가능성 검사용)
    for j in range(len(active) - 1, -1, -1):
        n_serves_left[j] = n_serves_left[j + 1] + (1 if evs[active[j]].get("kind", "serve") == "serve" else 0)

    def feasible(m, left):
        """이 상태에서 남은 서브(left개) + 마지막 랠리로 최종 점수에 닿을 수 있나. 넘었거나 못 닿으면 버린다."""
        if not fin or not m.started:
            return True
        if m.over:   # 마지막 랠리 전에 경기가 끝나면 최종 점수와 못 맞춤
            return False
        if m.games_to_win != 1:   # 여러 게임이면 최종 점수는 마지막 게임 것이라 중간 게임 점수로는 못 거른다
            return True
        sa, sb = m.score["A"], m.score["B"]
        if sa > fin["A"] or sb > fin["B"]:
            return False
        return (fin["A"] + fin["B"]) - (sa + sb) <= left + 1

    for j, i in enumerate(active):
        ev = evs[i]
        left = n_serves_left[j + 1]
        nxt = {}
        t_next = evs[active[j + 1]]["t"] if j + 1 < len(active) else None

        def recent(mm):   # 다음 서브와 너무 붙은 직전 서브 시각 (상태 합칠 때 구분용)
            return mm.last_t if (t_next is not None and mm.last_t is not None and t_next - mm.last_t < MIN_GAP) else None
        for lp, m, ch in beam:
            m.at_time(ev["t"])
            kind = ev.get("kind", "serve")
            if kind == "point":
                teams = [ev.get("override") or ev.get("winner") or "A"]
            elif not m.started:
                teams = [ev.get("override") or m.server]
            else:
                teams = [ev["override"]] if ev.get("override") else ["A", "B"]
            if (fin or soft(ev)) and kind == "serve" and not ev.get("override") and not ev.get("confirmed") and not ev.get("start_mark"):
                teams = teams + ["X"]
                if soft(ev) and ev.get("in_rally") and float(ev["p_serve"]) < PS_BLOCK:
                    teams = ["X"]
            if (kind == "serve" and m.last_t is not None and ev["t"] - m.last_t < MIN_GAP and not ev.get("override")
                    and not ev.get("confirmed") and not ev.get("start_mark")):
                teams = ["X"]   # 직전에 센 서브와 너무 붙음 → 둘 중 하나만 (어느 쪽인지는 빔이 고름)
            for team in teams:
                if team == "X":   # 이 서브는 가짜로 보고 건너뜀. 직전까지 랠리가 이어지던 정지면 덜 감점
                    l2 = lp - SKIP_COST + 3.0 * min(max((float(ev.get("pre_rally") or 0) - 0.3) / 0.3, 0.0), 1.0)
                    if soft(ev):
                        l2 = lp + PS_W * math.log(max(1.0 - float(ev["p_serve"]), PS_MIN))
                    elif spare(ev):   # 예비 서브는 원래 안 세는 게 기본이라, 빼도 거의 감점 없음
                        l2 = lp - RESCUE_SKIP
                    elif weak(ev):
                        l2 = lp - NO_RALLY_SKIP
                    k = _state_key(m) + (len(ch), recent(m))
                    if not feasible(m, left):
                        continue
                    if k not in nxt or nxt[k][0] < l2:
                        nxt[k] = (l2, m.clone(), ch + ["X"])
                    continue
                mm = m.clone()
                if kind == "point":
                    mm.point(team); mm.started = True; l2 = lp
                else:
                    if mm.started:
                        mm.point(team)
                    mm.started = True
                    mm.server = team
                    if not ev.get("start_mark"):
                        mm.last_t = ev["t"]
                    l2 = lp + (_ev_loglik(ev, mm, team) if not ev.get("override") else 0.0) - (NO_RALLY_USE if weak(ev) else 0.0)
                    sb = _sure_box(ev, mm.side[team])
                    if SAME_BOX_PEN > 0 and sb is not None and m.last_box == (team, sb) and not ev.get("override"):
                        l2 -= SAME_BOX_PEN
                    mm.last_box = (team, sb) if sb is not None else None
                    if soft(ev):
                        l2 += PS_W * math.log(max(float(ev["p_serve"]), PS_MIN))
                k = _state_key(mm) + ((len(ch),) if fin else ()) + (recent(mm),)
                if not feasible(mm, left):
                    continue
                if k not in nxt or nxt[k][0] < l2:
                    nxt[k] = (l2, mm, ch + [team])
        if not nxt:   # 최종 점수에 맞는 흐름이 하나도 없음 (입력 점수와 서브 수가 안 맞음) → 최종 점수 없이 다시
            return score_events(evs, {**setup, "final": None, "final_failed": True}, sides)
        beam = sorted(nxt.values(), key=lambda x: -x[0])[:width]

    fit = None
    if fin:
        # 끝 상태 + 마지막 랠리 하나 = 최종 점수 인 흐름만 (마지막 랠리 득점 팀도 여기서 정해짐)
        def last_win(m):
            sa, sb = m.score["A"], m.score["B"]
            if m.over and m.games and {"A": m.games[-1]["A"], "B": m.games[-1]["B"]} == fin:
                return "-"
            if (sa + 1, sb) == (fin["A"], fin["B"]):
                return "A"
            if (sa, sb + 1) == (fin["A"], fin["B"]):
                return "B"
            return None
        ok = [(lp, m, ch, w) for lp, m, ch in beam if not m.over and (w := last_win(m)) in ("A", "B")]
        if ok:
            fit = ok[0][3]
            beam = [(lp, m, ch) for lp, m, ch, _ in ok]
        else:   # 최종 점수에 맞는 흐름이 없으면 (서브가 모자라는 등) 최종 점수 없이 다시 계산하고 알린다
            return score_events(evs, {**setup, "final": None, "final_failed": True}, sides)
    best_lp, _, best = beam[0]
    if fit:   # 마지막으로 남은 서브(가짜로 뺀 것 제외)의 랠리 득점 팀 = 최종 점수에서 하나 남는 팀
        live_i = [i for i, c in zip(active, best) if c != "X" and evs[i].get("kind", "serve") == "serve"]
        if live_i:
            evs[live_i[-1]]["fit_won"] = fit
    # 이벤트별 신뢰도: 빔 확률 질량 중 최선 경로와 같은 선택의 비율
    mx = best_lp
    w = [math.exp(lp - mx) for lp, _, _ in beam]
    tot = sum(w)
    conf = []
    for j in range(len(active)):
        agree = sum(wi for wi, (_, _, ch) in zip(w, beam) if ch[j] == best[j])
        conf.append(agree / tot)

    # ---- 최선 경로 재생 → 점수/플래그 기록
    m = Match(setup, sides)
    choice = dict(zip(active, best))
    cmap = dict(zip(active, conf))
    out = []
    for i, ev in enumerate(evs):
        ev["flags"] = []
        m.at_time(ev["t"])
        if ev.get("removed") or ((spare(ev) or weak(ev) or ev.get("alt")) and i not in choice):
            ev.update(server=None, auto=None, conf=None, score=dict(m.score), game=m.game, games=list(m.games),
                      sides=dict(m.side))
            if not ev.get("removed"):   # 예비 서브 · 서브 시도인데 이번에 안 씀
                ev["skipped"] = True
                ev["flags"].append("서브 시도 · 뒤에 랠리 없음 (최종 점수를 넣으면 서브 실수인지 맞춰 봐요)" if weak(ev)
                                   else "예비 후보 (최종 점수를 넣으면 맞춰 봐요)" if ev.get("alt")
                                   else "예비 서브 (서브가 모자랄 때만 씀 · 최종 점수를 넣으면 맞춰 봐요)")
            if ev.get("pre_start"):
                ev["flags"].append("입력한 첫 서브 시각 전 (경기 전 준비)")
            out.append(ev); continue
        if choice.get(i) == "X":   # 최종 점수에 맞추려고 서브에서 뺌
            ev.update(server=None, auto=None, conf=round(cmap[i], 3), score=dict(m.score), game=m.game, games=list(m.games),
                      sides=dict(m.side), skipped=True)
            ev["flags"].append("서브 시도 · 뒤에 랠리 없음 · 서브로 안 셈" if weak(ev) else "최종 점수에 맞추려고 서브에서 뺌")
            out.append(ev); continue
        if m.over:
            ev["flags"].append("경기 종료 후")
        team = choice[i]
        kind = ev.get("kind", "serve")
        if kind == "point":
            m.point(team); m.started = True
        else:
            if m.started:
                m.point(team)
            m.started = True
            m.server = team
            ob = _ev_box(ev, m.side[team])
            if ob:
                ev["box"] = ob
            if ob and ob != m.expected_box(team):
                ev["flags"].append("서브 위치가 점수 짝/홀과 다름")
        if weak(ev):
            ev["flags"].append("뒤에 랠리 없음 → 서브 실수로 봄")
        c = 1.0 if (ev.get("override") or kind == "point") else round(cmap[i], 3)
        if c < 0.75:
            ev["flags"].append("서버 판단 불확실")
        if kind != "point" and not ev.get("override") and ev.get("view", 1.0) < 0.6:
            ev["flags"].append("서브 때 선수가 일부 안 보임")
        ev.update(server=team, auto=(None if ev.get("override") else team), conf=c,
                  score=dict(m.score), game=m.game, games=list(m.games), side=m.side[team], sides=dict(m.side))
        out.append(ev)
    # ---- 랠리별 득점 팀: 랠리 포인트라 다음 서브를 넣은 팀이 그 랠리를 이긴 팀
    # won = 득점 팀, won_conf = 그 판단의 신뢰도(다음 서브의 서버 판단 신뢰도), won_at = 판단 근거가 된 다음 서브 시각,
    # score_after = 그 랠리 뒤 점수. 마지막 랠리는 다음 서브가 없어 won=None.
    live = [e for e in out if not e.get("removed") and not e.get("skipped")]
    for e, nx in zip(live, live[1:] + [None]):
        if e.get("kind", "serve") == "point":
            e.update(won=e["server"], won_conf=1.0, won_at=e["t"], score_after=dict(e["score"]))
        elif nx is None:
            # 마지막 랠리: 다음 서브가 없어 직접은 모른다. 한 팀만 게임 포인트면 그 팀이 이겨 경기가 끝난 것으로 본다
            ends = []
            for tm in ("A", "B"):
                mm = m.clone(); mm.point(tm)
                if mm.over or mm.game != m.game:
                    ends.append(tm)
            lw = e.get("last_won") or e.get("fit_won")
            if lw in ("A", "B") and not m.over:   # 사람이 정해 준(또는 최종 점수로 정해진) 마지막 랠리 득점 팀
                ends = [lw]
            if len(ends) == 1 and not m.over:
                g = m.clone(); g.point(ends[0])
                sc = g.games[-1] if g.games else g.score
                e.update(won=ends[0], won_conf=None, won_guess=not lw, won_at=None, score_after={"A": sc["A"], "B": sc["B"]})
                m = g
            else:
                e.update(won=None, won_conf=None, won_at=None, score_after=None)
        else:
            e.update(won=nx["server"], won_conf=nx["conf"], won_at=nx["t"], score_after=dict(nx["score"]))
    last = live[-1] if live else None
    summary = {"score": dict(m.score), "game": m.game, "games": m.games, "over": m.over,
               "rallies": len(live), "last_rally": None if not last else ("known" if last.get("kind") == "point" or last.get("last_won") or last.get("fit_won") else
                                                                         "guess" if last.get("won_guess") else "unknown")}
    if setup.get("final_failed"):
        summary["final_failed"] = True   # 넣은 최종 점수에 맞는 흐름이 없어 최종 점수 없이 계산함
    summary["switch"] = sw   # 코트 교대: manual(설정) · auto(옷 색) · score(점수 규칙)
    summary["count"] = count_check(out, fin)
    if m.over and m.games:   # 경기가 끝났으면 마지막 게임 점수를 보여 준다
        summary["score"] = {"A": m.games[-1]["A"], "B": m.games[-1]["B"]}
    return out, summary
