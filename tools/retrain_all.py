"""정답 라벨이 늘었을 때 한 번에: 다시 학습 → 평가 → 전후 비교표 → (원하면) 운영 교체.

  .venv/bin/python tools/retrain_all.py --gpu cuda:5              # 학습 + 평가 + 비교표 (운영 파일은 안 건드림)
  .venv/bin/python tools/retrain_all.py --adopt <결과 폴더>       # 평가 통과한 후보를 운영으로 (백업 후 복사, 서버 재시작은 따로)

하는 일
  1) 정답 있는 영상 전부 (정식 분석 없는 라벨 영상 lab/ 포함)
  2) 상태 모델: 영상 하나 빼고 학습 → 뺀 영상 상태 확률 (시드 여러 개 평균)
  3) 운영과 같은 점수 계산으로 평가: 상태 모델이 찾은 서브 추가(tcn_extra) · 랠리 한가운데 가짜 막기(in_rally)
     · 서브 판별기도 영상 하나 빼고 학습 · 최종 점수 포함/미포함
  4) 기준(지난번 채택 때 평가, reference.json)과 영상별 비교 → 나빠진 영상이 있으면 '보류'
  5) 서버 쪽 판단 가중치(serve_weights): 지금 값 vs 다시 맞춘 값 (서브마다 쪽 정확도, 영상 하나 빼고) — 참고용
  6) 후보 모델(전체 영상으로 학습한 상태 모델 + 서브 판별기)을 결과 폴더에 저장
결과: data/generated/retrain/<시각>/ (report.txt · report.json · probs.npz · state_model.pt · serve_clf.json)
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import aug_experiment as X  # noqa: E402
import video_train as T  # noqa: E402
import video_server_test as V  # noqa: E402
from app import analysis as A, state_net as N  # noqa: E402

BASE = ROOT / "data" / "generated" / "retrain"
REF = BASE / "reference.json"
ASSETS = ROOT / "app" / "assets"
WORSE = 1          # 영상 하나에서 (맞음 − 가짜) 또는 서버 맞음이 이만큼 넘게 줄면 '나빠짐'


def load():
    T.USE_LAB = True
    return X.load_data()


def evaluate(data, P):
    """운영과 같은 점수 계산으로 영상별 [맞음, 놓침, 가짜, 서버 맞음] (최종 포함 · 미포함)"""
    vids = []
    for v in data:
        c = copy.deepcopy(v["cands"])
        c = sorted(c + N.tcn_extra(A.load_tracks(v["tr"]), c, v["t"], P[v["vid"]]), key=lambda e: e["t"])
        real = {k for _, k in V.match_events(v["marks"], c)}
        vids.append({**v, "cands": c, "real": np.array([k in real for k in range(len(c))], float)})
    F = {v["vid"]: N.cand_feats(v["t"], P[v["vid"]], v["cands"]) for v in vids}
    rows = {}
    for v in vids:
        rest = [u for u in vids if u is not v]
        clf = X.clf_fit(np.concatenate([F[u["vid"]] for u in rest]), np.concatenate([u["real"] for u in rest]))
        c = copy.deepcopy(v["cands"])
        for e, x, q in zip(c, F[v["vid"]], N.clf_proba(F[v["vid"]], clf)):
            e["p_state"] = float(x[0]); e["p_serve"] = float(q); e["in_rally"] = N.in_rally(v["t"], P[v["vid"]], e)
        r = {}
        for k, fin in (("final", True), ("nofinal", False)):
            sc, _ = A.score_events(copy.deepcopy(c), {**v["setup"], "final": dict(v["final"]) if fin else None}, v["sides"])
            cnt = [e for e in sc if not e.get("removed") and not e.get("skipped") and e.get("kind", "serve") == "serve"
                   and not e.get("start_mark")]
            pp = V.match_events(v["marks"], cnt)
            hit = len(pp); srv = sum(cnt[j].get("server") == v["marks"][i]["server"] for i, j in pp)
            r[k] = [hit, len(v["marks"]) - hit, len(cnt) - hit, srv]
        rows[v["vid"]] = r
    return rows


def total(rows, k):
    return np.sum([r[k] for r in rows.values()], 0).tolist()


def compare(rows, ref):
    """기준과 영상별 비교 → (나빠진 영상 목록, 표 줄들)"""
    worse, lines = [], []
    for vid, r in rows.items():
        a = r["final"]
        b = (ref or {}).get(vid, {}).get("final")
        if b is None:
            lines.append(f"  {vid:26s} {fmt(a)}   (새 영상)"); continue
        d_score = (a[0] - a[2]) - (b[0] - b[2]); d_srv = a[3] - b[3]
        mark = ""
        if d_score < -WORSE or d_srv < -WORSE:
            worse.append(vid); mark = "  ← 나빠짐"
        elif d_score > 0 or d_srv > 0:
            mark = "  ↑"
        lines.append(f"  {vid:26s} {fmt(b)} → {fmt(a)}{mark}")
    return worse, lines


def fmt(x):
    return f"맞음 {x[0]:3d} 놓침 {x[1]:2d} 가짜 {x[2]:2d} 서버 {x[3]:3d}"


def weights_check(data):
    """서버 쪽 판단 가중치: 지금 값 vs 영상 하나 빼고 다시 맞춘 값 (서브마다 쪽 정확도)"""
    w0 = T.cur_w(); n = a0 = a1 = 0
    for v in data:
        tr_rows = [r for u in data if u["vid"] != v["vid"] for r in u["rows"]]
        w1 = T.fit_logit(np.array([r["x"] for r in tr_rows]), np.array([r["near"] for r in tr_rows], float))
        for r in v["rows"]:
            c = v["cands"][r["k"]]; n += 1
            a0 += (T.alg_p(c, *w0) >= .5) == r["near"]; a1 += (T.alg_p(c, *w1) >= .5) == r["near"]
    return {"n": n, "now": round(a0 / max(n, 1), 4), "refit": round(a1 / max(n, 1), 4)}


def adopt(folder: Path):
    rep = json.load(open(folder / "report.json", encoding="utf-8"))
    if rep.get("verdict") != "통과":
        sys.exit(f"평가 결과가 '{rep.get('verdict')}' 라 교체하지 않아요 (나빠진 영상: {rep.get('worse')})")
    tag = time.strftime("%Y%m%d-%H%M")
    for f in ("state_model.pt", "serve_clf.json"):
        src = ASSETS / f
        shutil.copy(src, ASSETS / f"{src.stem}.bak-{tag}{src.suffix}")
        shutil.copy(folder / f, src)
    REF.write_text(json.dumps(rep["rows"], ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"교체함 (백업 *.bak-{tag}). 기준(reference.json)도 이번 평가로 바꿈. 서버 재시작은 따로 해야 반영돼요.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="cuda:5")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--probs", help="이미 낸 '영상 하나 빼고' 상태 확률(npz)로 평가만 (학습 건너뜀)")
    ap.add_argument("--no-candidate", action="store_true", help="후보 모델은 안 만듦")
    ap.add_argument("--set-reference", action="store_true", help="이번 평가를 기준(reference.json)으로 저장")
    ap.add_argument("--adopt", help="이 결과 폴더의 후보를 운영으로 교체")
    a = ap.parse_args()
    if a.adopt:
        return adopt(Path(a.adopt))

    out = BASE / time.strftime("%Y%m%d-%H%M"); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = load()
    print(f"정답 영상 {len(data)}개 · 서브 {sum(len(v['marks']) for v in data)}개", flush=True)
    dev = torch.device(a.gpu if torch.cuda.is_available() else "cpu")
    if a.probs:
        z = np.load(a.probs); P = {v["vid"]: z[v["vid"]] for v in data}
    else:
        print("1) 상태 모델: 영상 하나 빼고 학습", flush=True)
        P = X.lovo_probs(data, dev, X.CONFIGS["base"], a.seeds, a.steps)
    np.savez(out / "probs.npz", **P)
    print("2) 점수 계산까지 평가", flush=True)
    rows = evaluate(data, P)
    ref = json.load(open(REF, encoding="utf-8")) if REF.exists() else None
    worse, lines = compare(rows, ref)
    print("3) 서버 쪽 판단 가중치 확인", flush=True)
    wc = weights_check(data)
    if not a.no_candidate:
        print("4) 후보 모델 (전체 영상)", flush=True)
        import aug_candidate as AC
        AC.run(argparse.Namespace(gpu=a.gpu, seeds=a.seeds, steps=a.steps, config="base", probs=str(out / "probs.npz"),
                                  out=str(out)), data)
    verdict = "기준 없음" if ref is None else ("보류" if worse else "통과")
    rep = ["=" * 60, f"다시 학습 결과  {time.strftime('%Y-%m-%d %H:%M')}  ({(time.time() - t0) / 60:.0f}분)",
           f"정답 영상 {len(data)}개 · 서브 {sum(len(v['marks']) for v in data)}개", "",
           f"합계 (최종 점수 포함)  {fmt(total(rows, 'final'))}",
           f"합계 (최종 점수 없이)  {fmt(total(rows, 'nofinal'))}", "",
           "영상별 (최종 포함) 기준 → 이번:", *lines, "",
           f"서버 쪽 판단 가중치: 서브 {wc['n']}개 · 지금 {wc['now']:.1%} · 다시 맞춤 {wc['refit']:.1%}"
           + ("  → 다시 맞추는 게 나음 (tools/video_train.py --with-lab --save)" if wc["refit"] > wc["now"] + 0.005 else "  → 지금 값 유지"),
           "", f"판정: {verdict}" + (f" (나빠진 영상: {', '.join(worse)})" if worse else ""),
           f"결과 폴더: {out}"]
    if verdict == "통과" and not a.no_candidate:
        rep.append(f"교체하려면: .venv/bin/python tools/retrain_all.py --adopt {out}")
    txt = "\n".join(rep); print(txt)
    (out / "report.txt").write_text(txt, encoding="utf-8")
    (out / "report.json").write_text(json.dumps({"verdict": verdict, "worse": worse, "rows": rows, "weights": wc,
                                                 "videos": [v["vid"] for v in data]}, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.set_reference:
        REF.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        print("기준(reference.json) 저장")


if __name__ == "__main__":
    main()
