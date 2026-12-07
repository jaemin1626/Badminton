"""사람 라벨 영상 전체(13개)로 '영상 하나 빼고' 실험: 상태 모델 설정 × 후보 규칙 설정 비교. 운영 파일은 건드리지 않는다.

1) 상태 모델 (GPU): 뺀 영상마다 나머지로 학습(시드 3) → 뺀 영상 상태 확률 저장
   .venv/bin/python tools/exp_full.py train --state base  [--only v1,v2] [--gpu cuda:7]
   .venv/bin/python tools/exp_full.py train --state focus
2) 채점 (CPU): 규칙 설정마다 후보 → 판별기(영상 빼고 학습) → 점수 계산 → 맞음/놓침/가짜/서버
   .venv/bin/python tools/exp_full.py score --states base,focus --rules base:,alt:keep_alt=1
상태 모델 설정은 tools/aug_experiment.CONFIGS (base · focus 등). focus = 짧은 랠리(5초 미만) 서브 주변 구간을 절반 비율로 뽑아 학습.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import app.main as M  # noqa: E402
import aug_experiment as X  # noqa: E402
import state_model as SM4  # noqa: E402
import video_server_test as V  # noqa: E402
from eval_rules import UNSEEN, load  # noqa: E402
from serve_clf import auc, fit  # noqa: E402
from app import analysis as A, server_model as SM, state_net as N  # noqa: E402

VIDS = ["20161110_match5", "20261108_match1", "20261108_match2", "20261108_match3", "20261108_match4", "20261114_match7",
        "20261114_match8", "20261114_match9", "match", "20261114_match10", "20261114_match11", "20261114_match12",
        "20261120_match13", "20261120_match14"]
OUT = ROOT / "data" / "generated" / "tmp" / "full"
SHORT = 5.0   # s, 이보다 짧은 랠리 = 짧은 랠리


def base_data():
    SM4.POS_HALF = 1.2
    D = []
    for vid in VIDS:
        cfg, tr = load(vid)
        setup, sides = M._setup_from(cfg)
        marks = V.truth(vid, {"setup": setup, "sides": sides})
        x, t = N.frame_feats(tr)
        y = SM4.labels4(t, marks)
        short = [m["t"] for m in marks if m.get("end") and m["end"] - m["t"] < SHORT]
        fi = np.searchsorted(t, short) if short else np.array([], int)
        final = json.load(open(ROOT / "data/labels" / f"{vid}.json", encoding="utf-8"))["final"]
        D.append(dict(vid=vid, cfg=cfg, tr=tr, setup=setup, sides=sides, marks=marks, x=x, t=t, y=y, focus_idx=fi, final=final))
    return D


def cmd_train(a):
    D = base_data()
    aug = X.CONFIGS[a.state]
    dev = torch.device(a.gpu if torch.cuda.is_available() else "cpu")
    only = a.only.split(",") if a.only else VIDS
    OUT.mkdir(parents=True, exist_ok=True)
    for d in D:
        if d["vid"] not in only:
            continue
        t0 = time.time()
        rest = [e for e in D if e is not d]
        P = np.mean([SM4.predict(X.train(rest, dev, aug, a.steps, seed=s), d["x"], dev) for s in range(a.seeds)], 0)
        np.save(OUT / f"P_{a.state}_{d['vid']}.npy", P)
        print(f"  [{a.state}] 뺀 영상 {d['vid']} {time.time() - t0:.0f}초", flush=True)


def cands(d, params, cache):
    key = (d["vid"], tuple(sorted(dataclasses.asdict(params).items())))
    if key not in cache:
        c = A.find_serves(d["tr"], d["cfg"].get("match", {}).get("mode", "doubles"), params)
        A.serve_looks(str(M.source_path(M.DATA / d["vid"])), d["tr"], d["cfg"], c, cache=cache.setdefault(d["vid"] + ":looks", {}))
        for i, x in enumerate(c):
            x["id"] = f"e{i:04d}"
        SM.apply(c, d["cfg"].get("match", {}).get("server_judge") or "algorithm", lambda: d["tr"])
        real = {k for _, k in V.match_events(d["marks"], c)}
        cache[key] = (c, np.array([k in real for k in range(len(c))], float))
    return cache[key]


def score_one(d, c, X_, clf):
    c = copy.deepcopy(c)
    pc = N.clf_proba(X_, clf)
    for e, x, q in zip(c, X_, pc):
        e["p_state"] = round(float(x[0]), 3); e["p_serve"] = round(float(q), 3)
    out = {}
    for name, fin in (("final", d["final"]), ("nofinal", None)):
        sc, sm = A.score_events(copy.deepcopy(c), {**d["setup"], "final": dict(fin) if fin else None}, d["sides"])
        cnt = [e for e in sc if not e.get("removed") and not e.get("skipped") and e.get("kind", "serve") == "serve"
               and not e.get("start_mark")]
        pp = V.match_events(d["marks"], cnt)
        hit = {i for i, _ in pp}; used = {k for _, k in pp}
        out[name] = dict(n=[len(pp), len(d["marks"]) - len(pp), len(cnt) - len(pp),
                            sum(cnt[k].get("server") == d["marks"][i]["server"] for i, k in pp)],
                         missed=[round(d["marks"][i]["t"], 1) for i in range(len(d["marks"])) if i not in hit],
                         fakes=[round(cnt[k]["t"], 1) for k in range(len(cnt)) if k not in used])
    return out


def cmd_score(a):
    D = base_data()
    rules = {}
    for s in a.rules.split(","):
        n, _, kv = s.partition(":")
        rules[n] = {k: float(v) for k, v in (x.split("=") for x in kv.split(";") if x)}
    cache, res = {}, {}
    for st in a.states.split(","):
        P = {d["vid"]: np.load(OUT / f"P_{st}_{d['vid']}.npy") for d in D}
        for rn, kv in rules.items():
            params = dataclasses.replace(A.Params(), **kv)
            C = [cands(d, params, cache) for d in D]
            F = [N.cand_feats(d["t"], P[d["vid"]], c) for d, (c, _) in zip(D, C)]
            Y = [y for _, y in C]
            name = f"{st}+{rn}"; res[name] = {}
            lo = []
            for i, d in enumerate(D):
                clf = fit(np.concatenate([F[j] for j in range(len(D)) if j != i]), np.concatenate([Y[j] for j in range(len(D)) if j != i]))
                lo.append(N.clf_proba(F[i], clf))
                res[name][d["vid"]] = score_one(d, C[i][0], F[i], clf)
            print(f"[{name}] 후보 {sum(len(y) for y in Y)} · 판별기 AUC {auc(np.concatenate(lo), np.concatenate(Y)):.3f}", flush=True)
    names = list(res)
    print("\n영상별 (최종 포함 · 미포함 = 맞음/놓침/가짜/서버)   * = 예전 학습에 안 쓰인 영상")
    for d in D:
        v = d["vid"]
        print(f"{v:18s}{'*' if v in UNSEEN else ' '} " + " | ".join(
            f"{n}: {'/'.join(map(str, res[n][v]['final']['n']))} · {'/'.join(map(str, res[n][v]['nofinal']['n']))}" for n in names))
    print("\n합계 (맞음/놓침/가짜/서버)")
    for n in names:
        tf = np.sum([res[n][d['vid']]['final']['n'] for d in D], 0); tn = np.sum([res[n][d['vid']]['nofinal']['n'] for d in D], 0)
        print(f"  {n:14s} 최종 포함 {'/'.join(map(str, tf))} · 미포함 {'/'.join(map(str, tn))}")
    (OUT / "score.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train"); t.add_argument("--state", default="base"); t.add_argument("--only", default="")
    t.add_argument("--gpu", default="cuda:7"); t.add_argument("--seeds", type=int, default=3); t.add_argument("--steps", type=int, default=1500)
    s = sp.add_parser("score"); s.add_argument("--states", default="base"); s.add_argument("--rules", default="base:")
    a = ap.parse_args()
    cmd_train(a) if a.cmd == "train" else cmd_score(a)


if __name__ == "__main__":
    main()
