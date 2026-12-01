"""keep_alt(예비 후보) 실험 2: 서브 판별기를 예비 후보까지 넣어 다시 학습해 비교. 판별기는 '영상 하나 빼고' 학습.
상태 모델은 운영 것(9개 영상으로 학습)을 그대로 쓴다 → 그 9개는 상태 모델 기준으로는 학습에 쓴 영상.
기준(base)도 같은 방식(판별기 영상 빼고 다시 학습)으로 돌려 공정하게 비교한다.

  .venv/bin/python tools/eval_alt_clf.py
"""
from __future__ import annotations

import copy
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import app.main as M  # noqa: E402
import video_server_test as V  # noqa: E402
from eval_rules import UNSEEN, VIDS, load  # noqa: E402
from serve_clf import auc, fit  # noqa: E402
from app import analysis as A, server_model as SM, state_net as N  # noqa: E402

OUT = ROOT / "data" / "generated" / "tmp" / "rules"


def prep(vid, params, cache):
    cfg, tr = cache.setdefault(vid, load(vid))
    setup, sides = M._setup_from(cfg)
    marks = V.truth(vid, {"setup": setup, "sides": sides})
    final = json.load(open(ROOT / "data/labels" / f"{vid}.json", encoding="utf-8"))["final"]
    c = A.find_serves(tr, cfg.get("match", {}).get("mode", "doubles"), params)
    A.serve_looks(str(M.source_path(M.DATA / vid)), tr, cfg, c, cache=cache.setdefault(vid + ":looks", {}))
    for i, x in enumerate(c):
        x["id"] = f"e{i:04d}"
    SM.apply(c, cfg.get("match", {}).get("server_judge") or "algorithm", lambda: tr)
    if vid + ":P" not in cache:
        cache[vid + ":P"] = N.state_probs(tr)
    t, P = cache[vid + ":P"]
    X = N.cand_feats(t, P, c)
    real = {k for _, k in V.match_events(marks, c)}
    y = np.array([k in real for k in range(len(c))], float)
    return dict(vid=vid, c=c, X=X, y=y, setup=setup, sides=sides, marks=marks, final=final)


def score(d, clf):
    c = copy.deepcopy(d["c"])
    pc = N.clf_proba(d["X"], clf)
    for e, x, q in zip(c, d["X"], pc):
        e["p_state"] = round(float(x[0]), 3); e["p_serve"] = round(float(q), 3)
    out = {}
    for name, fin in (("final", d["final"]), ("nofinal", None)):
        sc, sm = A.score_events(copy.deepcopy(c), {**d["setup"], "final": dict(fin) if fin else None}, d["sides"])
        cnt = [e for e in sc if not e.get("removed") and not e.get("skipped") and e.get("kind", "serve") == "serve"
               and not e.get("start_mark")]
        pp = V.match_events(d["marks"], cnt)
        out[name] = [len(pp), len(d["marks"]) - len(pp), len(cnt) - len(pp),
                     sum(cnt[k].get("server") == d["marks"][i]["server"] for i, k in pp)]
    return out


def main():
    cache = {}
    res = {}
    for name, kv in (("base", {}), ("alt", {"keep_alt": 1.0})):
        params = dataclasses.replace(A.Params(), **kv)
        D = [prep(v, params, cache) for v in VIDS]
        lo = []
        res[name] = {}
        for d in D:
            rest = [e for e in D if e is not d]
            clf = fit(np.concatenate([e["X"] for e in rest]), np.concatenate([e["y"] for e in rest]))
            lo.append(N.clf_proba(d["X"], clf))
            res[name][d["vid"]] = score(d, clf)
        ya = np.concatenate([d["y"] for d in D])
        print(f"\n[{name}] 후보 {len(ya)} (가짜 {int(len(ya) - ya.sum())}) · 판별기 영상 빼고 AUC {auc(np.concatenate(lo), ya):.3f}", flush=True)
    print("\n영상              | base 최종 포함 · 미포함        | alt 최종 포함 · 미포함   (맞음/놓침/가짜/서버)")
    for v in VIDS:
        b, a = res["base"][v], res["alt"][v]
        f = lambda r: f"{'/'.join(map(str, r['final']))} · {'/'.join(map(str, r['nofinal']))}"  # noqa: E731
        mark = "" if b == a else ("  ↑" if (a["final"][0] - a["final"][2] + a["nofinal"][0] - a["nofinal"][2]) >
                                  (b["final"][0] - b["final"][2] + b["nofinal"][0] - b["nofinal"][2]) else "  ↓")
        print(f"{v:18s}{'*' if v in UNSEEN else ' '}| {f(b):28s} | {f(a)}{mark}")
    for name in res:
        for k in ("final", "nofinal"):
            for grp, vv in (("전체", VIDS), ("처음 보는", [v for v in VIDS if v in UNSEEN])):
                t = np.sum([res[name][v][k] for v in vv], 0)
                print(f"  {name:5s} {'최종 포함' if k == 'final' else '미포함  '} {grp:5s} {'/'.join(map(str, t))}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "alt_clf.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
