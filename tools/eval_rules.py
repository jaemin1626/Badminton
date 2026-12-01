"""서브 찾기 기준값(analysis.Params)을 바꿨을 때 사람 라벨 영상 전체로 전·후 비교 (운영 모델 그대로).
영상마다 운영 설정·추적(match.json · tracks.npz)이 있으면 그것을, 없으면 라벨 쪽(lab/)을 쓴다.

  .venv/bin/python tools/eval_rules.py --set base: --set alt:keep_alt=1
채점: 정답 서브와 3초 안 1:1 → 맞음 / 놓침 / 가짜 · 서버 팀 맞음 (최종 점수 포함 · 미포함)
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import app.main as M  # noqa: E402
import video_server_test as V  # noqa: E402
from app import analysis as A, server_model as SM, state_net as N  # noqa: E402

VIDS = ["20161110_match5", "20261108_match1", "20261108_match2", "20261108_match3", "20261108_match4", "20261114_match7",
        "20261114_match8", "20261114_match9", "match", "20261114_match10", "20261114_match11", "20261114_match12",
        "20261120_match14"]
UNSEEN = {"20261114_match10", "20261114_match11", "20261114_match12", "20261120_match14"}
OUT = ROOT / "data" / "generated" / "tmp" / "rules"


def load(vid):
    d = M.DATA / vid
    if (d / "match.json").exists() and (d / "tracks.npz").exists():
        return json.load(open(d / "match.json", encoding="utf-8")), A.load_tracks(d / "tracks.npz")
    return json.load(open(d / "lab/config.json", encoding="utf-8")), A.load_tracks(d / "lab/tracks.npz")


def run(vid, cfg, tr, params, looks):
    setup, sides = M._setup_from(cfg)
    marks = V.truth(vid, {"setup": setup, "sides": sides})
    final = json.load(open(ROOT / "data/labels" / f"{vid}.json", encoding="utf-8"))["final"]
    c = A.find_serves(tr, cfg.get("match", {}).get("mode", "doubles"), params)
    A.serve_looks(str(M.source_path(M.DATA / vid)), tr, cfg, c, cache=looks)
    for i, x in enumerate(c):
        x["id"] = f"e{i:04d}"
    SM.apply(c, cfg.get("match", {}).get("server_judge") or "algorithm", lambda: tr)
    N.add_p_serve(tr, c)
    out = {"cands": len(c), "alt": sum(1 for x in c if x.get("alt"))}
    for name, fin in (("final", final), ("nofinal", None)):
        sc, sm = A.score_events(copy.deepcopy(c), {**setup, "final": dict(fin) if fin else None}, sides)
        cnt = [e for e in sc if not e.get("removed") and not e.get("skipped") and e.get("kind", "serve") == "serve"
               and not e.get("start_mark")]
        pp = V.match_events(marks, cnt)
        hit = {i for i, _ in pp}; used = {k for _, k in pp}
        out[name] = dict(hit=len(pp), miss=len(marks) - len(pp), fake=len(cnt) - len(pp),
                         srv=sum(cnt[k].get("server") == marks[i]["server"] for i, k in pp),
                         missed=[round(marks[i]["t"], 1) for i in range(len(marks)) if i not in hit],
                         fakes=[round(cnt[k]["t"], 1) for k in range(len(cnt)) if k not in used],
                         alt_used=[round(e["t"], 1) for e in cnt if e.get("alt")])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=[], help="이름:키=값,키=값 (비우면 기본값)")
    ap.add_argument("--videos", default=",".join(VIDS))
    a = ap.parse_args()
    sets = {}
    for s in a.set or ["base:"]:
        name, _, kv = s.partition(":")
        sets[name] = {k: float(v) for k, v in (x.split("=") for x in kv.split(",") if x)}
    vids = a.videos.split(",")
    res = {n: {} for n in sets}
    for vid in vids:
        cfg, tr = load(vid); looks = {}
        for n, kv in sets.items():
            res[n][vid] = run(vid, cfg, tr, dataclasses.replace(A.Params(), **kv), looks)
        print(f"{vid:18s}{' *' if vid in UNSEEN else '  '} " + " | ".join(
            f"{n}: {r['final']['hit']}/{r['final']['miss']}/{r['final']['fake']} 서버 {r['final']['srv']} · 미포함 "
            f"{r['nofinal']['hit']}/{r['nofinal']['miss']}/{r['nofinal']['fake']} 서버 {r['nofinal']['srv']} (후보 {r['cands']}, 예비 {r['alt']})"
            for n, r in ((n, res[n][vid]) for n in sets)), flush=True)
    print("\n합계 (맞음/놓침/가짜/서버)   * = 처음 보는 영상")
    for n in sets:
        for k in ("final", "nofinal"):
            for grp, vv in (("전체", vids), ("처음 보는", [v for v in vids if v in UNSEEN])):
                t = [sum(res[n][v][k][x] for v in vv) for x in ("hit", "miss", "fake", "srv")]
                print(f"  {n:6s} {'최종 포함' if k == 'final' else '미포함  '} {grp:5s} {t[0]}/{t[1]}/{t[2]}/{t[3]}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"sets": sets, "res": res}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
