"""처음 보는 영상(학습에 안 쓴 영상)으로 운영 모델 vs 후보 모델 비교.
라벨 쪽 설정·추적(lab/config.json · lab/tracks.npz)을 쓴다. 운영·라벨 파일은 읽기만 한다.

모델 묶음마다: 상태 모델(state_model.pt) + 서브 판별기(serve_clf.json) → p_serve → score_events
채점: 정답 서브와 3초 안 1:1 → 맞음 / 놓침 / 가짜 · 서버 팀 맞음 (최종 점수 포함 · 미포함)

  .venv/bin/python tools/eval_unseen.py 20261114_match10 20261114_match11 20261114_match12
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import app.main as M  # noqa: E402
import video_server_test as V  # noqa: E402
from app import analysis as A, server_model as SM, state_net as N  # noqa: E402

MODELS = {
    "운영": (ROOT / "app/assets/state_model.pt", ROOT / "app/assets/serve_clf.json"),
    "후보(all)": (ROOT / "data/generated/tmp/aug/candidate/state_model.pt", ROOT / "data/generated/tmp/aug/candidate/serve_clf.json"),
}
OUT = ROOT / "data" / "generated" / "tmp" / "unseen"


def load_pair(sm_path, clf_path):
    z = torch.load(sm_path, map_location="cpu", weights_only=False)
    ms = []
    for sd in z["models"]:
        m = N.TCN(z["fin"], ch=z.get("ch", 64), k=z.get("k", 4)); m.load_state_dict(sd); m.eval(); ms.append(m)
    c = json.load(open(clf_path, encoding="utf-8"))
    return ms, (np.array(c["mu"]), np.array(c["sd"]), np.array(c["w"]), float(c["b"])), z.get("videos")


def score(c, marks, setup, sides, final):
    sc, sm = A.score_events(copy.deepcopy(c), {**setup, "final": dict(final) if final else None}, sides)
    cnt = [e for e in sc if not e.get("removed") and not e.get("skipped") and e.get("kind", "serve") == "serve"
           and not e.get("start_mark")]
    pp = V.match_events(marks, cnt)
    hit = {i for i, _ in pp}
    return dict(hit=len(pp), miss=len(marks) - len(pp), fake=len(cnt) - len(pp),
                srv=sum(cnt[k].get("server") == marks[i]["server"] for i, k in pp),
                failed=bool(isinstance(sm, dict) and sm.get("final_failed")),
                missed_t=[round(marks[i]["t"], 1) for i in range(len(marks)) if i not in hit],
                fake_t=[round(cnt[k]["t"], 1) for k in range(len(cnt)) if k not in {k for _, k in pp}])


def main():
    vids = sys.argv[1:]
    pairs = {k: load_pair(*v) for k, v in MODELS.items()}
    for k, (_, _, tv) in pairs.items():
        assert not set(vids) & set(tv or []), f"{k} 모델이 평가 영상으로 학습됨"
    res = {}
    for vid in vids:
        L = M.DATA / vid / "lab"
        cfg = json.load(open(L / "config.json", encoding="utf-8"))
        tr = A.load_tracks(L / "tracks.npz")
        setup, sides = M._setup_from(cfg)
        marks = V.truth(vid, {"setup": setup, "sides": sides})
        final = json.load(open(ROOT / "data/labels" / f"{vid}.json", encoding="utf-8"))["final"]
        c = A.find_serves(tr, cfg.get("match", {}).get("mode", "doubles"))
        A.serve_looks(str(M.source_path(M.DATA / vid)), tr, cfg, c)
        for i, x in enumerate(c):
            x["id"] = f"e{i:04d}"
        SM.apply(c, cfg.get("match", {}).get("server_judge") or "algorithm", lambda: tr)
        x, t = N.frame_feats(tr)
        lost = float(np.isnan(tr["pos"][..., 0]).any(1).mean())
        res[vid] = {"truth": len(marks), "cands": len(c), "lost": round(lost, 3)}
        for name, (ms, clf, _) in pairs.items():
            P = np.mean([N.predict(m, x, torch.device("cpu")) for m in ms], 0)
            cc = copy.deepcopy(c)
            X = N.cand_feats(t, P, cc); pc = N.clf_proba(X, clf)
            for e, xx, q in zip(cc, X, pc):
                e["p_state"] = round(float(xx[0]), 3); e["p_serve"] = round(float(q), 3)
            res[vid][name] = {"final": score(cc, marks, setup, sides, final), "nofinal": score(cc, marks, setup, sides, None)}
        print(f"\n== {vid}  정답 {len(marks)} · 규칙 후보 {len(c)} · 선수 놓친 샘플 {lost:.1%}")
        for name in pairs:
            r = res[vid][name]
            for k in ("final", "nofinal"):
                q = r[k]
                print(f"  {name:8s} {'최종 포함' if k == 'final' else '미포함  '}  맞음 {q['hit']:3d} 놓침 {q['miss']:2d} 가짜 {q['fake']:2d} 서버 {q['srv']:3d}"
                      f"{' (최종 실패)' if q['failed'] else ''}  놓침 {q['missed_t']} 가짜 {q['fake_t']}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장", OUT / "summary.json")


if __name__ == "__main__":
    main()
