"""이미지도 보는 상태 모델(state_img.pt) + 그에 맞춘 서브 판별기(serve_clf.json) 후보 만들기.

  python tools/state_img_train.py --lovo          # 영상 하나씩 빼고 학습 → 뺀 영상 확률 (평가·판별기용)
  python tools/state_img_train.py --out <폴더>     # 정답 영상 전부로 학습해 후보 저장 (--probs-img 로 위 확률)

이미지 특징: tools/scene_embed.py 로 data/generated/tmp/scene/<vid>.npz 를 먼저 만들어 둔다.
운영은 관절 모델(state_model.pt) 확률과 이 모델 확률을 반씩 평균 (app/state_net.state_probs).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import retrain_all as R, aug_experiment as X   # noqa: E402
from serve_clf import auc  # noqa: E402
from app import state_net as N  # noqa: E402
SC = ROOT / "data" / "generated" / "tmp" / "scene"


def attach(data):
    """영상마다 이미지 특징 (영상 평균 뺌) → 전체 평균·표준편차로 맞춤. (mu, sd) 반환"""
    for v in data:
        s = np.load(SC / f"{v['vid']}.npz")
        idx = np.clip(np.searchsorted(s["t"], v["t"]), 0, len(s["t"]) - 1)
        e, ef = s["emb"].astype(np.float32), s["emb_flip"].astype(np.float32)
        c = e.mean(0)
        v["img"], v["img_f"] = (e - c)[idx], (ef - c)[idx]
    allv = np.concatenate([v["img"] for v in data]); mu, sd = allv.mean(0), allv.std(0) + 1e-3
    for v in data:
        v["img"] = (v["img"] - mu) / sd; v["img_f"] = (v["img_f"] - mu) / sd
    return mu, sd


def train(vids, dev, steps=1500, crop=600, seed=0, player_drop=0.15, img_drop=0.2):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = N.TCNImg(vids[0]["x"].shape[-1]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    cnt = np.bincount(np.concatenate([v["y"] for v in vids]), minlength=4).astype(np.float64)
    wt = (cnt.sum() / np.maximum(cnt, 1)) ** 0.5; wt /= wt.mean()
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(wt, dtype=torch.float32, device=dev))
    m.train()
    for _ in range(steps):
        xb, ib, yb = [], [], []
        for _ in range(16):
            v = vids[rng.integers(len(vids))]
            s = rng.integers(0, max(1, len(v["y"]) - crop))
            x, y = v["x"][s:s + crop], v["y"][s:s + crop]
            if rng.random() < 0.5:
                x = N.flip_x(x); im = v["img_f"][s:s + crop]
            else:
                im = v["img"][s:s + crop]
            if player_drop:
                x = x.copy()
                for pk in range(4):
                    if rng.random() < player_drop:
                        a = rng.integers(0, len(x)); b = a + rng.integers(15, 90); x[a:b, pk] = 0
            if rng.random() < img_drop:   # 이미지 없이도 판단하게
                im = np.zeros_like(im)
            xb.append(x); ib.append(im); yb.append(y)
        n = min(len(y) for y in yb)
        loss = lossf(m(torch.tensor(np.stack([x[:n] for x in xb]), device=dev),
                       torch.tensor(np.stack([x[:n] for x in ib]), device=dev)),
                     torch.tensor(np.stack([y[:n] for y in yb]), device=dev))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    m.eval(); return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="후보 저장 폴더")
    ap.add_argument("--probs-base", default=str(ROOT / "data/generated/tmp/aug/probs_base_15.npz"), help="관절 모델 영상 빼고 낸 확률")
    ap.add_argument("--probs-img", default=str(ROOT / "data/generated/tmp/aug/probs_img_c.npz"), help="이미지 모델 영상 빼고 낸 확률")
    ap.add_argument("--gpu", default="cuda:1"); ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    data = R.load(); mu, sd = attach(data); dev = torch.device(a.gpu if torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    vids = [v["vid"] for v in data]
    models = []
    for s in range(a.seeds):
        t0 = time.time(); m = train(data, dev, seed=s)
        models.append({k: v.detach().cpu() for k, v in m.state_dict().items()})
        print(f"  시드 {s} {time.time() - t0:.0f}초", flush=True)
    torch.save({"fin": int(data[0]["x"].shape[-1]), "ch": 64, "k": 4, "models": models, "mu": mu, "sd": sd,
                "scene": {"model": "dinov2_vits14", "fps": 3.0, "size": [224, 392], "center": "영상 평균 뺌"},
                "videos": vids, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, out / "state_img.pt")
    # 서브 판별기: 두 모델 평균 확률(영상 빼고 낸 것)로 만든 후보 특징
    zb, zi = np.load(a.probs_base), np.load(a.probs_img)
    P = {v: (zb[v] + zi[v]) / 2 for v in vids}
    F = [N.cand_feats(v["t"], P[v["vid"]], v["cands"]) for v in data]; Y = [v["real"] for v in data]
    lovo = np.concatenate([N.clf_proba(F[i], X.clf_fit(np.concatenate([F[j] for j in range(len(F)) if j != i]),
                                                        np.concatenate([Y[j] for j in range(len(F)) if j != i]))) for i in range(len(F))])
    ya = np.concatenate(Y); cmu, csd, w, b = X.clf_fit(np.concatenate(F), ya); lauc = round(float(auc(lovo, ya)), 4)
    (out / "serve_clf.json").write_text(json.dumps(
        {"names": N.CLF_NAMES, "mu": cmu.tolist(), "sd": csd.tolist(), "w": w.tolist(), "b": float(b), "videos": vids,
         "n": int(len(ya)), "n_fake": int(len(ya) - ya.sum()), "lovo_auc": lauc, "probs": "관절 모델 + 이미지 모델 평균",
         "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez(out / "probs.npz", **P)
    print(f"판별기: 후보 {len(ya)} · 영상 빼고 AUC {lauc}\n저장 {out}")


if __name__ == "__main__":
    main()
