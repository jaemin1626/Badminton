"""서브 팀(가까운 쪽/먼 쪽) 이미지 분류기 실험 — DINOv2 특징 + 작은 분류기.

서브 묶음 = 서브 순간 전후 이미지 N장 × 선수 4명.
  선수마다: 잘라낸 이미지의 DINOv2(ViT-S/14) 특징(장마다) + 코트 위치 → '이 선수가 서버' 점수
  4명 점수 softmax → 가까운 쪽 두 명 확률 합 = p_near
학습 데이터
  AI-Hub 서브 묶음 (사람이 서버 선수 지정, 1826개) : 서버 선수 1명 맞히기
  우리 영상 정답 서브 (가까운 쪽/먼 쪽)            : 서버 쪽 맞히기
평가: 우리 영상 하나 빼고 학습 → 뺀 영상 (서브마다 쪽 정확도 · 점수 계산 후 서버 정답 수)
운영 파일(app/assets)은 건드리지 않는다. 결과: data/generated/tmp/server_img/

  .venv/bin/python tools/server_img.py embed --gpu cuda:5     # 특징 뽑기(캐시)
  .venv/bin/python tools/server_img.py eval  --gpu cuda:5     # 학습·평가
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
OUT = ROOT / "data" / "generated" / "tmp" / "server_img"
IMG = ROOT / "data" / "images"
CONV = IMG / "converted"
W, NET = 6.1, 6.7
PIDS = ["f1", "f2", "n1", "n2"]
OFFS = (-0.2, -0.07, 0.07, 0.2)       # 우리 영상: 서브 후보 시각 기준 이미지 시각 (초)
NF = 4                                # 묶음당 장 수 (모자라면 반복)
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


# ---------------------------------------------------------------- 특징 뽑기

def crop(im, box, size=224, pad=0.15):
    """박스를 조금 넓혀 정사각형으로 잘라 size 로 (화면 밖은 검정)"""
    x1, y1, x2, y2 = map(float, box)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = max(x2 - x1, y2 - y1) * (1 + pad)
    a, b = int(round(cx - s / 2)), int(round(cy - s / 2)); s = int(round(s))
    H, Wd = im.shape[:2]
    out = np.zeros((s, s, 3), np.uint8)
    xa, ya, xb, yb = max(a, 0), max(b, 0), min(a + s, Wd), min(b + s, H)
    if xb > xa and yb > ya:
        out[ya - b:yb - b, xa - a:xb - a] = im[ya:yb, xa:xb]
    out = cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)
    return ((out[..., ::-1].astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


def pos_feat(p, side_near):
    """코트 위치 특징 (m): x 가운데 기준 · 네트 거리 · 쪽"""
    if p is None or np.any(np.isnan(p)):
        return [0, 0, 0, 0, 0]
    x, y = float(p[0]), float(p[1])
    return [x / W - 0.5, abs(y - NET) / NET, (y - NET) / NET, float(side_near), 1.0]


class Embedder:
    def __init__(self, dev):
        self.m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).to(dev).eval().half()
        self.dev = dev

    @torch.no_grad()
    def __call__(self, crops):
        out = []
        for i in range(0, len(crops), 256):
            x = torch.tensor(np.stack(crops[i:i + 256]), device=self.dev).half()
            out.append(self.m(x).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 384), np.float32)


def aihub_bundles():
    labs = {}
    for l in open(CONV / "serve.jsonl", encoding="utf-8"):
        r = json.loads(l); labs[r["clip"]] = r
    idx = {}
    for l in open(CONV / "index.jsonl", encoding="utf-8"):
        r = json.loads(l); idx[r["id"]] = r
    out = []
    for c, r in labs.items():
        if r.get("status") != "serve" or r.get("bulk") or r.get("server_track") not in PIDS:
            continue
        fr = [idx[f] for f in r["frames"] if f in idx]
        if fr:
            out.append({"clip": c, "server": PIDS.index(r["server_track"]), "view": r.get("view"), "frames": fr,
                        "group": f"{fr[0]['date']}_{fr[0]['org']}"})
    return out


def embed_aihub(E):
    B = aihub_bundles()
    print("AI-Hub 서브 묶음", len(B), flush=True)
    feats, pos, mask, y, meta = [], [], [], [], []
    t0 = time.time()
    for bi, b in enumerate(B):
        fr = (b["frames"] * NF)[:NF] if len(b["frames"]) < NF else b["frames"][:NF]
        crops, slot = [], []
        P = np.zeros((NF, 4, 5), np.float32); M = np.zeros((NF, 4), bool)
        for j, f in enumerate(fr):
            ann = json.load(open(CONV / f["ann"], encoding="utf-8"))
            im = cv2.imread(str(IMG / f["img"]))
            if im is None:
                continue
            for p in ann["people"]:
                if p.get("role") != "player" or p.get("pid") not in PIDS:
                    continue
                k = PIDS.index(p["pid"])
                crops.append(crop(im, p["bbox"])); slot.append((j, k))
                P[j, k] = pos_feat(p.get("court_pos"), p["pid"][0] == "n"); M[j, k] = True
        F = np.zeros((NF, 4, 384), np.float16)
        for (j, k), e in zip(slot, E(crops)):
            F[j, k] = e
        feats.append(F); pos.append(P); mask.append(M); y.append(b["server"])
        meta.append({"clip": b["clip"], "view": b["view"], "group": b["group"]})
        if bi % 200 == 0:
            print(f"  {bi}/{len(B)} {time.time() - t0:.0f}초", flush=True)
    return {"F": np.stack(feats), "P": np.stack(pos), "M": np.stack(mask), "y": np.array(y), "meta": meta}


def embed_videos(E):
    import video_train as T
    T.USE_LAB = True
    data = T.build({}, ROOT / "data" / "video_train_cache_lab.pkl")
    from app import analysis as A
    import app.main as M
    out = {}
    for v in data:
        tr = A.load_tracks(v["tr"]); t = tr["t"]
        slots = [str(s) for s in tr["slots"]]
        order = [i for i, s in enumerate(slots) if s.startswith("far")][:2] + [i for i, s in enumerate(slots) if s.startswith("near")][:2]
        cap = cv2.VideoCapture(str(M.source_path(M.DATA / v["vid"])))
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = len(v["cands"])
        F = np.zeros((n, NF, 4, 384), np.float16); P = np.zeros((n, NF, 4, 5), np.float32); Mk = np.zeros((n, NF, 4), bool)
        t0 = time.time()
        for ci, c in enumerate(v["cands"]):
            crops, slot = [], []
            for j, o in enumerate(OFFS):
                ts = c["t"] + o
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(ts * fps)))
                ok, im = cap.read()
                if not ok:
                    continue
                i = int(np.argmin(np.abs(t - ts)))
                for k, si in enumerate(order):
                    bx = tr["box"][i, si]
                    if np.any(np.isnan(bx)) or bx[2] - bx[0] < 4:
                        continue
                    crops.append(crop(im, bx)); slot.append((j, k))
                    P[ci, j, k] = pos_feat(tr["pos"][i, si], k >= 2); Mk[ci, j, k] = True
            for (j, k), e in zip(slot, E(crops)):
                F[ci, j, k] = e
        # 정답 라벨: 정답 서브와 짝지은 후보만 (가까운 쪽 서브 = 1)
        lab = np.full(n, -1)
        for r in v["rows"]:
            lab[r["k"]] = int(r["near"])
        out[v["vid"]] = {"F": F, "P": P, "M": Mk, "near": lab}
        print(f"  {v['vid']}: 후보 {n} · 정답 짝 {(lab >= 0).sum()} · {time.time() - t0:.0f}초", flush=True)
    return out


# ---------------------------------------------------------------- 모델

class Net(nn.Module):
    """선수마다(같은 가중치) 장별 특징 → 평균·변화 → 서버 점수. 4명 softmax"""
    def __init__(self, d=384, h=128, drop=0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d + 5, h), nn.GELU(), nn.Dropout(drop))
        self.head = nn.Sequential(nn.Linear(3 * h, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, 1))

    def forward(self, F, P, M):                       # F [B,N,4,384] P [B,N,4,5] M [B,N,4]
        z = self.proj(torch.cat([F, P], -1))          # [B,N,4,h]
        m = M.float().unsqueeze(-1)
        cnt = m.sum(1).clamp(min=1)
        mean = (z * m).sum(1) / cnt
        mx = (z * m - (1 - m) * 1e4).max(1).values * (cnt > 0.5).float()
        dif = z[:, -1] - z[:, 0]
        s = self.head(torch.cat([mean, mx, dif], -1)).squeeze(-1)   # [B,4]
        seen = M.any(1)
        return s.masked_fill(~seen, -1e4)


def p_near(logits):
    pr = torch.softmax(logits, -1)
    return pr[:, 2:].sum(-1)


def train(ai, vids, dev, steps=3000, seed=0, w_vid=3.0, use_ai=True):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    if use_ai:
        aF, aP, aM, ay = (torch.tensor(ai[k]).to(dev) for k in ("F", "P", "M", "y"))
        aF = aF.float()
    vF = torch.tensor(np.concatenate([v["F"][v["near"] >= 0] for v in vids])).float().to(dev)
    vP = torch.tensor(np.concatenate([v["P"][v["near"] >= 0] for v in vids])).to(dev)
    vM = torch.tensor(np.concatenate([v["M"][v["near"] >= 0] for v in vids])).to(dev)
    vy = torch.tensor(np.concatenate([v["near"][v["near"] >= 0] for v in vids])).float().to(dev)
    net.train()
    for _ in range(steps):
        loss = 0
        if use_ai:
            i = torch.tensor(rng.integers(0, len(ay), 64), device=dev)
            F, P, M = aF[i], aP[i], aM[i]
            if rng.random() < 0.5:      # 좌우 뒤집기: x 위치 부호만 (이미지 특징은 그대로)
                P = P.clone(); P[..., 0] = -P[..., 0]
            loss = loss + nn.functional.cross_entropy(net(F + 0.05 * torch.randn_like(F), P, M), ay[i])
        j = torch.tensor(rng.integers(0, len(vy), 32), device=dev)
        F, P, M = vF[j], vP[j], vM[j]
        if rng.random() < 0.5:
            P = P.clone(); P[..., 0] = -P[..., 0]
        pn = p_near(net(F + 0.05 * torch.randn_like(F), P, M)).clamp(1e-4, 1 - 1e-4)
        loss = loss + w_vid * nn.functional.binary_cross_entropy(pn, vy[j])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    return net


@torch.no_grad()
def predict(net, v, dev):
    F = torch.tensor(v["F"]).float().to(dev); P = torch.tensor(v["P"]).to(dev); M = torch.tensor(v["M"]).to(dev)
    pn = p_near(net(F, P, M)).cpu().numpy()
    pn[~v["M"].any((1, 2))] = 0.5
    return pn


def end2end(v, pimg, judge):
    """p_near_model 을 이미지 분류기 값으로 바꿔 점수 계산 → 정답 서버 맞은 수"""
    from app import analysis as A, server_model as SM
    import video_server_test as V
    c = copy.deepcopy(v["cands"])
    for e, p in zip(c, pimg):
        e["p_near_model"] = float(p); e["model_server"] = None
    SM.apply(c, judge, lambda: None)
    sc, _ = A.score_events(c, v["setup"], v["sides"])
    cnt = [e for e in sc if not e.get("removed") and not e.get("skipped") and e.get("kind", "serve") == "serve" and not e.get("start_mark")]
    pp = V.match_events(v["marks"], cnt)
    return sum(cnt[k].get("server") == v["marks"][i]["server"] for i, k in pp)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["embed", "eval"])
    ap.add_argument("--gpu", default="cuda:5")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3000)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.gpu)
    if a.cmd == "embed":
        E = Embedder(dev)
        if not (OUT / "vids.pkl").exists():
            pickle.dump(embed_videos(E), open(OUT / "vids.pkl", "wb"))
        if not (OUT / "aihub.pkl").exists():
            pickle.dump(embed_aihub(E), open(OUT / "aihub.pkl", "wb"))
        return

    import video_train as T
    T.USE_LAB = True
    data = {v["vid"]: v for v in T.build({}, ROOT / "data" / "video_train_cache_lab.pkl")}
    for v in data.values():
        import video_server_test as V
        v["marks"] = V.truth(v["vid"], v)
    ai = pickle.load(open(OUT / "aihub.pkl", "rb")); vd = pickle.load(open(OUT / "vids.pkl", "rb"))
    print("AI-Hub", len(ai["y"]), "· 영상", {k: int((v["near"] >= 0).sum()) for k, v in vd.items()}, flush=True)
    res = {}
    head = ["알고리즘", "이미지(AI-Hub만)", "이미지(+영상)", "둘다(+영상)"]
    tot_acc = np.zeros(4); n_acc = 0; tot_e = np.zeros(4, int); n_e = 0
    for vid in vd:
        rest = [vd[u] for u in vd if u != vid]
        P_ai = np.mean([predict(train(ai, rest, dev, a.steps, s, w_vid=0.0), vd[vid], dev) for s in range(a.seeds)], 0)
        P_iv = np.mean([predict(train(ai, rest, dev, a.steps, s), vd[vid], dev) for s in range(a.seeds)], 0)
        v = data[vid]; lab = vd[vid]["near"]; k = lab >= 0
        alg = np.array([c.get("p_near_alg", c.get("p_near", 0.5)) for c in v["cands"]])
        accs = [((alg[k] >= .5) == lab[k]).mean(), ((P_ai[k] >= .5) == lab[k]).mean(), ((P_iv[k] >= .5) == lab[k]).mean(),
                ((((alg[k] - .5) + (P_iv[k] - .5)) >= 0) == lab[k]).mean()]
        e2e = [end2end(v, P_iv, "algorithm"), end2end(v, P_ai, "model"), end2end(v, P_iv, "model"), end2end(v, P_iv, "both")]
        tot_acc += np.array(accs) * k.sum(); n_acc += k.sum(); tot_e += e2e; n_e += len(v["marks"])
        res[vid] = {"acc": [round(float(x), 3) for x in accs], "e2e": e2e, "n": len(v["marks"]), "n_lab": int(k.sum())}
        print(f"  {vid:24s} 쪽 정확도 " + " ".join(f"{x:6.1%}" for x in accs) + " | 점수 후 서버 " + " ".join(f"{x:3d}" for x in e2e) + f" /{len(v['marks'])}", flush=True)
        np.save(OUT / f"p_{vid}.npy", np.stack([P_ai, P_iv]))
    print(f"\n  {'합계':24s} 쪽 정확도 " + " ".join(f"{x:6.1%}" for x in tot_acc / n_acc) + " | 점수 후 서버 " + " ".join(f"{x:3d}" for x in tot_e) + f" /{n_e}")
    print("  열 순서:", head)
    (OUT / "summary.json").write_text(json.dumps({"head": head, "rows": res, "acc": (tot_acc / n_acc).tolist(), "e2e": tot_e.tolist(), "n": n_e},
                                                 ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
