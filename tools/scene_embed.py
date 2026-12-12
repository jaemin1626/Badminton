"""화면 전체 이미지 특징 뽑기 (app/scene.py 와 같은 방식) — 학습·실험용 일괄 실행.
결과: data/generated/tmp/scene/<vid>.npz (t, emb, emb_flip). 운영 분석은 <영상 폴더>/scene.npz 에 따로 캐시.

  python tools/scene_embed.py --vids a,b
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import main as M, scene as S

OUT = ROOT / "data" / "generated" / "tmp" / "scene"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--vids", required=True)
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    for v in a.vids.split(","):
        if (OUT / f"{v}.npz").exists():
            continue
        t0 = time.time(); s = S.embed(str(M.source_path(M.DATA / v)))
        np.savez_compressed(OUT / f"{v}.npz", **s)
        print(f"{v}: {len(s['t'])}장 {time.time() - t0:.0f}초", flush=True)


if __name__ == "__main__":
    main()
