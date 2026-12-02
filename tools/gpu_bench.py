"""GPU 성능 측정 — 이 PC로 운영할 수 있는지 어림 (집 PC · 3080 등).
분석과 같은 방식(15fps 샘플 · 8장씩 사람 검출 · 코트 근처 사람 자세 추정)을 영상 앞부분 N초에 돌려
1) 영상 읽기 · 2) 검출 · 3) 자세 추정 시간을 따로 재고, 최대 GPU 메모리와 15분 경기 예상 분석 시간을 낸다.

  .venv/bin/python tools/gpu_bench.py 경기영상.mp4                # 앞 60초
  .venv/bin/python tools/gpu_bench.py 경기영상.mp4 --sec 120 --gpu 0
  (Windows: .venv\\Scripts\\python tools\\gpu_bench.py 경기영상.mp4)
결과는 화면에 표로 나오고, 같은 폴더에 gpu_bench_결과.json 으로도 남는다.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POSE_N = 10   # 장면당 자세 추정 인원 (실제 분석: 코트 근처 사람 · 보통 선수 4명 + 심판·옆 코트 몇 명)
sys.path.insert(0, str(ROOT))


def gpu_info(gpu: int):
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=name,memory.total,driver_version",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.strip()
        name, mem, drv = [x.strip() for x in out.split(",")]
        return {"name": name, "mem_total_mb": int(float(mem)), "driver": drv}
    except Exception as e:  # noqa: BLE001
        return {"error": f"nvidia-smi 실패: {e}"}


class VramWatch(threading.Thread):
    """0.2초마다 GPU 메모리 사용량을 읽어 최대값을 기록 (다른 프로그램 사용분 포함 → 시작 전 값을 뺌)"""
    def __init__(self, gpu):
        super().__init__(daemon=True); self.gpu = gpu; self.peak = 0; self.base = self.read(); self.stop = False

    def read(self):
        try:
            return int(float(subprocess.run(["nvidia-smi", "-i", str(self.gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                            capture_output=True, text=True, timeout=5).stdout.strip()))
        except Exception:  # noqa: BLE001
            return 0

    def run(self):
        while not self.stop:
            self.peak = max(self.peak, self.read()); time.sleep(0.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--sec", type=float, default=60.0, help="앞에서 몇 초를 잴지 (기본 60)")
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    os.environ["BADMINTON_GPU"] = str(a.gpu)

    import cv2
    import numpy as np
    from app import analysis as A, court as C
    from app.vision import get_models

    info = gpu_info(a.gpu)
    print("GPU:", info)
    watch = VramWatch(a.gpu); watch.start()
    t0 = time.time(); det, pose = get_models()
    prov = det.sess.get_providers()[0] if hasattr(det, "sess") else "?"
    t_load = time.time() - t0
    print(f"모델 불러오기 {t_load:.1f}초 · 실행기 {prov}")
    if "CUDA" not in prov and "Tensorrt" not in prov:
        print("⚠ GPU 로 돌지 않아요 (CPU). onnxruntime-gpu · CUDA · cuDNN · 드라이버 버전을 확인하세요")

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    end = min(total, int(a.sec * fps))
    step = max(1, round(fps / A.Params.sample_fps))
    print(f"영상 {W}×{H} · {fps:.1f}fps · 전체 {total / fps / 60:.1f}분 → 앞 {end / fps:.0f}초 측정 (샘플 {fps / step:.0f}fps)")

    # 코트를 모르니 '코트 근처' 대신 화면에서 가장 큰(가까운) 사람 POSE_N 명만 자세 추정 (실제 분석의 코트 근처 인원과 비슷하게)
    t_read = t_det = t_pose = 0.0; n_img = n_pose = 0
    gen = A._read_samples(cap, end, step, 8)
    warm = True
    while True:
        tr = time.time()
        try:
            imgs, idx = next(gen)
        except StopIteration:
            break
        if idx[-1] >= end:
            break
        t_read += time.time() - tr
        td = time.time(); ds = det(imgs, conf=0.30, iou=0.65); t_det_b = time.time() - td
        items = [(im, d[np.argsort(-(d[:, 3] - d[:, 1]))[:POSE_N]][:, :4]) for im, d in zip(imgs, ds)]
        tp = time.time(); pose.multi([(im, b) for im, b in items if len(b)]); t_pose_b = time.time() - tp
        if warm:   # 첫 묶음은 GPU 준비 시간이 섞여서 뺀다
            warm = False; continue
        t_det += t_det_b; t_pose += t_pose_b; n_img += len(imgs); n_pose += sum(len(b) for _, b in items)
    cap.release()
    watch.stop = True; watch.join(timeout=1)
    if not n_img:
        print("측정할 프레임이 없어요. --sec 를 늘려 보세요"); return
    per = (t_read + t_det + t_pose) / n_img
    samples_15min = 15 * 60 * fps / step
    res = {"gpu": info, "provider": prov, "video": f"{W}x{H}@{fps:.0f}", "samples": n_img,
           "ms_per_sample": {"read": round(t_read / n_img * 1000, 1), "detect": round(t_det / n_img * 1000, 1),
                             "pose": round(t_pose / n_img * 1000, 1), "total": round(per * 1000, 1)},
           "people_posed_per_sample": round(n_pose / n_img, 1),
           "vram_peak_mb": max(0, watch.peak - watch.base), "vram_total_mb": info.get("mem_total_mb"),
           "est_15min_match_min": round(samples_15min * per * 1.25 / 60, 1)}   # 1.25 = 추적·저장 등 나머지 어림
    print("\n=== 결과 ===")
    print(f"샘플 {n_img}장 · 장당  읽기 {res['ms_per_sample']['read']}ms · 검출 {res['ms_per_sample']['detect']}ms · "
          f"자세 {res['ms_per_sample']['pose']}ms ({res['people_posed_per_sample']}명) = {res['ms_per_sample']['total']}ms")
    print(f"최대 GPU 메모리 약 {res['vram_peak_mb']}MB / {res['vram_total_mb']}MB")
    print(f"15분 경기 분석 예상 약 {res['est_15min_match_min']}분 (참고: 서버 A100 은 약 6~7분)")
    if res["ms_per_sample"]["read"] > res["ms_per_sample"]["detect"] + res["ms_per_sample"]["pose"]:
        print("→ 영상 읽기(CPU)가 GPU 보다 느려요. CPU 가 병목이라 GPU 를 바꿔도 크게 안 빨라져요")
    out = Path.cwd() / "gpu_bench_결과.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장:", out)


if __name__ == "__main__":
    main()
