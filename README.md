<div align="center">

# 🏸 Smash Score

**배드민턴 복식 경기 영상을 올리면, 점수를 자동으로 세어 주는 웹 서비스**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-웹_서버-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-상태_모델-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-검출·자세-005CED?logo=onnx&logoColor=white)
![DINOv2](https://img.shields.io/badge/DINOv2-화면_이미지-7B61FF)

</div>

---

## ✨ 핵심 아이디어

> 셔틀콕이 어디 떨어졌는지 몰라도, **누가 서브하는지만 알면 점수를 계산할 수 있다.**

- 배드민턴은 **랠리포인트제**라서 랠리를 이긴 팀이 다음 서브를 넣어요.
- 그래서 "다음 서브 팀 = 직전 랠리 득점팀"이에요.
- 서브 직전에는 선수 4명이 멈춰서 **서브 대형**을 만들어요. 이 순간을 찾아 서브 팀을 정하면 점수가 나와요.

| 할 수 있는 것 | 설명 |
|---|---|
| 🎯 자동 점수 | 서브 장면 · 서브 팀 · 랠리 끝을 찾아 점수 흐름을 계산 |
| 📊 결과 화면 | 실시간 스코어보드, 점수 흐름 차트, 서브별 수정 |
| 🎬 점수 영상 | 스코어보드를 입힌 영상, 하이라이트 |
| 🙈 공개용 영상 | 고른 선수 말고는 얼굴 모자이크 |
| ✍️ 라벨 도구 | 정답(서브 · 랠리 끝 · 중단 구간)을 찍어 학습 데이터로 |

---

## 🔄 전체 흐름

```mermaid
flowchart TD
    A["📤 영상 업로드<br/>+ 경기 설정 (팀, 첫 서브, 최종 점수)"] --> B["📐 코트 찍기<br/>화면 ↔ 코트 좌표"]
    B --> C["🧍 선수 추적<br/>사람 검출 + 관절 17개 → 선수 4명"]

    C --> D["🔍 서브 후보 찾기 (규칙)<br/>4명이 멈추고 서브 자세"]
    C --> E1["🦴 (a) 관절 모델<br/>선수 위치 · 속도 · 관절"]
    V["🖼️ 화면 1초 3장"] --> DINO["👁️ DINOv2<br/>장면 → 숫자 384개"]
    DINO --> E2["🖼️ (b) 관절+이미지 모델"]
    C --> E2

    E1 --> AVG["⚖️ 두 모델 확률 평균<br/>대기 · 준비 · 서브 · 랠리"]
    E2 --> AVG

    D --> F["🏷️ 후보마다 값 붙이기<br/>서브 확률 · 서버 쪽 · 서브 칸 · 랠리 끝"]
    AVG --> F
    F --> G["🧮 점수 엔진<br/>랠리포인트 · 짝/홀 칸 · 코트 교대 · 최종 점수"]
    G --> H["📊 결과 화면 · 점수 영상"]

    style DINO fill:#7B61FF,color:#fff
    style AVG fill:#009688,color:#fff
    style G fill:#EE4C2C,color:#fff
```

---

## 🧠 AI 모델

| 단계 | 모델 | 하는 일 | 학습 | 파일 |
|---|---|---|---|---|
| 사람 검출 | YOLOv7 (ONNX) | 화면에서 사람 찾기 | 공개 모델 | `Models/Detector/detect.i1120x640.onnx` |
| 자세 추정 | AlphaPose FastPose (ONNX) | 관절 17개 찾기 | 공개 모델 | `Models/PoseEstimation/bpe.alphapose_resnet50_se.i192x256.db.v0.5.1.onnx` |
| 화면 특징 | **DINOv2 ViT-S/14** | 화면 한 장 → 숫자 384개로 요약 | 공개 모델 (학습 안 함) | 자동 다운로드 → `~/.cache/torch/hub/` |
| 상태 (a) | TCN | 관절로 대기 · 준비 · 서브 · 랠리 판단 | ✅ 정답 영상으로 학습 | `app/assets/state_model.pt` |
| 상태 (b) | TCN + 이미지 | 관절 + 화면 특징으로 같은 판단 | ✅ 정답 영상으로 학습 | `app/assets/state_img.pt` |
| 서브 판별기 | 로지스틱 회귀 | 서브 후보가 진짜 서브일 확률 | ✅ 정답 영상으로 학습 | `app/assets/serve_clf.json` |
| 서버 쪽 판단 | 단서 6개 + 가중치 | 가까운 쪽 / 먼 쪽 중 누가 서브했나 | ✅ 가중치만 학습 | `app/assets/serve_weights.json` |
| 점수 엔진 | 빔 서치 + 경기 규칙 | 서브 팀 · 점수 흐름 결정 | 규칙 (학습 안 함) | `app/analysis.py` |

### 👁️ DINOv2는 무슨 역할인가요?

DINOv2는 **화면을 읽는 "눈"** 이에요. 스스로 "서브 중이다"라고 판단하지는 않아요.

```
🖼️ 화면 한 장  →  👁️ DINOv2 (요약만)  →  [0.12, -0.53, 0.88, … 384개]  →  🧠 (b) 모델이 판단  →  "서브 중 80%"
```

- 관절 모델 (a)는 선수 4명의 **좌표만** 봐요. 라켓, 시선, 심판, 코트 밖 상황, 추적이 놓친 선수는 못 봐요.
- DINOv2는 **화면 전체**를 요약해서 그 빈자리를 채워 줘요.
- DINOv2는 수억 장의 사진으로 이미 학습된 공개 모델이라 **우리가 다시 학습하지 않아요.** 정답 영상 15개로 다시 학습하면 그 체육관들을 외워 버릴 위험이 커요.
- 체육관마다 배경이 달라서, 영상마다 특징의 평균을 빼고 써요.
- 비유하면 **DINOv2 = 받아 적는 기록원**, **(b) 모델 = 기록을 읽고 판단하는 심판**이에요.

> DINOv2: [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) · Apache 2.0 · 가중치 약 88MB (git 에는 넣지 않음)

---

## 📈 성능

정답을 직접 찍은 영상 15개 · 서브 529개. 영상 하나를 빼고 학습한 뒤 뺀 영상으로 채점했어요.

| 방식 | 최종 점수 입력 | 맞은 서브 | 놓친 서브 | 가짜 서브 | 서브 팀 맞음 |
|---|:---:|:---:|:---:|:---:|:---:|
| 관절 모델만 | ✅ | 517 | 12 | 11 | 509 |
| **관절 + 이미지 (운영)** | ✅ | 516 | 13 | 12 | 508 |
| 관절 모델만 | ❌ | 508 | 21 | 8 | 495 |
| **관절 + 이미지 (운영)** | ❌ | **515** | **14** | 10 | **505** |

- 💡 **최종 점수를 입력하면 가장 정확해요.** 점수가 안 맞는 흐름을 엔진이 걸러 내요.
- 화면 이미지를 더하면 최종 점수를 **모를 때** 특히 좋아져요.

---

## 🚀 실행

```bash
git clone https://github.com/jaemin1626/Badminton.git badminton && cd badminton
git checkout ui-movement-edit
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt

# 검출 · 자세 모델(ONNX)을 Models/Detector/ · Models/PoseEstimation/ 에 넣기 (git 에 없음)

# (권장) DINOv2 미리 받기 — 안 하면 첫 분석 때 자동으로 받아요
.venv/bin/python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', trust_repo=True)"

./run.sh 8000 0      # 포트 8000 · GPU 0  →  http://localhost:8000
```

- Windows · 외부 공개 · 집 PC 운영: [`docs/home_pc_setup.md`](docs/home_pc_setup.md)
- 화면 이미지 모델이 없거나 실패하면 관절 모델만으로 분석해요 (예전과 같은 결과).

---

## 🔁 다시 학습하기

정답 영상이 늘어나면 명령 하나로 다시 학습 · 평가 · 비교해요.

```bash
.venv/bin/python tools/retrain_all.py                # 학습 + 채점 + 기준과 비교 → 통과 / 보류
.venv/bin/python tools/retrain_all.py --adopt <폴더>  # 통과한 후보만 운영 모델로 교체 (자동 백업)

# 화면 이미지 모델
.venv/bin/python tools/scene_embed.py --vids <영상1>,<영상2>   # 화면 특징 뽑기
.venv/bin/python tools/state_img_train.py --out <폴더>         # (b) 모델 + 서브 판별기 후보
```

> ⚠️ 지금 `retrain_all.py`는 관절 모델 (a)와 서브 판별기만 다시 학습해요. (b) 모델까지 한 번에 묶는 작업은 아직 남아 있어서, 그 전까지는 `--adopt` 대신 `state_img_train.py` 결과를 함께 확인한 뒤 교체해 주세요.

---

## 📁 폴더 구조

```
badminton/
├── app/
│   ├── main.py          # 웹 서버 (FastAPI) · 분석 작업
│   ├── analysis.py      # 추적 · 서브 후보 · 점수 엔진
│   ├── state_net.py     # 상태 모델 (a)(b) · 서브 판별기
│   ├── scene.py         # 화면 특징 (DINOv2)
│   ├── assets/          # 학습한 모델 파일
│   └── static/          # 화면 (HTML · CSS · JS)
├── tools/               # 학습 · 평가 · 실험 도구
├── docs/                # 운영 · 설치 문서
├── Models/              # 검출 · 자세 ONNX (git 에 없음)
└── data/                # 영상 · 추적 결과 · 정답 라벨 (git 에 없음)
```

---

## 📚 문서

| 문서 | 내용 |
|---|---|
| [`HANDOFF.md`](HANDOFF.md) | 인수인계 · 구현 상세 |
| [`docs/home_pc_setup.md`](docs/home_pc_setup.md) | 집 PC 설치 · 외부 공개 |
| [`docs/service_design.md`](docs/service_design.md) | 서비스 운영 설계 |
