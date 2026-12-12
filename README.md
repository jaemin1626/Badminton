# Smash Score

배드민턴 복식 경기 영상을 올리면 점수를 자동으로 세어 주는 웹 서비스.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)

## 원리

배드민턴은 랠리포인트제라서 **랠리를 이긴 팀이 다음 서브를 넣는다.**
그래서 셔틀콕을 추적하지 않아도, 매 랠리의 서브 팀만 찾으면 점수를 계산할 수 있다.

## 처리 흐름

```mermaid
flowchart LR
    A[영상 업로드] --> B[선수 추적]
    B --> C[서브 후보]
    B --> D[상태 판단]
    C --> E[점수 엔진]
    D --> E
    E --> F[결과 화면]
```

| 단계 | 내용 |
|---|---|
| 선수 추적 | 사람 검출, 관절, 선수 4명 |
| 서브 후보 | 4명이 멈춘 서브 자세 |
| 상태 판단 | 대기 · 준비 · 서브 · 랠리 확률 |
| 점수 엔진 | 서브 팀 결정, 짝/홀 칸 · 코트 교대 규칙 |

## 모델

| 모델 | 역할 |
|---|---|
| YOLOv7 | 사람 검출 |
| AlphaPose | 관절 추정 |
| DINOv2 ViT-S/14 | 화면 이미지 요약 (학습 안 함) |
| 상태 모델 (a) | 관절로 상태 판단 |
| 상태 모델 (b) | 관절 + 화면 이미지로 상태 판단 |
| 서브 판별기 | 서브 후보가 진짜일 확률 |

- 상태 판단은 (a)와 (b)의 확률을 반씩 평균한다.
- DINOv2는 화면을 숫자 384개로 요약하는 역할만 한다. 판단은 정답 영상으로 학습한 (b)가 한다.

모델 파일 위치

```
Models/Detector/           YOLOv7 (git 제외)
Models/PoseEstimation/     AlphaPose (git 제외)
app/assets/state_model.pt  상태 모델 (a)
app/assets/state_img.pt    상태 모델 (b)
app/assets/serve_clf.json  서브 판별기
~/.cache/torch/hub/        DINOv2 (첫 실행 때 자동 다운로드)
```

## 성능

정답 영상 15개 · 서브 529개, 영상 하나씩 빼고 학습해 채점.

| 최종 점수 | 맞음 | 놓침 | 가짜 | 서브 팀 |
|:---:|:---:|:---:|:---:|:---:|
| 있음 | 516 | 13 | 12 | 508 |
| 없음 | 515 | 14 | 10 | 505 |

## 실행

```bash
git clone https://github.com/jaemin1626/Badminton.git badminton && cd badminton
git checkout ui-movement-edit
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
./run.sh 8000 0        # http://localhost:8000
```

검출 · 관절 모델(ONNX)은 git에 없어서 `Models/` 아래에 따로 넣어야 한다.
Windows · 집 PC 설치는 [`docs/home_pc_setup.md`](docs/home_pc_setup.md) 참고.

## 다시 학습

```bash
.venv/bin/python tools/retrain_all.py                 # 학습 · 채점 · 기준 비교
.venv/bin/python tools/state_img_train.py --out <폴더>  # 상태 모델 (b)
```

## 문서

- [`HANDOFF.md`](HANDOFF.md) — 구현 상세
- [`docs/home_pc_setup.md`](docs/home_pc_setup.md) — 설치 · 외부 공개
- [`docs/service_design.md`](docs/service_design.md) — 서비스 운영 설계
