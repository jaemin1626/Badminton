# 프로젝트 지식 (데이터셋 · 알고리즘) — 모든 에이전트가 COMMON.md 다음에 읽을 것

> 기준일 2026-11-20. 코드·파일에서 직접 확인한 내용이다. 바뀌면 바꾼 에이전트가 이 문서도 고친다(팀장 확인).
> 더 오래된 상세 설명: `HANDOFF.md` (11-04 작성 — 상태 모델·판별기·중단 구간 등 이후 내용은 없음).

---

## 1. 한 줄 요약
복식 경기 영상 → 선수 4명 위치·자세 추적 → **"4명이 멈춰 서브 대형을 만든 순간"** 을 서브 후보로 → 누가 서브했는지 판단 →
**랠리포인트제라 서브한 팀 = 직전 랠리 득점 팀** 이라는 규칙으로 점수 계산. **셔틀은 쓰지 않는다** (설계 원칙 2).

---

## 2. 데이터셋

### 2.1 경기 영상 + 사람 정답 라벨 (평가에 쓰는 유일한 데이터)
- 위치: 영상 `data/videos/<이름>.mp4` (원본) · 작업 폴더 `data/videos/<이름>/` · 정답 `data/labels/<이름>.json` (= `data/videos/<이름>/lab/truth.json` 과 같아야 함)
- 카메라: 엔드라인 뒤·대각선 **고정** 카메라, 1080p 30fps, 영상 하나 = **한 게임(단판)**, 약 8분.
- 12개 영상, 서브 **418개**, 랠리 끝 라벨 384개, 중단 구간 **21개** (shuttle 9 · protest 5 · rest 4 · let 3)

| 영상 | 서브 | 최종 | 중단 | 추적 | 비고 |
|---|---|---|---|---|---|
| 20161110_match5 | 31 | 21:10 | 2 | O | 2016 · 화질 낮음 (칸 판정 잘 틀림) |
| 20261108_match1 | 34 | 13:21 | 2 | O | |
| 20261108_match2 | 38 | 21:17 | 2 | O | |
| 20261108_match3 | 33 | 21:12 | 1 | O | |
| 20261108_match4 | 35 | 21:14 | 0 | O | 3:45~4:01 카메라 앞 행인 → 위치 약 6 m 점프 |
| 20261114_match7 | 33 | 12:21 | 2 | O | |
| 20261114_match8 | 34 | 21:13 | 1 | O | |
| 20261114_match9 | 36 | 21:15 | 2 | O | |
| 20261114_match10 | 31 | 10:21 | 2 | **X** | 코트·선수 지정 필요 |
| 20261114_match11 | 35 | 14:21 | 4 | **X** | 〃 |
| 20261114_match12 | 37 | 16:21 | 2 | **X** | 〃 |
| match | 41 | 25:16 | 1 | O | 25점 경기 (`match.bak-…json` 은 팀 바꾸기 전 백업) |

**라벨 형식** (`data/labels/<이름>.json`)
```json
{"marks": [{"t": 31.93, "server": "A", "end": 38.6}, ...],   // t=서브 순간(초), server=서브 넣은 팀, end=그 랠리 끝
 "final": {"A": 14, "B": 21}, "finalized": true, "finalized_at": ..., "video_name": ..., "saved": ...,
 "stops": [{"t0": 99.4, "t1": 105.06, "kind": "protest"}]}  // shuttle 콕 교체 · protest 항의 · let 콕 넘어옴 · rest 휴식
```
- **팀 A = 영상 시작 때 먼 쪽(위) 코트**, B = 가까운 쪽. 코트 교대 뒤에도 팀 이름 기준.
- 점수 계산: j번째 서브 때 점수 = 2~j번째 서브의 `server` 개수(첫 서브는 0:0). 마지막 랠리 득점 = `final` − 마지막 서브까지 점수.
- `let`(콕 넘어옴) 은 다시 서브 → **점수 없음** 처리를 판정·정답 계산 모두에 넣는 중 (점수 엔진 과제, match5 9:16.9 사용자 확인 대기).

**영상 작업 폴더 파일** (`data/videos/<이름>/`)
| 파일 | 뜻 |
|---|---|
| `source.mp4` | 원본 링크 — **수정 금지** |
| `meta.json` | fps · 프레임 수 · 해상도 · 코덱 · 작업 id |
| `match.json` | 운영 설정: 코트 · 팀/선수 박스 · 경기 규칙 · 첫 서브 · `server_judge` |
| `tracks.npz`, `players.csv` | 운영 추적 결과 (슬롯 far0 far1 near0 near1, `occ` 가려짐) |
| `camera.json` | 카메라 움직임 구간별 코트 호모그래피 (`app/camera.py`) |
| `serves_raw.json` → `result.json`, `events.csv` | 서브 후보 → 점수 계산 결과 |
| `suggest.json` | 라벨 제안 (라벨 도구가 읽음) |
| `lab/config.json`, `lab/tracks.npz`, `lab/tracks_meta.json`, `lab/detections.npz`, `lab/looks.json` | 실험(라벨) 쪽 설정·추적. 학습·평가는 주로 `lab/tracks.npz` |
| `lab/truth.json` | 정답 (`data/labels` 와 동일 내용) |
| `*.bak-YYYYMMDD-HHMMSS.json` | 백업 |

- `data/configs/<이름>.json` — 코트·선수 설정 (같은 이름 영상 다시 올릴 때 재사용)
- `data/results/<이름>/<시각>.json` — 실행 기록(판정 서브 · 기준값 · 정답 대비 채점)
- `data/video_train_cache.pkl` — 학습·평가 캐시 (라벨 파일이 바뀌면 자동 재생성)

### 2.2 AI-Hub 배드민턴 이미지 (부품 모델용 · 평가 금지)
- 원천 `data/images/datasets/TS_*` (19 GB, 8폴더: 실업·대학·주니어 × 남복·여복·혼복) · 라벨 `data/images/labels/TL_*` — **수정 금지**
- 변환본 `data/images/converted/` (`tools/aihub_convert.py`)
  - `ann/<폴더>/<id>.json` 장마다 코트 꼭짓점 · 호모그래피 · 사람 박스 · COCO 관절 · 코트 위치
  - `index.jsonl` 53,231장 (경기 종류 · 카메라 R1~8 · 시점 diag/end/side · 동작 코드 · 서브 여부 · 묶음)
  - 묶음(clip) = 같은 랠리·동작의 3~4장. 동작 `SRV-*` = 서브.
  - `serve.jsonl` 서브 묶음 서버 라벨 3,208줄 (사람 + `from_pseudo/bulk` 로 한꺼번에 받은 의사 라벨 포함 — `source` 구분 주의)
  - `serve_pseudo.jsonl` 의사 라벨 2,301 · `serve.before_bulk.jsonl` 일괄 수락 전 백업
- 쓰임: 서버 고르기 모델(`server_chooser.json`) 학습. 영상 평가에는 쓰지 않는다.

### 2.3 모델 파일
| 파일 | 내용 | 학습 영상·데이터 | 만든 때 |
|---|---|---|---|
| `Models/Detector/detect.pt` → `detect.i1120x640.onnx` | YOLOv7 7클래스 (0 person, 2 head …). `detect_prune.*` 경량판 | (외부 학습) | |
| `Models/PoseEstimation/bpe.alphapose_resnet50_se…onnx` | AlphaPose FastPose, COCO 17관절 | (외부) | |
| `app/assets/state_model.pt` | 경기 상태 TCN 묶음 (k=4, ±1.2초, 입력 60) | 추적 있는 9개 영상 | 11-16 |
| `app/assets/serve_clf.json` | 서브 후보 진짜/가짜 판별기 (특징 13개, 로지스틱) | 9개 영상, 후보 402 (가짜 93), 영상 빼고 AUC 0.971 | 11-16 |
| `app/assets/serve_weights.json` | 서브 쪽(near/far) 알고리즘 가중치 | 7개 영상 (match8·9 제외), 서브 240 | 11-15 |
| `app/assets/server_chooser.json` | 4명 중 서버 고르기 (조건부 로짓, 특징 31) | AI-Hub 1,826 묶음 | 11-10 |
- 11-18 이후 라벨 재저장분과 중단 구간 21개, match10~12 는 **아직 어느 모델에도 안 들어감**.

---

## 3. 알고리즘 (실행 순서)

```
영상 ─▶ ① 검출·자세 ─▶ ② 추적 ─▶ ③ 서브 후보(규칙) ─▶ ④ 상태 모델·판별기 p_serve
                                         │                         │
                                         └─▶ ⑤ 서브 쪽 p_near ──────┴─▶ ⑥ 점수 빔 서치 ─▶ result.json
```

### ① 검출·자세 (`app/vision.py`)
- YOLOv7 ONNX 1120×640, conf 0.30, 사람 NMS IoU **0.65** (서브 때 앞뒤로 겹친 팀원 보존). AlphaPose 192×256 top-down.
- onnxruntime-gpu, 전처리는 ONNX 앞에 붙여 GPU 에서. GPU 번호 `BADMINTON_GPU`.

### ② 코트·추적 (`app/court.py`, `app/camera.py`, `app/court_auto.py`, `analysis.track`)
- 코트 좌표(m): 6.10 × 13.40, 네트 y = 6.70, (0,0) = 화면 위-왼쪽(먼 쪽). 사용자가 점·라인으로 호모그래피 지정(자동 1차 찾기 있음).
- 카메라가 밀리면 `camera.py` 가 구간별로 코트 다시 맞춤 (위상 상관 + 바닥 SIFT/RANSAC).
- 15 fps 샘플. 슬롯 `far0 far1 near0 near1`, 쪽별 헝가리안 매칭, 기준 프레임에서 앞·뒤로.
- 후보 조건: 발이 코트 안(사이드 0.5 m · 엔드 1 m 여유), 화면 가장자리 잘림 제외, 이동 ≤ 7 m/s·dt + 0.8 m (최대 4 m), 심판 자리 1 m 안 제외.
- **가려짐(occ)**: 못 찾은 선수의 마지막 박스가 다른 박스에 30% 이상 덮이면 최대 3초 위치 유지.
- 팀은 위치(far/near)로 추적, **위치→팀 매핑은 점수 단계에서** (코트 교대: 21점 11점, 25점 13점, 옷 색으로 교대 자동 확인 `detect_switch`).
- 알려진 문제: 카메라 앞 행인 → 위치 점프 (필터 설계는 비전·추적 과제).

### ③ 서브 후보 — 규칙 (`analysis.find_serves`, 기준값은 `analysis.Params`)
1. **정지**: 위치를 아는 선수 모두 < 0.55 m/s, 양쪽에 1명 이상, 0.3초 이상 (`still_speed`, `still_min`).
2. **대형**: 양쪽 앞사람이 서비스 코트 안(앞 0.7 m · 뒤 0.4 m 여유). 앞사람이 애매(네트 거리 차 < 0.5 m)하면 반대쪽 앞사람과 대각선인 사람. 대각선 강제는 꺼짐.
3. **랠리**: 정지 끝 2.5초 안에 1.6 m/s 이상 움직임. 없으면 '랠리 없는 서브 시도'(`no_rally`)로 남기고 8초 안 재시도는 묶음.
4. 서브 시각 = 정지 끝 − 1.4초 (`serve_lag`).
5. 서브 사이가 15초 넘게 비면 1명 흔들림 허용으로 다시 찾아 **예비 서브**(`rescued`).
6. 서브 쪽 단서 → `p_near`: 센터라인 붙음 `w_xc` · 팀원이 바로 뒤 일직선 `w_pdx` · 네트 거리 `w_dnet` · 대형 `w_form` · 자세 `w_pose` · 손목 먼저 `w_onset` (값은 `serve_weights.json`).
7. `view` = 서브 때 보인 선수 정도 (4명 1.0 / 가려짐 0.8 / 1명 모름 0.6 / 앞 2명만 0.35) → `p_near` 를 0.5 쪽으로 줄임.
- 디버그: `find_serves(..., debug={})` 가 정지 구간별 탈락 단계(A 정지 · B 대형 · C 랠리)와 이유를 채움.

### ④ 경기 상태 모델 + 서브 판별기 (`app/state_net.py`)
- 입력: 선수 4명 위치·속도·관절 시계열 (프레임 특징 60). 좌우 뒤집기 증강.
- TCN(팽창 1~32, 앞뒤 약 ±4초) → 프레임마다 **대기 · 준비 · 서브 · 랠리** 4상태. 시드 여러 개 평균.
- Viterbi 로 '대기→준비→서브→랠리→대기' 순서만 허용 → 서브 시각과 **랠리 끝(rally_end)**.
- 판별기(`serve_clf.json`): 후보마다 13특징(상태 확률·앞뒤 랠리·정지 길이·view·팀 확신·예비·no_rally·앞뒤 간격) → **p_serve**.
- 학습: `tools/state_model.py`(실험·영상 빼고 검증) → `tools/state_train.py`(운영 저장), 판별기 `tools/serve_clf.py`(상태 확률은 **그 영상을 뺀 모델의 것**으로 학습).
- 다음 과제: '중단' 상태 추가 (4 → 5상태, `stops` 라벨 사용).

### ⑤ 서브 팀 판단 (`analysis`, `app/server_model.py`)
- `match.server_judge`: `algorithm`(기본, ③-6 의 p_near) / `model`(server_chooser) / `both`(같으면 강하게, 다르면 0.5 쪽으로).
- 서버·리시버 역할: 같은 쪽 두 사람이 다른 칸이면 `ROLE_W` 로지스틱(네트·센터라인 거리)으로 누가 역할인지 (`_role_pick`, 혼복 대응).
- 칸 판정 정확도(정답 9개 영상): 리시버 90.8%, 서버 87.1%, 둘 일치 시 97.5%.

### ⑥ 점수 계산 (`analysis.score_events`)
- 상태 `Match`(점수·서버·위치→팀), 서브 후보마다 "A 서브 / B 서브 / 가짜로 빼기" 가설 → **빔 서치(폭 64)**, 같은 상태는 `_state_key` 로 합침.
- log 점수 항목 (상수는 `analysis.py` 1166~1186행 근처):

| 상수 | 값 | 뜻 |
|---|---|---|
| `PARITY_PENALTY` | 2.2 | 서브 칸이 점수 짝/홀(짝수 = 오른쪽)과 다름 |
| `BOX_PX` · `SRV_BOX_W` · `ODD_REL` | 12 · 0.3 · 0.3 | 칸 판정 믿음(위치 오차 px) · 서버 칸 비중 · 이상한 박스 배율 |
| `SAME_BOX_PEN` | 2.0 | 같은 팀 연속 서브인데 두 번 다 같은 칸 (확실한 칸 판정 `_sure_box` 일 때) |
| `PS_W` · `PS_MIN` | 1.5 · 0.02 | p_serve 무게: 쓰면 PS_W·log p, 빼면 PS_W·log(1−p) |
| `SKIP_COST` | 4.0 | 최종 점수 맞추려 후보 하나 빼기 |
| `RESCUE_SKIP` · `NO_RALLY_SKIP` · `NO_RALLY_USE` | 0.3 · 0.3 · 2.0 | 예비 서브 · 랠리 없는 시도 처리 |
| `START_TOL` | 3.0 s | 사용자가 넣은 첫 서브 시각과 같은 서브로 보는 범위 |
- 규칙 `RULES`: 21점(20:20 듀스, 최대 30, 11점 교대) · 25점(듀스 없음, 13점 교대) · 자유. **경기는 늘 단판.**
- 최종 점수(`final`)가 있으면 그에 맞는 흐름만, 맞는 흐름이 없으면 최종 점수 없이 계산해 알림.
- 신뢰도 = 빔 중 같은 선택 비율 (< 0.75 → '서버 판단 불확실'). 점수는 **랠리 끝(rally_end)** 에 오름.
- 운영 수동 수정(`PATCH /api/videos/{id}/events`): override · remove · keep/keep_out(나머지 고정) 후 재계산.

---

## 4. 평가

- 짝짓기: `app/lab.py evaluate` — 판정 시각 기준 정답이 −1.5 ~ +2.5초 안이면 1:1 매칭 → 맞음 / 놓침 / 가짜. 학습 도구들은 3초 안 1:1.
- **기준선 (정답 9개 영상, 추적 있는 것)**: 최종 점수 포함 **308 / 5 / 6**, 미포함 **300 / 2 / 8** (맞음 / 놓침 / 가짜).
- 서브 쪽·점수 확인: `tools/video_train.py`(영상 빼고 검증, 저장 없이 실행하면 검증만), `tools/video_server_test.py`.
- 합성 점검: `tools/sim_serves.py` (가상 경기, 평가 점수로 쓰지 않음 — 회귀 확인용).
- ⚠ 9개 영상 전체를 한 번에 채점해 위 기준선 숫자를 내는 스크립트는 `tools/` 에 **없다** (11-20 확인). 평가·검증은 첫 작업으로 이 스크립트를 `tools/` 에 만들고 기준선을 다시 재현해 보고한다.
- 대부분 모델이 같은 9개 영상으로 학습됨 → 그 영상 평가는 낙관적. 영상 빼고 검증 결과를 함께 적는다. match10~12 는 학습에 안 쓴 영상이라 첫 독립 평가 데이터.

---

## 5. 앱 · 도구 지도
| 경로 | 무엇 |
|---|---|
| `app/main.py` | FastAPI 라우트, 작업(Job), 운영 분석 흐름 (GPU 작업 한 번에 하나 `GPU_POOL`) |
| `app/analysis.py` | 추적 · 서브 후보 · 점수 계산 (핵심, 1.5k 행) |
| `app/lab.py` | 라벨/실험 API, `evaluate`, `STOP_KINDS`, 정답 저장 `lab_put_truth` |
| `app/state_net.py` · `app/server_model.py` | 상태 모델·판별기 추론 · 서버 고르기 모델 |
| `app/render.py` · `app/privacy.py` | 스코어보드 영상 · 공개용 머리 모자이크 |
| `app/imglabel.py` | AI-Hub 이미지 서브 라벨 페이지 |
| `app/static/label/video.*` | 영상 정답 라벨 도구 (`/label/video`, 키 A/B 서브 · E 랠리 끝 · C/P/L/R 중단 · Z 되돌리기) |
| `tools/` | 학습·변환·시험 도구 (위 각 절 참고), `export_detector.py` .pt→ONNX |
- 서버: `./run.sh 8000 0` (포트, GPU). 재시작은 팀장만.
