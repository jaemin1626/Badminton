# 집 PC(RTX 3080)로 Smash Score 돌려 보기 · 외부 공개 준비

> 작성 2026-12-02. 순서대로 따라 하면 된다. **0 → 1 → 2 → 3(측정)** 까지가 오늘 목표, 4(외부 공개)는 측정이 괜찮으면.

---

## 0. 출발 전 (회사 서버에서)

- [ ] **코드 올리기**: 집에서 받으려면 커밋 + push 필요 (push 는 직접)
  ```bash
  git push origin ui-movement-edit      # 또는 main 에 합친 뒤 git push
  ```
- [ ] **모델 파일 챙기기** (git 에 없음, 약 310MB) — USB · 클라우드 드라이브 등으로
  - `Models/Detector/detect.i1120x640.onnx` (146MB)
  - `Models/PoseEstimation/bpe.alphapose_resnet50_se.i192x256.db.v0.5.1.onnx` (162MB)
  - (선택) `Models/Detector/detect_prune.i1120x640.onnx` (37MB, 가벼운 검출 모델 실험용)
  - `app/assets/*` (상태 모델 · 판별기 등)은 git 에 들어 있어서 따로 안 챙겨도 됨
  - 화면 이미지 모델 DINOv2(약 90MB)도 안 챙겨도 됨 — 집 PC 에서 처음 쓸 때 인터넷으로 자동 다운로드 (아래 2-1 에서 미리 받기)
- [ ] **시험용 경기 영상 1~2개** (예: `data/videos/20261120_match14.mp4` 원본). `data/` 는 git 에 없음

## 1. 집 PC 준비

| 항목 | 내용 |
|---|---|
| NVIDIA 드라이버 | **580 이상** 권장 (지금 설치된 onnxruntime-gpu 가 CUDA 13 · cuDNN 9 용. 회사 서버 드라이버 580.126). CUDA Toolkit 을 따로 설치할 필요는 없음 (pip 가 CUDA 라이브러리를 같이 설치) |
| Python | **3.12** |
| git | 코드 받기용 |
| 디스크 | 경기당 수 GB (원본 + 미리보기 + 점수 영상 + 공개용). 여유 50GB 이상 권장 |

`nvidia-smi` 를 쳐서 GPU 이름 · 드라이버 버전이 나오는지 먼저 확인.

## 2. 설치

### Linux
```bash
git clone https://github.com/jaemin1626/Badminton.git badminton && cd badminton
git checkout ui-movement-edit          # push 한 브랜치
# 챙겨 온 모델을 Models/Detector/ · Models/PoseEstimation/ 에 넣기
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
./run.sh 8000 0                        # 포트 8000 · GPU 0  → 브라우저에서 http://localhost:8000
```

### Windows (PowerShell)
```powershell
git clone https://github.com/jaemin1626/Badminton.git badminton; cd badminton
git checkout ui-movement-edit
py -3.12 -m venv .venv; .venv\Scripts\pip install -r requirements.txt
$env:BADMINTON_GPU="0"; .venv\Scripts\uvicorn app.main:app --host 0.0.0.0 --port 8000
```
- 위 명령은 Windows 네이티브 Python 환경에서 실행하며, CUDA 지원 PyTorch와 NVIDIA 드라이버가 준비되지 않으면 일부 추론이 CPU로 실행된다.
- Windows에서 WSL GPU 추론을 쓰려면 Ubuntu-24.04 WSL에 CUDA 지원 `.venv`를 준비한 뒤 프로젝트 루트에서 `.\run-wsl-gpu.ps1`을 실행한다. WSL의 `~/Badminton/.venv`를 사용하고 GPU를 확인할 수 없으면 시작을 거부한다.
- `run.sh` 는 bash 용이라 Windows에서는 그대로 실행하지 않는다.

### 2-1. 화면 이미지 모델(DINOv2) 미리 받기 (권장)
분석 때 상태 모델이 화면 이미지도 본다 (`app/scene.py`, `app/assets/state_img.pt`). 이때 쓰는 DINOv2 ViT-S/14
(Apache 2.0, 가중치 약 88MB + 코드 약 5MB)는 git 에 넣지 않고 처음 쓸 때 torch.hub 가 GitHub 에서 받아
`~/.cache/torch/hub` (Windows: `C:\Users\<이름>\.cache\torch\hub`) 에 저장한다. 첫 분석이 느려지지 않게 미리 받아 두기:
```bash
# Linux
.venv/bin/python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', trust_repo=True); print('DINOv2 준비됨')"
```
```powershell
# Windows
.venv\Scripts\python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', trust_repo=True); print('DINOv2 준비됨')"
```
- 한 번 받으면 다음부터는 인터넷 없이 돈다.
- 받기에 실패해도 분석은 멈추지 않는다 — 이미지 없이 관절 모델만으로 점수를 낸다 (서버 로그에 오류가 남음).
- 영상마다 화면 특징을 `data/videos/<영상>/scene.npz` 에 저장해 두므로, 같은 영상을 다시 분석할 때는 다시 뽑지 않는다.

### 동작 확인
- `http://localhost:8000/api/health` → `"detector": true, "pose": true`, providers 에 `CUDAExecutionProvider` 가 있어야 GPU 로 도는 것
- CPU 로만 돌면: 드라이버 버전(580+) 확인 → 그래도 안 되면 오류 메시지 가져오기

## 3. GPU 성능 측정 (가장 먼저 할 것)

```bash
.venv/bin/python tools/gpu_bench.py 경기영상.mp4            # 앞 60초 측정
.venv/bin/python tools/gpu_bench.py 경기영상.mp4 --sec 120  # 더 길게
# Windows: .venv\Scripts\python tools\gpu_bench.py 경기영상.mp4
```
결과는 화면 + `gpu_bench_결과.json`.

**비교 기준 (회사 서버 A100, 2026-12-02 측정 · 1080p 30fps 영상)**

| 항목 | A100 | 집 3080 (채울 것) |
|---|---|---|
| 장면당 읽기 / 검출 / 자세 | 2.3 / 8.7 / 7.0 ms | |
| 장면당 합계 | 18.0 ms | |
| 최대 GPU 메모리 | **약 8.1 GB** | |
| 15분 경기 분석 예상 | 약 5분 | |

**읽는 법**
- 3080 예상: 15분 경기 **약 8~12분** (어림). 이 정도면 운영 가능
- **GPU 메모리**: A100 에서 8.1GB 가 잡혔다 (onnxruntime 이 메모리를 넉넉히 잡아 두는 탓도 있음). 3080 10GB 에 들어가지만 빠듯하다.
  게임 · 다른 GPU 프로그램을 같이 켜면 메모리 부족이 날 수 있음 → 그럴 땐 알려 주면 줄이는 설정을 넣는다
  (onnxruntime 메모리 증가 방식 · 상한 설정, 자세 추정 묶음 크기 32 → 16)
- "영상 읽기(CPU)가 GPU 보다 느려요" 가 뜨면 CPU 가 병목 → GPU 를 바꿔도 안 빨라짐 (하드웨어 디코딩 검토)
- 더 빠르게 하는 방법 (정확도 비교 필요): FP16 · TensorRT, 가벼운 검출 모델(`detect_prune`)

## 4. 외부에 열기

> ⚠ **영상 때문에 '도메인 값만'으로는 부족할 수 있다** (2026-12-02 확인)
> - Cloudflare 무료·Pro·Business 요금제는 Tunnel 트래픽도 **영상 전송 정책**을 따른다. 영상은 Stream · R2 같은 유료 서비스로 보내야 하고,
>   아니면서 영상 · 큰 파일을 많이 보내면 Cloudflare 가 제한할 수 있다 → https://developers.cloudflare.com/fundamentals/reference/policies-compliances/delivering-videos-with-cloudflare/
> - 업로드 한 번 **100MB 제한**이 있다는 설명도 있다 (공식 문서로는 미확인). 경기 영상은 1~3GB → 그대로는 업로드 실패 가능
>
> | 방법 | 영상 위치 | 비용(어림) | 비고 |
> |---|---|---|---|
> | A. 공유기 포트 열기 + 도메인 (Cloudflare 프록시 안 거침) | 집 PC | 도메인만 | 제한 없음 · 집 IP 노출 · 보안 직접 · 가정용 회선 약관 확인 |
> | B. Tunnel(웹) + Cloudflare R2(영상) | R2 | 저장 1GB당 월 약 0.015달러 · 내려받기 무료 · 10GB 무료 | 정석. 업로드·재생 경로를 R2 로 바꾸는 개발 필요 |
> | C. 구글 · AWS 저장소 | 클라우드 | 저장 + 내려받기 1GB당 약 0.1달러↑ | 영상 많이 보면 비쌈 · 비추천 |
>
> **혼자 · 소수 시험은 A 또는 4-1(임시 주소, 작은 영상만)**, 제대로 열 때는 **B**. 금액은 바뀔 수 있으니 결제 전 공식 요금표 확인.

### Cloudflare Tunnel

> ⚠ **지금 앱은 로그인이 없다.** 주소를 아는 사람은 누구나 모든 영상을 보고 지울 수 있다.
> 회원 기능을 만들기 전에는 **아래 4-1(임시 주소)로 혼자 시험만** 하거나, **4-3 Cloudflare Access 로 접근을 막고** 열 것.

### 4-1. 도메인 없이 바로 시험 (무료 · 계정 없이)
```bash
cloudflared tunnel --url http://localhost:8000
```
→ `https://무작위.trycloudflare.com` 주소가 나온다. 휴대폰 LTE 로 접속해 보면 외부 접속 확인 끝.
껐다 켜면 주소가 바뀐다. **이 주소는 남에게 공유하지 말 것** (로그인 없음).
- cloudflared 설치: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/ (Windows · Linux 설치 파일)

### 4-2. 내 도메인으로 고정 주소 (도메인 비용만 · 연 1~3만 원)
1. 도메인 구매 (Cloudflare Registrar, 가비아 등). 다른 곳에서 샀으면 네임서버를 Cloudflare 로 바꾸기
2. ```bash
   cloudflared tunnel login                          # 브라우저로 Cloudflare 로그인
   cloudflared tunnel create smash                   # 터널 만들기
   cloudflared tunnel route dns smash score.내도메인.com
   ```
3. 설정 파일 `~/.cloudflared/config.yml` (Windows: `%USERPROFILE%\.cloudflared\config.yml`)
   ```yaml
   tunnel: smash
   credentials-file: <create 때 안내된 json 경로>
   ingress:
     - hostname: score.내도메인.com
       service: http://localhost:8000
     - service: http_status:404
   ```
4. `cloudflared tunnel run smash` → `https://score.내도메인.com` 으로 접속
5. 부팅 때 자동 실행: `cloudflared service install` (Linux · Windows 둘 다)

### 4-3. 회원 기능 전 임시 보호: Cloudflare Access (무료 50명까지)
- Cloudflare Zero Trust → Access → Application 추가 → `score.내도메인.com` 에 **허용할 이메일 목록**
- 접속하면 이메일로 받은 코드를 넣어야 들어올 수 있음 → 코드 수정 없이 아는 사람만 접속
- 동호회 몇 명 베타는 이것만으로도 시작 가능

## 5. 껐다 켰다 운영

| 상황 | 결과 |
|---|---|
| PC 꺼짐 | 사이트 접속 불가 (Cloudflare 오류 화면 — 운영 시간 안내 페이지로 바꿀 수 있음). 도메인 · 데이터 · 회원은 그대로 |
| 분석 · 모자이크 **도중** 끄기 | 그 작업과 **기다리던 작업 목록이 사라짐** (지금은 대기열이 메모리에만 있음). 결과 파일은 남음 → 다시 돌려야 함 |
| 업로드 도중 끄기 | 그 업로드 실패 |

- 자동 시작: 앱 서버 + cloudflared 를 부팅 때 켜지게 (Linux: systemd 서비스 / Windows: 작업 스케줄러 "로그온할 때")
- 끄기 전: 처리 중인 작업이 없는지 확인

## 6. 남은 개발 (집 PC 운영 전에 만들면 좋은 것)

> 영상 보관 정책(완료 시 원본 삭제 · 결과 7일 · 방치 14일 자동 완료)과 회원 설계는 [service_design.md](service_design.md)

1. **대기열 저장** — 재시작해도 기다리던 작업 · 끊긴 작업을 이어서 (껐다 켰다 운영이면 사실상 필수)
2. **회원 기능 1단계** — 카카오(+구글) 로그인, 초대 코드, 내 영상만 보기, 영상 ID 무작위, 모든 API 권한 확인, 관리자 화면
   - 저장: SQLite (회원 · 영상 소유 · 공개 범위 · 보관 기간)
   - 정할 것: 대상(초대제 / 누구나), 로그인 방식(카카오+구글 / 카카오만), 원본 보관 기간
3. **대기열 화면** — 몇 번째인지 · 예상 시간 · 취소
4. 여러 영상 처리용 **일괄 검수 화면** (자동 코트·선수 지정 → 확인만 연달아 → 자동으로 대기열에)
5. 개인정보: 처리방침 · 영상 보관/삭제 기준 · 학습 데이터 활용 별도 동의

## 참고: 작업별로 쓰는 자원

| 작업 | 자원 |
|---|---|
| AI 분석(검출 · 자세 · 추적), 공개용 모자이크 | **GPU** (한 번에 하나씩 줄 서서) |
| 화면 이미지 특징 (DINOv2, 1초 3장) | **GPU** (없으면 CPU, 느림). 회사 A100 기준 영상 10분당 30초~1분 |
| 서브 판정 · 상태 모델 · 점수 계산 · 움직임 분석 | CPU |
| 점수 영상 · 하이라이트 영상 인코딩 | CPU (동시에 2개) |
| 경기 리포트 카드 · 유튜브 챕터 | 사용자 브라우저 |
