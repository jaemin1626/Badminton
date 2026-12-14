<div align="center">

# 🏸 Smash Score

### 영상만 올리면, 점수는 저절로.

배드민턴 복식 경기 영상을 올리면 AI가 서브를 찾아 점수를 세고,<br>
점수판이 들어간 영상과 경기 리포트까지 만들어 줍니다.

<img src="docs/images/demo.gif" width="760" alt="점수판이 합성된 경기 영상 — 랠리가 끝나면 점수가 올라감">

<sub>실제 경기 영상에 자동으로 합성된 점수판 · 얼굴은 공개용 모자이크 처리</sub>

</div>

---

## 이런 걸 해 줘요

<table>
<tr>
<td width="50%" valign="top">

### 🎯 자동 점수 기록
경기 영상을 올리고 코트와 선수만 알려 주면, AI가 서브 장면을 찾아 처음부터 끝까지 점수를 셉니다. 틀린 곳은 버튼 몇 번으로 고칠 수 있어요.

</td>
<td width="50%" valign="top">

### ✋ 직접 기록
AI 분석 없이 바로 쓰고 싶다면, 영상을 보며 득점할 때마다 <kbd>A</kbd> <kbd>B</kbd>만 누르면 끝.

</td>
</tr>
<tr>
<td valign="top">

### 🎬 점수판 영상
점수판이 들어간 경기 영상을 바로 받아요. 팀 색 · 대회 이름 · 우리 팀 표시도 원하는 대로.

</td>
<td valign="top">

### 🙈 유튜브 공개용
관중 · 심판처럼 화면에 잡힌 사람의 얼굴을 자동으로 모자이크. 공개할 선수만 골라 얼굴을 보여 줄 수 있어요.

</td>
</tr>
</table>

---

## 한눈에 보는 결과

<img src="docs/images/result.jpg" alt="결과 화면 — 점수판이 합성된 영상과 최종 점수">

<table>
<tr>
<td width="42%" valign="top" align="center">

<img src="docs/images/report.jpg" width="100%" alt="경기 리포트 카드">

**경기 리포트 카드**<br>
<sub>카톡 · 인스타에 바로 올리는 한 장 요약</sub>

</td>
<td width="58%" valign="top">

**📈 점수 흐름**
<img src="docs/images/flow.png" alt="점수 흐름 그래프">
<sub>연속 득점 · 리드 변경 · 동점 · 최장 랠리. 점을 누르면 그 장면으로 이동</sub>

<br><br>

**🏃 움직임 분석**
<img src="docs/images/move.png" alt="움직임 분석">
<sub>선수별 이동 거리 · 속도 · 랠리별 움직임 · 실시간 미니맵</sub>

</td>
</tr>
</table>

---

## 사용 방법

<img src="docs/images/home.jpg" alt="첫 화면 — 영상 올리기">

| 1. 영상 올리기 | 2. 코트 · 선수 지정 | 3. AI 분석 | 4. 결과 받기 |
|:---:|:---:|:---:|:---:|
| mp4 · mov | 코트 교차점과 선수 클릭 | 서브 · 랠리 · 점수 자동 | 점수판 영상 · 리포트 · 하이라이트 |

> 💡 경기 최종 점수를 입력하면 더 정확해져요.

---

## 실행하기

```bash
git clone https://github.com/jaemin1626/Badminton.git badminton && cd badminton
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
./run.sh 8000 0        # → http://localhost:8000
```

> ⚠️ **모델 파일은 제공하지 않아요.** 이 저장소에는 코드만 있고, AI 분석에 필요한 사람 검출 · 자세 추정 모델(`Models/` 폴더)은 포함되어 있지 않습니다.
> 모델 없이 실행하면 **직접 기록**과 **점수판 영상** 만들기는 쓸 수 있지만, **AI 자동 분석**과 **공개용 얼굴 모자이크**는 동작하지 않아요.

- NVIDIA GPU가 있으면 분석이 훨씬 빨라요. Windows · 집 PC 설치는 [`docs/home_pc_setup.md`](docs/home_pc_setup.md)를 참고하세요.

<details>
<summary><b>기술 정보</b> (모델 · 정확도 · 다시 학습)</summary>

<br>

**작동 원리** — 배드민턴은 랠리를 이긴 팀이 다음 서브를 넣어요. 그래서 셔틀콕을 추적하지 않아도, 랠리마다 누가 서브하는지만 찾으면 점수를 계산할 수 있어요.

| 모델 | 역할 |
|---|---|
| YOLOv7 · AlphaPose | 사람 검출 · 관절 추정 |
| DINOv2 ViT-S/14 | 화면 이미지 요약 (공개 모델, 첫 실행 때 자동 다운로드) |
| 상태 모델 2개 | 매 순간 대기 · 준비 · 서브 · 랠리 판단 (`app/assets/`) |
| 서브 판별기 · 점수 엔진 | 진짜 서브 고르기 · 경기 규칙으로 점수 흐름 결정 |

**정확도** — 직접 정답을 찍은 경기 15개 · 서브 529개 (영상 하나씩 빼고 학습해 채점)

| 최종 점수 입력 | 맞은 서브 | 놓친 서브 | 잘못 센 서브 | 서브 팀 맞음 |
|:---:|:---:|:---:|:---:|:---:|
| 있음 | 516 | 13 | 12 | 508 |
| 없음 | 515 | 14 | 10 | 505 |

**다시 학습**

```bash
.venv/bin/python tools/retrain_all.py                  # 학습 · 채점 · 기준 비교
.venv/bin/python tools/state_img_train.py --out <폴더>   # 이미지 상태 모델
```

</details>
