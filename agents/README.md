# 에이전트 팀

오르카에 에이전트를 둘 때 각 파일을 그 에이전트의 지침으로 쓴다. 모든 에이전트는 [COMMON.md](COMMON.md) → [PROJECT.md](PROJECT.md)(데이터셋·알고리즘) 순서로 먼저 읽는다.

## 조직도
```
                              팀장
                               │
  ┌──────────┬──────────┬──────┴─────┬──────────┬──────────┐
데이터 관리  비전·추적  모델 학습   점수 엔진   평가·검증   (웹·UI)
  ▲   ▲
  │   └──────────── 공개 데이터 수집팀 (리드 · 탐색 · 라이선스 · 적합성 · 변환)
  └──────────────── 생성팀 (리드 · 라벨 제안 · 의사 라벨 · 합성·증강 · 정답 렌더)
```

## 파일
| 팀 | 에이전트 | 파일 |
|---|---|---|
| 핵심 | 팀장 | [core/lead.md](core/lead.md) |
| 핵심 | 데이터 관리 | [core/data_manager.md](core/data_manager.md) |
| 핵심 | 비전·추적 | [core/vision_tracking.md](core/vision_tracking.md) |
| 핵심 | 모델 학습 | [core/model_training.md](core/model_training.md) |
| 핵심 | 점수 엔진 | [core/scoring_engine.md](core/scoring_engine.md) |
| 핵심 | 평가·검증 | [core/evaluation.md](core/evaluation.md) |
| 핵심 (선택) | 웹·UI | [core/web_ui.md](core/web_ui.md) |
| 생성 | 생성 리드 | [generation/lead.md](generation/lead.md) |
| 생성 | 라벨 제안 | [generation/label_suggest.md](generation/label_suggest.md) |
| 생성 | 의사 라벨 | [generation/pseudo_label.md](generation/pseudo_label.md) |
| 생성 | 합성·증강 | [generation/synth_augment.md](generation/synth_augment.md) |
| 생성 (선택) | 정답 렌더 | [generation/truth_render.md](generation/truth_render.md) |
| 수집 | 수집 리드 | [collection/lead.md](collection/lead.md) |
| 수집 | 탐색 | [collection/scout.md](collection/scout.md) |
| 수집 | 라이선스 확인 | [collection/license.md](collection/license.md) |
| 수집 | 적합성 평가 | [collection/fitness.md](collection/fitness.md) |
| 수집 | 변환 | [collection/convert.md](collection/convert.md) |

## 데이터 흐름
```
공개 데이터 ─▶ 수집팀(탐색→라이선스→적합성→변환) ─┐
                                                  ├─▶ data/generated/ (후보)
생성팀(제안·의사 라벨·합성) ─────────────────────┘          │
                                                  데이터 관리 (검사·사용자 확인·백업·채택)
새 영상 ─▶ 비전·추적 ─▶ 라벨 제안 ─▶ 사용자 라벨링 ─▶ data/labels (정답)
                                                             │
                                          모델 학습 ─▶ 점수 엔진
                                                             │
                                          평가·검증 (사람 라벨만) ─▶ 팀장: 반영·커밋·보고
```

## 폴더 약속
```
data/videos/<영상>/        원본 영상·분석 결과 (source.mp4 는 수정 금지)
data/labels/<영상>.json    사람 정답 라벨 (데이터 관리만 씀)
data/generated/
  suggest/<영상>.json      라벨 제안
  pseudo/<영상>.json       의사 라벨 (확신도 포함)
  synth/<날짜>/            합성·증강
  review/<영상>.mp4        정답 렌더
  external/<데이터셋>/     공개 데이터 변환본
  tmp/                     실험용 (언제든 삭제 가능)
data/external_raw/<데이터셋>/  내려받은 원본 (수정 금지)
```

## 단계별 도입
| 단계 | 두는 에이전트 | 목표 |
|---|---|---|
| 1 | 팀장, 점수 엔진, 모델 학습, 평가·검증 | 기준선 고정, 12개 영상 재학습 준비 |
| 2 | + 데이터 관리, 비전·추적 | match10~12 추적, 행인 걸러내기, '중단' 상태 학습 |
| 3 | + 생성 리드, 라벨 제안, 의사 라벨 | 라벨링 시간 줄이기 |
| 4 | + 수집팀, 합성·증강, 웹·UI | 부품 모델(검출·자세·서브 동작) 보강 |
