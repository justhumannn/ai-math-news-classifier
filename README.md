# "AI가 수학 난제를 풀었다", 이 뉴스는 어떤 종류의 성과일까?

AI 수학 성과 소개 글(`문제명` + `설명`)만 읽고 성과 유형을 **예 찾기 / 전수 확인 / 논리 증명** 중 하나로 고르는 분류 모델이다.
자세한 내용은 [report_draft.pdf](report_draft.pdf)(보고서)와 [CLAUDE.md](CLAUDE.md)(프로젝트 규칙)에 있다.

## 결과 요약

| 평가 | 정확도 | macro F1 | 전수 확인 재현율 |
|---|---|---|---|
| Valid (25행) | 0.92 | 0.914 | 0.833 |
| Test (6행, 1회) | 0.667 | 0.452 | 0.000 |

최종 모델: TF-IDF(글자 2~3개 묶음) + 랜덤포레스트(max_depth=8), '전수 확인' 확률 0.3 이상이면 전수 확인.
모든 점수는 [scoreboard.csv](scoreboard.csv)에 있다.

## 실행 방법

Python 3.12에서 확인했다. 모든 코드는 `random_state=42`로 고정했다.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

아래 순서대로 실행한다. 4번 `compare_models.py`는 실행할 때마다 `scoreboard.csv`에 6줄을 새로 붙이므로, 숫자만 확인하려면 실행 전에 파일을 복사해 두고 비교한다. 7번은 같은 줄이 이미 있으면 붙이지 않는다. 8번은 `scoreboard.csv`에 test 줄이 이미 있으면 `test.csv`를 열기 전에 멈춘다(Test를 다시 보지 않기 위해).

| 순서 | 파일 | 하는 일 | 보고서 |
|---|---|---|---|
| 1 | `split_data.py` | Train/Valid 층화 80:20 분할 | 표 2 |
| 2 | `preprocess.py` | 결측·이상치 확인 | 2장 |
| 3 | `eda_plots.py` | 탐색 그래프 | 그림 1, 2 |
| 4 | `compare_models.py` | 기준선 2개 + 모델 4개 비교 | 표 3 |
| 5 | `tune_curve.py`, `overfit_graph.py` | max_depth 과적합 실험 | 표 4, 그림 4 |
| 6 | `threshold_curve.py` | 전수 확인 임계값 실험 | 그림 5 |
| 7 | `final_check.py` | 최종 후보 Valid 점수, 특성 중요도 | 표 5, 표 7, 그림 7 |
| 8 | `final_test.py` | Test 1회 채점 | 표 6 |
| 9 | `verify_test.py` | Test 숫자를 손으로 세는 방식으로 재계산 | 표 10 |
| 10 | `report_figures.py` | 순위 막대그래프, 혼동행렬 그림 (scoreboard.csv와 저장된 Test 예측만 읽음, test.csv는 열지 않음) | 그림 3, 6 |

## 폴더 구성

- `data/`: `train.csv`(123행), `test.csv`(6행), 분할 결과 `train_split.csv`·`valid_split.csv`, 원본 백업 `train_original.csv`, 추가 행 `train_added.csv`
- `figures/`: 그래프(png)와 결과 표(csv)
- `ai_log.md`: AI와 작업한 기록
