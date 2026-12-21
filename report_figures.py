# 보고서 필수 그림 2개 — 순위표 막대그래프 + 혼동행렬 그림
# ------------------------------------------------------------
# 그림 ① 순위표 막대그래프
#   - scoreboard.csv 에 이미 적힌 Valid(25) macro F1 만 읽어서 그린다. (모델을 새로 채점하지 않는다)
#   - 보고서 표 3과 같은 7줄만 쓴다. '랜덤포레스트(max_depth=8)' 단독 줄은
#     기본 랜덤포레스트와 점수가 똑같고 표 3에도 없어서 뺀다.
# 그림 ② 혼동행렬 (왼쪽 Valid, 오른쪽 Test)
#   - Valid: final_check.py 와 똑같은 최종 모델(랜덤포레스트 max_depth=8 + 전수 확인 임계값 0.3)을
#     Train 98행으로 다시 학습해 Valid 25행의 예측을 센다. random_state=42 라서 결과가 같다.
#   - Test : final_test.py 가 최종 판정 때 저장한 figures/final_test_predictions.csv 의
#     정답·예측 열만 센다. test.csv 는 열지 않는다.
#   - 칸 색은 "그 정답 유형 중 몇 %가 이 예측으로 갔나"(행 비율)로 칠한다.
#     유형마다 글 수가 달라도(예: 11개 vs 6개) 대각선이 얼마나 진한지로 바로 비교할 수 있다.
# ------------------------------------------------------------
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 화면 없이 그림 파일로만 저장
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from compare_models_common import RANDOM_STATE, TYPES, load_split, text_model

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False
OUT = Path("figures")

TEXT, SUB, GRID = "#191919", "#666666", "#e5e5e5"
C_BASE, C_MODEL, C_FINAL = "#b0b0b0", "#257de0", "#f47230"

# scoreboard.csv 의 모델 이름 → 그림에 쓸 짧은 이름 (표 3과 같은 7개)
SHORT_NAMES = {
    "기준선1_아무것도안함(최빈값)": "아무것도 안 함 (기준선)",
    "기준선2_사람규칙(유형이름글자)": "사람 규칙 (기준선)",
    "나이브베이즈": "나이브베이즈",
    "로지스틱회귀": "로지스틱회귀",
    "선형SVM": "선형SVM",
    "랜덤포레스트": "랜덤포레스트",
    "랜덤포레스트(max_depth=8)+전수확인임계값0.3": "랜덤포레스트(깊이 8)\n+ 전수 확인 임계값 0.3 (최종)",
}
FINAL_NAME = "랜덤포레스트(max_depth=8)+전수확인임계값0.3"
HUMAN_RULE_NAME = "기준선2_사람규칙(유형이름글자)"

TARGET, THRESHOLD, DEPTH = "전수 확인", 0.3, 8


def tidy_axes(ax: plt.Axes) -> None:
    """테두리를 옅게 하고 세로 눈금선만 남긴다 (가로 막대그래프용)."""
    for side in ["top", "right", "bottom"]:
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(SUB)
    ax.tick_params(colors=SUB, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def bar_color(model_name: str) -> str:
    """기준선은 회색, 최종 모델은 주황, 나머지 모델은 파랑."""
    if model_name == FINAL_NAME:
        return C_FINAL
    if model_name.startswith("기준선"):
        return C_BASE
    return C_MODEL


# ================= 그림 ① 순위표 막대그래프 =================
board = pd.read_csv("scoreboard.csv", encoding="utf-8-sig")
valid = board[(board["평가"] == "valid(25)") & board["모델"].isin(SHORT_NAMES)]
valid = valid.drop_duplicates("모델", keep="last")
if len(valid) != len(SHORT_NAMES):
    raise ValueError(f"scoreboard.csv 에서 표 3의 모델 {len(SHORT_NAMES)}개를 모두 찾지 못했다: {len(valid)}개")

# 점수가 낮은 것부터 쌓으면 가로 막대에서 1위가 맨 위에 온다
ranked = valid.sort_values("macro_F1").reset_index(drop=True)
n = len(ranked)
labels = [f"{n - i}위  {SHORT_NAMES[m]}" for i, m in enumerate(ranked["모델"])]
human_f1 = valid.loc[valid["모델"] == HUMAN_RULE_NAME, "macro_F1"].iloc[0]

fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=150)
bars = ax.barh(labels, ranked["macro_F1"], color=[bar_color(m) for m in ranked["모델"]], height=0.6)
for bar, f1 in zip(bars, ranked["macro_F1"]):
    ax.text(f1 + 0.012, bar.get_y() + bar.get_height() / 2, f"{f1:.3f}",
            va="center", color=TEXT, fontsize=10)
# 사람 규칙 점수에 세로 점선: 이 선보다 오른쪽이어야 "모델을 쓸 이유"가 있다
ax.axvline(human_f1, color=SUB, linestyle=":", linewidth=1.3)
ax.text(human_f1 + 0.008, n - 0.45, f"사람 규칙 {human_f1:.3f}", color=SUB, fontsize=9, va="bottom")
ax.set_xlim(0, 1.0)
ax.set_xlabel("Valid(25행) macro F1 — 1순위 지표", color=SUB)
ax.set_title("모델 순위 (Valid 25행, macro F1)", loc="left", color=TEXT, fontsize=13, pad=12)
ax.tick_params(axis="y", labelcolor=TEXT)
tidy_axes(ax)
fig.tight_layout()
fig.savefig(OUT / "rank_bar.png")
plt.close(fig)
print("[순위표 막대그래프] scoreboard.csv 의 Valid macro F1")
print(ranked[["모델", "macro_F1"]].iloc[::-1].to_string(index=False))


# ================= 그림 ② 혼동행렬 (Valid / Test) =================
def predict_final(model, X: pd.DataFrame) -> np.ndarray:
    """최종 모델 예측: 전수 확인 확률이 0.3 이상이면 전수 확인, 아니면 나머지 둘 중 큰 쪽.
    (final_check.py, final_test.py 와 똑같은 규칙)"""
    classes = list(model.classes_)
    k = classes.index(TARGET)
    p = model.predict_proba(X)
    others = p.copy()
    others[:, k] = -1
    pred = np.array(classes)[others.argmax(axis=1)]
    pred[p[:, k] >= THRESHOLD] = TARGET
    return pred


def draw_cm(ax: plt.Axes, cm: np.ndarray, title: str) -> None:
    """혼동행렬 한 칸 그리기. 색 = 행 비율, 글씨 = 개수와 행 비율."""
    row_sum = cm.sum(axis=1, keepdims=True)
    rate = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum > 0)
    ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
    # 대각선(= 맞힌 칸)에 주황 테두리: 틀린 칸이 진하게 칠해져도 맞힌 칸과 헷갈리지 않게 한다
    for d in range(len(TYPES)):
        ax.add_patch(Rectangle((d - 0.47, d - 0.47), 0.94, 0.94, fill=False,
                               edgecolor=C_FINAL, linewidth=2.5))
    for i in range(len(TYPES)):
        for j in range(len(TYPES)):
            color = "white" if rate[i, j] > 0.55 else TEXT
            ax.text(j, i, f"{cm[i, j]}\n({rate[i, j]:.0%})", ha="center", va="center",
                    color=color, fontsize=11, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(len(TYPES)), TYPES, color=TEXT)
    ax.set_yticks(range(len(TYPES)), [f"{t} ({int(s)})" for t, s in zip(TYPES, row_sum.ravel())], color=TEXT)
    ax.set_xlabel("모델의 예측", color=SUB)
    ax.set_ylabel("정답 (괄호 = 글 수)", color=SUB)
    ax.set_title(title, loc="left", color=TEXT, fontsize=12, pad=10)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)


# Valid: 최종 모델을 Train 으로 다시 학습해서 예측
X_tr, y_tr, X_va, y_va = load_split()
model = text_model(RandomForestClassifier(max_depth=DEPTH, random_state=RANDOM_STATE)).fit(X_tr, y_tr)
cm_valid = confusion_matrix(y_va, predict_final(model, X_va), labels=TYPES)

# Test: 최종 판정 때 저장해 둔 예측 파일만 센다 (test.csv 는 열지 않는다)
test_pred = pd.read_csv(OUT / "final_test_predictions.csv", encoding="utf-8-sig")
cm_test = confusion_matrix(test_pred["정답"], test_pred["예측"], labels=TYPES)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)
draw_cm(ax1, cm_valid, f"Valid ({cm_valid.sum()}행) — 정확도 {np.trace(cm_valid) / cm_valid.sum():.2f}")
draw_cm(ax2, cm_test, f"Test ({cm_test.sum()}행, 최종 판정 1회) — 정확도 {np.trace(cm_test) / cm_test.sum():.3f}")
fig.suptitle("최종 모델 혼동행렬 (행 = 정답, 열 = 예측, 색 = 그 정답 중 비율, 주황 테두리 = 맞힌 칸)", x=0.01, ha="left",
             color=TEXT, fontsize=13)
fig.tight_layout()
fig.savefig(OUT / "final_confusion.png")
plt.close(fig)

print("\n[Valid 혼동행렬] 행=정답, 열=예측")
print(pd.DataFrame(cm_valid, index=TYPES, columns=TYPES))
print("\n[Test 혼동행렬] 행=정답, 열=예측 (final_test_predictions.csv 에서 셈)")
print(pd.DataFrame(cm_test, index=TYPES, columns=TYPES))
