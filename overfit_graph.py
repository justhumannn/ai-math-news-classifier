# 산출물 — 과적합 그래프 (최종 모델 max_depth=8 표시)
# ------------------------------------------------------------
# - tune_curve.py 가 이미 계산해 둔 figures/tune1_max_depth.csv 만 읽어서 그린다.
#   (모델을 다시 학습하지 않으므로 숫자가 4차시 결과와 똑같다. Test 는 열지 않는다.)
# - 위 칸: 나무 깊이(max_depth)에 따른 Train / Valid / Train 5겹 교차검증 점수
# - 아래 칸: Train 점수 − 교차검증 점수 = "배운 글은 맞히는데 처음 보는 글은 못 맞히는 정도"
#   이 차이가 클수록 Train 글을 '외운' 것, 즉 과적합이다.
# ------------------------------------------------------------
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 화면 없이 그림 파일로만 저장
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False
OUT = Path("figures")

t = pd.read_csv(OUT / "tune1_max_depth.csv", encoding="utf-8-sig")
t["차이"] = t["Train_F1"] - t["CV_F1평균"]          # 외운 정도
labels = [str(v) for v in t["max_depth"]]
x = list(range(len(t)))
CHOSEN = labels.index("8")                          # 최종으로 고른 깊이

TEXT, SUB, GRID = "#191919", "#666666", "#e5e5e5"
C_TR, C_VA, C_CV = "#257de0", "#f47230", "#00b894"

fig, (ax, bx) = plt.subplots(2, 1, figsize=(8.5, 7.2), dpi=150, sharex=True,
                             gridspec_kw={"height_ratios": [2.3, 1], "hspace": 0.12})

# ---------------- 위 칸: 점수 3개 ----------------
ax.axvspan(-0.4, 3.5, color="#f2f2f2", zorder=0)    # 깊이 1~4: 처음 보는 글 점수가 아직 오르는 구간
ax.text(1.5, 1.09, "덜 배움 (과소적합)", ha="center", color=SUB, fontsize=9.5)
ax.text(6, 1.09, "Train 거의 만점(외움) · 처음 보는 글 점수는 제자리", ha="center", color=SUB, fontsize=9.5)
ax.vlines(CHOSEN, 0, 1.04, color=SUB, linestyle=":", linewidth=1.2, zorder=1)

ax.plot(x, t["Train_F1"], marker="o", markersize=7, color=C_TR, linewidth=2, label="Train (배운 글 98개)")
ax.plot(x, t["Valid_F1"], marker="D", markersize=6, color=C_VA, linewidth=2, label="Valid (처음 보는 글 25개)")
ax.plot(x, t["CV_F1평균"], marker="s", markersize=6, color=C_CV, linewidth=2, linestyle="--",
        label="Train 5겹 교차검증 평균")
ax.fill_between(x, t["CV_F1평균"] - t["CV_F1흔들림(표준편차)"], t["CV_F1평균"] + t["CV_F1흔들림(표준편차)"],
                color=C_CV, alpha=0.12, linewidth=0)

# 선 끝에 이름을 직접 적는다 (색만으로 구분하지 않게)
for col, name in [("Train_F1", "Train"), ("Valid_F1", "Valid"), ("CV_F1평균", "교차검증")]:
    ax.text(x[-1] + 0.18, t[col].iloc[-1], f"{name} {t[col].iloc[-1]:.2f}", color=TEXT, va="center", fontsize=9.5)

# 고른 지점 설명
r = t.iloc[CHOSEN]
ax.annotate(f"최종 선택: max_depth=8\nTrain {r['Train_F1']:.2f} · Valid {r['Valid_F1']:.2f} · 교차검증 {r['CV_F1평균']:.2f}",
            xy=(CHOSEN, r["CV_F1평균"]), xytext=(CHOSEN - 0.3, 0.36), ha="right", fontsize=9.5, color=TEXT,
            arrowprops=dict(arrowstyle="-", color=SUB, linewidth=1))

ax.set_ylim(0, 1.15)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_ylabel("macro F1", color=SUB)
ax.set_title("과적합 확인: 랜덤포레스트 나무 깊이(max_depth)를 바꿔 가며", loc="left", color=TEXT, fontsize=13, pad=26)
ax.legend(frameon=False, loc="lower right", labelcolor=TEXT, fontsize=9.5)

# ---------------- 아래 칸: 외운 정도 ----------------
colors = [C_TR if i == CHOSEN else "#9ab8dc" for i in x]
bars = bx.bar(x, t["차이"], width=0.55, color=colors, zorder=2)
for i, v in zip(x, t["차이"]):
    if i in (0, CHOSEN, len(x) - 1) or v == t["차이"].max():   # 몇 개만 숫자를 적는다
        bx.text(i, v + 0.015, f"{v:.2f}", ha="center", va="bottom", color=TEXT, fontsize=9)
bx.set_ylim(0, 0.4)
bx.set_yticks([0, 0.1, 0.2, 0.3])
bx.set_ylabel("Train - 교차검증\n(외운 정도)", color=SUB)
bx.set_xticks(x, labels)
bx.set_xlabel("max_depth (나무 한 그루가 이어서 할 수 있는 질문 수)", color=SUB)

for a in (ax, bx):
    for side in ["top", "right", "left"]:
        a.spines[side].set_visible(False)
    a.spines["bottom"].set_color(SUB)
    a.tick_params(colors=SUB, length=0)
    a.yaxis.grid(True, color=GRID)
    a.set_axisbelow(True)
    a.set_xlim(-0.4, x[-1] + 1.3)

fig.subplots_adjust(left=0.12, right=0.97, top=0.9, bottom=0.09)
fig.savefig(OUT / "final_overfit.png")
plt.close(fig)
print(t[["max_depth", "Train_F1", "Valid_F1", "CV_F1평균", "차이"]].round(3).to_string(index=False))
print("\n저장:", OUT / "final_overfit.png")
