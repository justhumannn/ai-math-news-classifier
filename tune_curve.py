# 4차시 ① — 하이퍼파라미터 하나(max_depth)를 바꿔 가며 Train·Valid 점수 그래프 그리기
# ------------------------------------------------------------
# - 모델: 3차시에서 Valid 점수가 가장 높았던 랜덤포레스트 (문제명+설명 → TF-IDF → 랜덤포레스트)
# - 바꾸는 것: max_depth = 나무 한 그루가 질문을 몇 번까지 이어서 할 수 있나 (깊이)
#     깊이가 얕으면 → 단순한 규칙만 배움 (덜 배움, 과소적합)
#     깊이가 깊으면 → Train 글을 통째로 외울 수 있음 (너무 배움, 과대적합)
# - Train 점수와 Valid 점수의 차이가 벌어지는 곳을 그래프로 확인한다.
# - Valid 는 25개뿐이라 1개만 틀려도 점수가 크게 흔들린다. 그래서 Train 안에서
#   5겹 교차검증 점수도 함께 그려 '흔들림이 덜한 두 번째 의견'으로 본다.
# - Test 는 열지 않는다.
# ------------------------------------------------------------
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 화면 없이 그림 파일로만 저장
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from compare_models_common import INPUT_COLS, RANDOM_STATE, TYPES, load_split, text_model

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False
OUT = Path("figures")
OUT.mkdir(exist_ok=True)

X_tr, y_tr, X_va, y_va = load_split()

DEPTHS = [1, 2, 3, 4, 6, 8, 12, 16, None]          # None = 깊이 제한 없음 (3차시 기본값)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

rows = []
for d in DEPTHS:
    model = text_model(RandomForestClassifier(max_depth=d, random_state=RANDOM_STATE))
    model.fit(X_tr, y_tr)                                         # Train 으로만 학습
    f1_tr = f1_score(y_tr, model.predict(X_tr), labels=TYPES, average="macro")
    f1_va = f1_score(y_va, model.predict(X_va), labels=TYPES, average="macro")
    # 교차검증: Train 98개를 5조각으로 나눠 4조각으로 배우고 1조각으로 채점 × 5번
    # (Pipeline 째로 넣기 때문에 단어 사전도 매번 '배우는 4조각'에서만 만든다)
    f1_cv = cross_val_score(text_model(RandomForestClassifier(max_depth=d, random_state=RANDOM_STATE)),
                            X_tr, y_tr, cv=cv, scoring="f1_macro")
    # 실제로 자란 나무 깊이의 평균 (제한을 크게 줘도 그만큼 안 자랄 수 있다)
    real = sum(t.get_depth() for t in model.named_steps["분류기"].estimators_) / len(model.named_steps["분류기"].estimators_)
    rows.append({"max_depth": "제한없음" if d is None else d, "실제평균깊이": round(real, 1),
                 "Train_F1": round(f1_tr, 3), "Valid_F1": round(f1_va, 3),
                 "CV_F1평균": round(f1_cv.mean(), 3), "CV_F1흔들림(표준편차)": round(f1_cv.std(), 3)})

table = pd.DataFrame(rows)
pd.set_option("display.width", 200)
pd.set_option("display.unicode.east_asian_width", True)
print(table.to_string(index=False))
table.to_csv(OUT / "tune1_max_depth.csv", index=False, encoding="utf-8-sig")

# ---------------- 그래프 ----------------
TEXT, SUB, GRID = "#191919", "#666666", "#e5e5e5"
x = list(range(len(DEPTHS)))
labels = [str(r) for r in table["max_depth"]]
fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
ax.plot(x, table["Train_F1"], marker="o", color="#257de0", linewidth=2, label="Train (배운 글)")
ax.plot(x, table["Valid_F1"], marker="o", color="#f47230", linewidth=2, label="Valid (처음 보는 글 25개)")
ax.plot(x, table["CV_F1평균"], marker="s", color="#00b894", linewidth=2, linestyle="--",
        label="Train 5겹 교차검증 평균")
ax.fill_between(x, table["CV_F1평균"] - table["CV_F1흔들림(표준편차)"],
                table["CV_F1평균"] + table["CV_F1흔들림(표준편차)"], color="#00b894", alpha=0.12, linewidth=0)
# 선 끝에 이름을 직접 적어 범례를 찾지 않아도 되게 한다
for col, c in [("Train_F1", "#257de0"), ("Valid_F1", "#f47230"), ("CV_F1평균", "#00b894")]:
    ax.text(x[-1] + 0.15, table[col].iloc[-1], f"{table[col].iloc[-1]:.2f}", color=c, va="center", fontsize=10)
ax.set_xticks(x, labels)
ax.set_xlabel("max_depth (나무 깊이 제한)", color=SUB)
ax.set_ylabel("macro F1", color=SUB)
ax.set_ylim(0, 1.05)
ax.set_xlim(-0.3, x[-1] + 0.6)
ax.set_title("랜덤포레스트: 나무 깊이에 따른 Train·Valid 점수", loc="left", color=TEXT, fontsize=13, pad=12)
for side in ["top", "right", "left"]:
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(SUB)
ax.tick_params(colors=SUB, length=0)
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower right", labelcolor=TEXT)
fig.tight_layout()
fig.savefig(OUT / "tune1_max_depth.png")
plt.close(fig)
print("\n저장:", OUT / "tune1_max_depth.png")
