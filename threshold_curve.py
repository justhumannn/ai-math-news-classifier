# 4차시 ② — 임계값을 옮겨 가며 정밀도·재현율 보기
# ------------------------------------------------------------
# - 모델: 랜덤포레스트(max_depth=8) — tune_curve.py 에서 점수가 더 오르지 않기 시작한 가장 얕은 깊이
# - 대상 유형: '전수 확인' — 3차시에 모든 모델이 가장 많이 놓친(재현율이 낮은) 유형
# - 규칙: 모델이 말하는 '전수 확인일 확률'이 임계값 t 이상이면 → 전수 확인
#         아니면 → 나머지 두 유형(예 찾기, 논리 증명) 중 확률이 큰 쪽
#   t 를 낮추면: 전수 확인이라고 더 자주 말한다 → 놓치는 건 줄고(재현율↑) 헛짚는 건 늘어난다(정밀도↓)
#   t 를 높이면: 아주 확실할 때만 말한다       → 헛짚는 건 줄고(정밀도↑) 놓치는 건 늘어난다(재현율↓)
#   정밀도 = 전수 확인이라고 한 것 중 진짜 전수 확인 비율
#   재현율 = 진짜 전수 확인 중 모델이 찾아낸 비율
# - 임계값은 Train 안의 5겹 교차검증 확률로만 고른다. Valid 는 고른 뒤 확인용으로만 본다.
#   (Valid 의 전수 확인은 6개뿐이라, Valid 로 고르면 그 6개에 맞춘 임계값이 되기 쉽다)
# - Test 는 열지 않는다.
# ------------------------------------------------------------
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from compare_models_common import RANDOM_STATE, TYPES, load_split, text_model

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False
OUT = Path("figures")

TARGET = "전수 확인"
X_tr, y_tr, X_va, y_va = load_split()


def make_model():
    return text_model(RandomForestClassifier(max_depth=8, random_state=RANDOM_STATE))


# 1) Train 확률: 5겹 교차검증 — 각 글은 '자기를 안 배운 모델'이 매긴 확률을 받는다
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
proba_cv = cross_val_predict(make_model(), X_tr, y_tr, cv=cv, method="predict_proba")

# 2) Valid 확률: Train 전체로 배운 모델이 매긴 확률
model = make_model().fit(X_tr, y_tr)
proba_va = model.predict_proba(X_va)
classes = list(model.classes_)          # 확률 열의 순서 (가나다순)
k = classes.index(TARGET)


def predict_with_threshold(proba, t):
    """전수 확인 확률이 t 이상이면 전수 확인, 아니면 나머지 두 유형 중 큰 쪽."""
    others = proba.copy()
    others[:, k] = -1                                   # 전수 확인은 빼고
    pred = np.array(classes)[others.argmax(axis=1)]     # 나머지 중 가장 큰 쪽
    pred[proba[:, k] >= t] = TARGET
    return pred


def scores(y, pred):
    return {
        "정밀도": precision_score(y, pred, labels=[TARGET], average="macro", zero_division=0),
        "재현율": recall_score(y, pred, labels=[TARGET], average="macro", zero_division=0),
        "macro_F1": f1_score(y, pred, labels=TYPES, average="macro", zero_division=0),
        "전수확인이라고한수": int((pred == TARGET).sum()),
    }


thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
rows = []
for t in thresholds:
    s_cv = scores(y_tr, predict_with_threshold(proba_cv, t))
    s_va = scores(y_va, predict_with_threshold(proba_va, t))
    rows.append({"임계값": t, **{f"CV_{a}": round(b, 3) for a, b in s_cv.items()},
                 **{f"Valid_{a}": round(b, 3) for a, b in s_va.items()}})
table = pd.DataFrame(rows)

# 기본 방식(세 확률 중 가장 큰 것 고르기)의 점수 — 비교 기준
base_cv = scores(y_tr, np.array(classes)[proba_cv.argmax(axis=1)])
base_va = scores(y_va, model.predict(X_va))

# 임계값 고르기: Train 교차검증에서 macro F1 이 가장 높은 t (같으면 기본에 가까운 큰 t)
best_row = table.sort_values(["CV_macro_F1", "임계값"], ascending=[False, False]).iloc[0]
best_t = float(best_row["임계값"])

pd.set_option("display.width", 220)
pd.set_option("display.unicode.east_asian_width", True)
print(f"[대상 유형] {TARGET}  — Train 에 {int((y_tr == TARGET).sum())}개, Valid 에 {int((y_va == TARGET).sum())}개")
print(table.to_string(index=False))
print("\n[기본 방식(가장 큰 확률)]")
print("  CV   :", {a: round(b, 3) for a, b in base_cv.items()})
print("  Valid:", {a: round(b, 3) for a, b in base_va.items()})
print(f"\n[Train 교차검증으로 고른 임계값] t = {best_t}")
print("  CV   :", best_row.filter(like="CV_").to_dict())
print("  Valid:", best_row.filter(like="Valid_").to_dict())

# Valid 의 진짜 전수 확인 6개가 받은 확률 — 몇 개가 어느 임계값에서 잡히는지 눈으로 확인
va_df = pd.DataFrame({"문제명": X_va["문제명"].values, "정답": y_va.values,
                      "P(전수 확인)": proba_va[:, k].round(2), "기본예측": model.predict(X_va)})
print("\n[Valid 진짜 전수 확인 글의 확률]")
print(va_df[va_df["정답"] == TARGET].sort_values("P(전수 확인)", ascending=False).to_string(index=False))

table.to_csv(OUT / "tune2_threshold.csv", index=False, encoding="utf-8-sig")

# ---------------- 그래프 (왼쪽: Train 교차검증 / 오른쪽: Valid) ----------------
TEXT, SUB, GRID = "#191919", "#666666", "#e5e5e5"
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150, sharey=True)
for ax, pre, title in [(axes[0], "CV", f"Train 5겹 교차검증 (전수 확인 {int((y_tr == TARGET).sum())}개)"),
                       (axes[1], "Valid", f"Valid (전수 확인 {int((y_va == TARGET).sum())}개)")]:
    ax.plot(table["임계값"], table[f"{pre}_정밀도"], marker="o", ms=4, color="#257de0", linewidth=2, label="정밀도")
    ax.plot(table["임계값"], table[f"{pre}_재현율"], marker="o", ms=4, color="#f47230", linewidth=2, label="재현율")
    ax.plot(table["임계값"], table[f"{pre}_macro_F1"], color="#888888", linewidth=1.5, linestyle="--",
            label="macro F1 (세 유형 전체)")
    ax.axvline(best_t, color="#00b894", linewidth=1.5)
    ax.text(best_t + 0.01, 1.02, f"고른 임계값 {best_t}", color="#00b894", fontsize=9)
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    ax.set_xlabel("임계값 t  (P(전수 확인) ≥ t 이면 전수 확인)", color=SUB)
    ax.set_ylim(0, 1.05)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(SUB)
    ax.tick_params(colors=SUB, length=0)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
axes[0].set_ylabel("점수", color=SUB)
axes[0].legend(frameon=False, loc="lower left", labelcolor=TEXT, fontsize=9)
fig.suptitle("임계값을 옮기면 '전수 확인'의 정밀도·재현율이 어떻게 바뀌나 (랜덤포레스트, max_depth=8)",
             x=0.01, ha="left", color=TEXT, fontsize=13)
fig.tight_layout()
fig.savefig(OUT / "tune2_threshold.png")
plt.close(fig)
print("\n저장:", OUT / "tune2_threshold.png")
