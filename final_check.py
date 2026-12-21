# 4차시 ③ — 최종 후보 정하기 + 모델이 어떤 열·어떤 글자를 보고 판단했는지 확인
# ------------------------------------------------------------
# [최종 후보] 랜덤포레스트(max_depth=8) + '전수 확인' 임계값 0.3
#   - max_depth=8 : tune_curve.py 에서 Valid·교차검증 점수가 더 오르지 않기 시작한 가장 얕은 깊이
#   - 임계값 0.3  : threshold_curve.py 에서 Train 교차검증으로 고른 값 (Valid 로 고르지 않음)
#
# [모델이 본 것 확인 — 2가지]
#   ① 열 단위: '순서 섞기 중요도'(permutation importance)
#      Valid 에서 문제명 열(또는 설명 열)만 행끼리 무작위로 섞어 엉뚱한 글과 짝지어 놓고
#      점수가 얼마나 떨어지는지 본다. 많이 떨어질수록 모델이 그 열에 많이 기대고 있다는 뜻.
#   ② 글자 묶음 단위: 랜덤포레스트가 스스로 계산하는 특성 중요도(feature_importances_)
#      나무들이 '이 글자 묶음이 있나?'라는 질문으로 유형을 얼마나 잘 갈랐는지의 합.
#      ※ 어느 유형 쪽으로 미는지는 알려 주지 않으므로, Train 에서 그 글자 묶음이
#        어느 유형 글에 가장 자주 나오는지를 따로 세어 옆에 적는다.
#   (SHAP 은 설치돼 있지 않고, 요청하지 않은 라이브러리는 추가하지 않는 규칙이라 쓰지 않았다)
# - 결과는 scoreboard.csv 에 2줄(기본 방식 / 임계값 방식) 추가한다. Test 는 열지 않는다.
# ------------------------------------------------------------
import os
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from compare_models_common import RANDOM_STATE, TYPES, load_split, text_model

plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False
OUT = Path("figures")

TARGET, THRESHOLD, DEPTH = "전수 확인", 0.3, 8
X_tr, y_tr, X_va, y_va = load_split()

model = text_model(RandomForestClassifier(max_depth=DEPTH, random_state=RANDOM_STATE)).fit(X_tr, y_tr)
classes = list(model.classes_)
k = classes.index(TARGET)


def predict_final(X):
    """최종 후보의 예측: 전수 확인 확률이 0.3 이상이면 전수 확인, 아니면 나머지 둘 중 큰 쪽."""
    p = model.predict_proba(X)
    others = p.copy()
    others[:, k] = -1
    pred = np.array(classes)[others.argmax(axis=1)]
    pred[p[:, k] >= THRESHOLD] = TARGET
    return pred


def macro_f1(y, pred):
    return f1_score(y, pred, labels=TYPES, average="macro", zero_division=0)


# ---------------- 1) Valid 채점 + scoreboard 기록 ----------------
now = datetime.now().strftime("%m-%d %H:%M")
rows = []
for name, pred in [(f"랜덤포레스트(max_depth={DEPTH})", model.predict(X_va)),
                   (f"랜덤포레스트(max_depth={DEPTH})+전수확인임계값{THRESHOLD}", predict_final(X_va))]:
    f1_each = f1_score(y_va, pred, labels=TYPES, average=None, zero_division=0)
    rec_each = recall_score(y_va, pred, labels=TYPES, average=None, zero_division=0)
    rows.append({"시각": now, "모델": name, "입력": "문제명+설명", "평가": "valid(25)",
                 "정확도": round(accuracy_score(y_va, pred), 3), "macro_F1": round(macro_f1(y_va, pred), 3),
                 **{f"F1_{t}": round(v, 3) for t, v in zip(TYPES, f1_each)},
                 **{f"재현율_{t}": round(v, 3) for t, v in zip(TYPES, rec_each)}})
board = pd.DataFrame(rows)
path = "scoreboard.csv"
# 같은 모델·같은 평가 줄이 이미 있으면 다시 붙이지 않는다 (그래프만 다시 그릴 때 중복 방지)
if os.path.exists(path):
    old = pd.read_csv(path, encoding="utf-8-sig")
    done = set(zip(old["모델"], old["평가"]))
    new_rows = board[[(m, e) not in done for m, e in zip(board["모델"], board["평가"])]]
else:
    new_rows = board
new_rows.to_csv(path, mode="a", index=False, header=not os.path.exists(path), encoding="utf-8-sig")
print(f"scoreboard.csv 에 새로 추가한 줄: {len(new_rows)}개")

pd.set_option("display.width", 220)
pd.set_option("display.unicode.east_asian_width", True)
print("[Valid 25개 점수 — scoreboard.csv 에 추가함]")
print(board.drop(columns=["시각", "입력", "평가"]).to_string(index=False))

final_pred = predict_final(X_va)
print("\n[최종 후보 혼동행렬] 행=정답, 열=예측")
print(pd.DataFrame(confusion_matrix(y_va, final_pred, labels=TYPES), index=TYPES, columns=TYPES))
wrong = pd.DataFrame({"문제명": X_va["문제명"].values, "정답": y_va.values, "예측": final_pred})
print("\n[최종 후보가 틀린 Valid 글]")
print(wrong[wrong["정답"] != wrong["예측"]].to_string(index=False))

# ---------------- 2) 열 단위: 순서 섞기 중요도 ----------------
base = macro_f1(y_va, predict_final(X_va))
rng = np.random.default_rng(RANDOM_STATE)
N_REPEAT = 30
perm = {}
for col in ["문제명", "설명"]:
    drops = []
    for _ in range(N_REPEAT):
        X_shuf = X_va.copy()
        X_shuf[col] = rng.permutation(X_shuf[col].values)   # 이 열만 행끼리 섞는다
        drops.append(base - macro_f1(y_va, predict_final(X_shuf)))
    perm[col] = (np.mean(drops), np.std(drops))
print(f"\n[열 섞기 중요도] Valid 원래 macro F1 = {base:.3f}, {N_REPEAT}번 섞은 평균 하락폭")
for col, (m, s) in perm.items():
    print(f"  {col} 섞으면: {m:+.3f} 떨어짐 (흔들림 ±{s:.3f}) → 섞은 뒤 점수 약 {base - m:.3f}")

# ---------------- 3) 글자 묶음 단위: 랜덤포레스트 특성 중요도 ----------------
tfidf = model.named_steps["tfidf"]
rf = model.named_steps["분류기"]
names = tfidf.get_feature_names_out()
imp = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False)

# 그 글자 묶음이 Train 의 어느 유형 글에 가장 많이 들어 있나 (유형별 '포함 비율')
X_tr_vec = model[:-1].transform(X_tr)        # Train 글 → 숫자 (Train 에서 만든 사전 그대로)
has = (X_tr_vec > 0).toarray()
TOP = 15
lean_rows = []
for g in imp.index[:TOP]:
    j = tfidf.vocabulary_[g]
    rate = {t: has[(y_tr == t).values, j].mean() for t in TYPES}
    lean_rows.append({"글자묶음": g.replace(" ", "_"), "중요도": round(imp[g], 4),
                      **{f"{t}_포함비율": round(rate[t], 2) for t in TYPES},
                      "주로 나오는 유형": max(rate, key=rate.get)})
lean = pd.DataFrame(lean_rows)
print(f"\n[랜덤포레스트 특성 중요도 상위 {TOP}개] (_ = 띄어쓰기, 포함비율 = 그 유형 Train 글 중 이 글자묶음이 든 비율)")
print(lean.to_string(index=False))
print(f"\n전체 글자묶음 {len(names)}개 중 상위 {TOP}개가 차지하는 중요도 합: {imp.iloc[:TOP].sum():.2f}")
lean.to_csv(OUT / "final_importance_top15.csv", index=False, encoding="utf-8-sig")

# ---------------- 그래프 ----------------
TEXT, SUB, GRID = "#191919", "#666666", "#e5e5e5"
COLORS = {"예 찾기": "#257de0", "논리 증명": "#f47230", "전수 확인": "#00b894"}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.4), dpi=150, gridspec_kw={"width_ratios": [1, 1.6]})

cols = list(perm)
means = [perm[c][0] for c in cols]
stds = [perm[c][1] for c in cols]
ax1.bar(cols, means, yerr=stds, color="#888888", width=0.5, capsize=6, error_kw={"ecolor": SUB})
for i, m in enumerate(means):
    # 점수 변화로 적는다: 떨어졌으면 -, 오히려 올랐으면 +
    ax1.text(i, max(m, 0) + stds[i] + 0.01, f"{-m:+.2f}", ha="center", va="bottom", color=TEXT, fontsize=11)
ax1.set_title(f"① 열을 섞으면 macro F1 이 얼마나 떨어지나\n(Valid, 원래 {base:.2f}, {N_REPEAT}번 평균)",
              loc="left", color=TEXT, fontsize=11)
ax1.set_ylabel("점수 하락폭", color=SUB)
ax1.set_ylim(min(0, min(m - s for m, s in zip(means, stds))) - 0.02, max(m + s for m, s in zip(means, stds)) * 1.25)
ax1.axhline(0, color=SUB, linewidth=1)

y = np.arange(TOP)[::-1]
ax2.barh(y, lean["중요도"], color=[COLORS[t] for t in lean["주로 나오는 유형"]], height=0.65)
ax2.set_yticks(y, lean["글자묶음"])
ax2.set_title(f"② 랜덤포레스트가 많이 본 글자 묶음 상위 {TOP}개\n(색 = Train 에서 그 글자가 가장 자주 나온 유형, _ = 띄어쓰기)",
              loc="left", color=TEXT, fontsize=11)
ax2.set_xlabel("특성 중요도", color=SUB)
ax2.legend(handles=[Patch(color=c, label=t) for t, c in COLORS.items()],
           frameon=False, loc="lower right", labelcolor=TEXT)

for ax in (ax1, ax2):
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(SUB)
    ax.spines["bottom"].set_color(SUB)
    ax.tick_params(colors=SUB, length=0)
ax1.yaxis.grid(True, color=GRID)
ax2.xaxis.grid(True, color=GRID)
ax1.set_axisbelow(True)
ax2.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUT / "final_importance.png")
plt.close(fig)
print("\n저장:", OUT / "final_importance.png")
