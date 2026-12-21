# 5차시 — 최종 판정: Test 를 딱 한 번 잰다
# ------------------------------------------------------------
# - 모델: 4차시에 고른 최종 후보를 그대로 쓴다. (final_check.py 와 똑같은 설정)
#     랜덤포레스트(max_depth=8) + '전수 확인' 확률 0.3 이상이면 전수 확인
#     입력은 문제명 + 설명, 단어 사전과 모델은 Train(train_split.csv 98행)에서만 만든다.
# - Test(data/test.csv)는 여기서 처음 연다. 정답 열은 '라벨'을 CLAUDE.md 표대로 3유형으로 묶어 만든다.
# - Test 점수를 보고 모델·임계값을 다시 고치지 않는다. (고치면 Test 가 Valid 처럼 '연습 문제'가 되어 버린다)
# - 결과
#     ① scoreboard.csv 에 test 줄 1개 추가 (이미 test 줄이 있으면 test.csv 를 열기 전에 멈춘다)
#     ② figures/final_test_predictions.csv : 글마다 정답·예측을 적은 표
#        → verify_test.py 가 이 표만 읽어서 숫자를 다른 방법으로 다시 계산한다.
# ------------------------------------------------------------
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from compare_models_common import INPUT_COLS, RANDOM_STATE, TYPES, load_split, text_model

# 라벨(증명 방법) → 성과 유형 3개 (CLAUDE.md 표, split_data.py 와 같은 고정 규칙)
# ※ split_data.py 를 import 하면 분할 파일을 다시 쓰므로 여기에 그대로 옮겨 둔다.
LABEL_TO_TYPE = {"반례 찾기": "예 찾기", "귀류": "전수 확인", "직접 증명": "논리 증명", "귀납": "논리 증명"}

TARGET, THRESHOLD, DEPTH = "전수 확인", 0.3, 8
MODEL_NAME = f"랜덤포레스트(max_depth={DEPTH})+전수확인임계값{THRESHOLD}"

# 1) Train 으로만 학습 (Valid 로 점수를 확인했던 바로 그 모델)
X_tr, y_tr, _, _ = load_split()
model = text_model(RandomForestClassifier(max_depth=DEPTH, random_state=RANDOM_STATE)).fit(X_tr, y_tr)
classes = list(model.classes_)
k = classes.index(TARGET)


def predict_final(X):
    """전수 확인 확률이 0.3 이상이면 전수 확인, 아니면 나머지 둘 중 확률이 큰 쪽."""
    p = model.predict_proba(X)
    others = p.copy()
    others[:, k] = -1
    pred = np.array(classes)[others.argmax(axis=1)]
    pred[p[:, k] >= THRESHOLD] = TARGET
    return pred


# 2) 이미 Test 를 잰 적이 있으면 test.csv 를 다시 열지 않고 여기서 멈춘다
#    (다시 열어 점수를 또 보면 Test 가 '연습 문제'가 되어 버린다. 지난 결과는 figures/final_test_predictions.csv 에 있다)
path = "scoreboard.csv"
old = pd.read_csv(path, encoding="utf-8-sig")
if old["평가"].astype(str).str.startswith("test").any():
    sys.exit("scoreboard.csv 에 이미 test 줄이 있어 test.csv 를 다시 열지 않고 멈춥니다.")

# 3) Test 를 처음이자 마지막으로 연다
te = pd.read_csv("data/test.csv", encoding="utf-8-sig")
te["성과유형"] = te["라벨"].map(LABEL_TO_TYPE)
if te["성과유형"].isna().any():
    raise ValueError(f"규칙에 없는 라벨이 있습니다: {te.loc[te['성과유형'].isna(), '라벨'].unique()}")
X_te, y_te = te[INPUT_COLS], te["성과유형"]
n = len(te)
print(f"[Test] {n}행, 성과 유형 개수:", y_te.value_counts().to_dict())

# 4) 예측 + 채점 (scikit-learn 함수로)
pred = predict_final(X_te)
acc = accuracy_score(y_te, pred)
macro = f1_score(y_te, pred, labels=TYPES, average="macro", zero_division=0)
f1_each = f1_score(y_te, pred, labels=TYPES, average=None, zero_division=0)
rec_each = recall_score(y_te, pred, labels=TYPES, average=None, zero_division=0)

print(f"\n[Test 점수 — 방법 A: scikit-learn 함수]")
print(f"  정확도            = {acc:.3f}")
print(f"  macro F1          = {macro:.3f}")
print(f"  전수 확인 재현율  = {rec_each[TYPES.index(TARGET)]:.3f}")
pd.set_option("display.unicode.east_asian_width", True)
print("\n[혼동행렬] 행=정답, 열=예측")
print(pd.DataFrame(confusion_matrix(y_te, pred, labels=TYPES), index=TYPES, columns=TYPES))

# 5) 글마다 정답·예측 저장 (verify_test.py 가 이 파일로 다시 계산한다)
out = pd.DataFrame({"id": te["id"], "문제명": te["문제명"], "정답": y_te, "예측": pred})
out["맞음"] = (out["정답"] == out["예측"]).map({True: "O", False: "X"})
out.to_csv("figures/final_test_predictions.csv", index=False, encoding="utf-8-sig")
print("\n[틀린 Test 글]")
wrong = out[out["맞음"] == "X"]
print(wrong.to_string(index=False) if len(wrong) else "  없음")
print("\n저장: figures/final_test_predictions.csv")

# 6) scoreboard.csv 에 test 줄 1개 (2번에서 test 줄이 없는 것을 이미 확인했다)
row = {"시각": datetime.now().strftime("%m-%d %H:%M"), "모델": MODEL_NAME, "입력": "문제명+설명",
       "평가": f"test({n})", "정확도": round(acc, 3), "macro_F1": round(macro, 3),
       **{f"F1_{t}": round(v, 3) for t, v in zip(TYPES, f1_each)},
       **{f"재현율_{t}": round(v, 3) for t, v in zip(TYPES, rec_each)}}
pd.DataFrame([row]).to_csv(path, mode="a", index=False, header=False, encoding="utf-8")
print("scoreboard.csv 에 test 줄 1개 추가")
