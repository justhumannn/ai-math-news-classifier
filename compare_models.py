# 3차시 — 기준선 2개 + 모델 4개 비교
# ------------------------------------------------------------
# - 입력: 문제명 + 설명 (기본 입력만 사용)
# - 정답: 성과유형 (예 찾기 / 전수 확인 / 논리 증명)
# - Train(train_split.csv)으로 학습, Valid(valid_split.csv)로 채점한다. Test 는 열지 않는다.
# - 글 → 숫자 변환(TF-IDF 단어 사전)은 Pipeline 안에 있어서 Train 에서만 만들어진다.
# - 결과는 scoreboard.csv 에 모델마다 한 줄씩 추가한다.
# ------------------------------------------------------------
import os
from datetime import datetime

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from human_rule import HumanRuleClassifier, join_text

RANDOM_STATE = 42
TYPES = ["예 찾기", "전수 확인", "논리 증명"]
INPUT_COLS = ["문제명", "설명"]

tr = pd.read_csv("data/train_split.csv", encoding="utf-8-sig")
va = pd.read_csv("data/valid_split.csv", encoding="utf-8-sig")
X_tr, y_tr = tr[INPUT_COLS], tr["성과유형"]
X_va, y_va = va[INPUT_COLS], va["성과유형"]


def text_model(clf):
    """글을 이어 붙이고 → TF-IDF 로 숫자로 바꾸고 → 분류기로 맞히는 Pipeline.
    한국어는 띄어쓰기 단위가 들쭉날쭉해서, 글자 2~3개 묶음(char n-gram)을 '단어'로 쓴다."""
    return Pipeline([
        ("글합치기", FunctionTransformer(join_text)),
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3))),
        ("분류기", clf),
    ])


models = {
    "기준선1_아무것도안함(최빈값)": DummyClassifier(strategy="most_frequent"),
    "기준선2_사람규칙(유형이름글자)": HumanRuleClassifier(),
    "로지스틱회귀": text_model(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    "나이브베이즈": text_model(MultinomialNB()),
    "선형SVM": text_model(LinearSVC(random_state=RANDOM_STATE)),
    "랜덤포레스트": text_model(RandomForestClassifier(random_state=RANDOM_STATE)),
}

now = datetime.now().strftime("%m-%d %H:%M")
rows = []
for name, model in models.items():
    model.fit(X_tr, y_tr)                  # Train 으로만 학습
    pred = model.predict(X_va)             # Valid 로 채점
    f1_each = f1_score(y_va, pred, labels=TYPES, average=None, zero_division=0)
    rec_each = recall_score(y_va, pred, labels=TYPES, average=None, zero_division=0)
    rows.append({
        "시각": now,
        "모델": name,
        "입력": "문제명+설명",
        "평가": "valid(25)",
        "정확도": round(accuracy_score(y_va, pred), 3),
        "macro_F1": round(f1_score(y_va, pred, labels=TYPES, average="macro", zero_division=0), 3),
        **{f"F1_{t}": round(v, 3) for t, v in zip(TYPES, f1_each)},
        **{f"재현율_{t}": round(v, 3) for t, v in zip(TYPES, rec_each)},
    })

board = pd.DataFrame(rows)

# scoreboard.csv 에 한 줄씩 추가 (없으면 새로 만든다)
path = "scoreboard.csv"
board.to_csv(path, mode="a", index=False, header=not os.path.exists(path), encoding="utf-8-sig")

# 화면용 순위표: macro F1 → 정확도 순
rank = board.sort_values(["macro_F1", "정확도"], ascending=False).reset_index(drop=True)
rank.index += 1
pd.set_option("display.width", 200)
pd.set_option("display.unicode.east_asian_width", True)
print(rank[["모델", "정확도", "macro_F1"] + [f"F1_{t}" for t in TYPES]])
print("\n[유형별 재현율 = 그 유형 글을 몇 % 맞혔나]")
print(rank[["모델"] + [f"재현율_{t}" for t in TYPES]])

# 사람 규칙이 실제로 어떤 글자 때문에 그렇게 골랐는지 확인
rule = models["기준선2_사람규칙(유형이름글자)"]
texts = join_text(X_va)
hit = {w: sum(w in t for t in texts) for w, _ in [("찾", 0), ("확인", 0), ("증명", 0)]}
none = sum(not any(w in t for w in ["찾", "확인", "증명"]) for t in texts)
print("\n[사람 규칙] Valid 25개 중 글자 포함 개수:", hit, "/ 아무 글자 없음:", none)
