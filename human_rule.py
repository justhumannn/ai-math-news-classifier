import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

# ------------------------------------------------------------
# 사람이 만든 규칙 (학생이 정한 규칙)
#  - 문제명 + 설명 글에 '유형 이름에 든 글자'가 있으면 그 유형으로 분류한다.
#      '찾'   → 예 찾기
#      '확인' → 전수 확인
#      '증명' → 논리 증명
#  - 글자가 여러 개 들어 있으면 위 순서(예 찾기 → 전수 확인 → 논리 증명)대로 먼저 걸리는 쪽.
#  - 어느 글자도 없으면 Train 에서 가장 많은 유형(예 찾기)으로 넣는다.
#  ※ 학습하는 것은 '가장 많은 유형' 하나뿐이고, 그것도 Train 에서만 구한다.
# ------------------------------------------------------------

KEYWORDS = [            # (글자, 유형) — 위에서부터 차례로 검사
    ("찾", "예 찾기"),
    ("확인", "전수 확인"),
    ("증명", "논리 증명"),
]


def join_text(X):
    """문제명과 설명을 한 문장으로 이어 붙인다. (빈칸은 빈 글로)"""
    X = pd.DataFrame(X)
    return (X["문제명"].fillna("") + " " + X["설명"].fillna("")).tolist()


class HumanRuleClassifier(BaseEstimator, ClassifierMixin):
    def fit(self, X, y):
        # 어떤 글자도 없을 때 쓸 '가장 많은 유형'을 Train 정답에서 구한다
        self.majority_ = pd.Series(y).value_counts().idxmax()
        self.classes_ = sorted(pd.Series(y).unique())
        return self

    def predict(self, X):
        preds = []
        for text in join_text(X):
            label = self.majority_
            for word, kind in KEYWORDS:
                if word in text:
                    label = kind
                    break
            preds.append(label)
        return preds
