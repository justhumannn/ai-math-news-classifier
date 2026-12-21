# 결측·이상치 처리
# ------------------------------------------------------------
# [확인한 사실] (train_split.csv 98행 기준)
#  - 결측(빈칸): 모든 열에서 0개. Valid(25행)도 0개.
#  - 연도: IQR 방법으로 보면 1992.5년보다 앞선 14행(1954~1989)이 '이상치'로 잡힌다.
#    하지만 4색 정리(1976), 메르텐스 추측(1985)처럼 실제로 있었던 옛날 성과라서
#    잘못 적힌 값이 아니다. 지우면 귀한 옛날 '예 찾기'·'전수 확인' 사례를 잃으므로 그대로 둔다.
#  - 설명 글 길이: 35~165자. 너무 짧거나 비정상적으로 긴 글은 없다.
#
# [그래서 이 파일이 하는 일] — 지금 데이터는 바꾸지 않고, 나중을 위한 '안전장치'를 만든다.
#  1) 글 열(문제명, 설명)의 앞뒤 공백을 지우고, 빈칸이면 ""(빈 글)로 채운다.
#  2) 범주 열(분야, 해결_AI)이 빈칸이면 "모름"으로 채운다.
#  3) 연도가 빈칸이면 Train 연도의 중앙값으로 채운다.
#  4) 연도가 Train에서 본 범위(최솟값~최댓값) 밖이면 그 범위 끝으로 맞춘다. (예: 2027 → 2026)
#  ※ 중앙값과 범위는 fit() 할 때 Train에서만 구한다. Valid·Test 정보는 쓰지 않는다.
#  ※ Pipeline 의 첫 단계로 넣어 쓰면 된다.
# ------------------------------------------------------------

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TEXT_COLS = ["문제명", "설명"]      # 기본 입력 (뉴스 글에 해당)
CAT_COLS = ["분야", "해결_AI"]      # 추가 실험용 범주 열
NUM_COLS = ["연도"]                 # 추가 실험용 숫자 열


class MissingOutlierHandler(BaseEstimator, TransformerMixin):
    """빈칸을 채우고 연도를 Train 범위 안으로 맞추는 전처리 단계."""

    def fit(self, X, y=None):
        X = self._clean(X)
        # Train 에서만 기준값을 구한다
        self.year_median_ = X["연도"].median()
        self.year_min_ = X["연도"].min()
        self.year_max_ = X["연도"].max()
        return self

    def transform(self, X):
        X = self._clean(X)
        for c in TEXT_COLS:
            if c in X:
                X[c] = X[c].fillna("")
        for c in CAT_COLS:
            if c in X:
                X[c] = X[c].fillna("모름")
        if "연도" in X:
            X["연도"] = X["연도"].fillna(self.year_median_)
            X["연도"] = X["연도"].clip(self.year_min_, self.year_max_)
        return X

    @staticmethod
    def _clean(X):
        """원본을 건드리지 않도록 복사한 뒤, 글 앞뒤 공백을 지우고 공백뿐인 칸은 빈칸(NaN)으로 본다."""
        X = X.copy()
        for c in TEXT_COLS + CAT_COLS:
            if c in X:
                X[c] = X[c].astype("string").str.strip().replace("", pd.NA)
                X[c] = X[c].astype(object).where(X[c].notna(), None)
        if "연도" in X:
            X["연도"] = pd.to_numeric(X["연도"], errors="coerce")  # 숫자가 아닌 값은 빈칸으로
        return X


if __name__ == "__main__":
    tr = pd.read_csv("data/train_split.csv", encoding="utf-8-sig")
    va = pd.read_csv("data/valid_split.csv", encoding="utf-8-sig")
    cols = TEXT_COLS + CAT_COLS + NUM_COLS

    handler = MissingOutlierHandler().fit(tr[cols])   # 기준값은 Train 에서만
    tr_out = handler.transform(tr[cols])
    va_out = handler.transform(va[cols])

    print("[Train 에서 구한 기준값]")
    print(f"  연도 중앙값 {handler.year_median_:.0f}, 허용 범위 {handler.year_min_}~{handler.year_max_}")

    print("\n[처리 전 결측 개수]  Train", int(tr[cols].isna().sum().sum()), "/ Valid", int(va[cols].isna().sum().sum()))
    print("[처리 후 결측 개수]  Train", int(tr_out.isna().sum().sum()), "/ Valid", int(va_out.isna().sum().sum()))

    # 글 열에 앞뒤 공백·줄바꿈이 있었는지
    for name, d in [("Train", tr), ("Valid", va)]:
        for c in TEXT_COLS + CAT_COLS:
            s = d[c].astype(str)
            print(f"  {name} {c}: 앞뒤 공백 {(s != s.str.strip()).sum()}개, 줄바꿈 {s.str.contains(chr(10)).sum()}개")

    # 연도가 Train 범위 밖이라 잘린 행
    clipped = va.loc[va["연도"] != va_out["연도"], ["id", "문제명", "연도"]]
    print("\n[Valid 에서 연도가 Train 범위 밖이라 맞춘 행]", len(clipped), "개")
    if len(clipped):
        print(clipped)

    # Train 값이 하나도 바뀌지 않았는지 확인
    same = (tr[cols].astype(str).values == tr_out.astype(str).values).all()
    print("\nTrain 값이 그대로인가?", same)
