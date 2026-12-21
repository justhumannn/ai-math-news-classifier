# Train / Valid / Test 분할
# - Test : 이미 따로 떼어 둔 data/test.csv 를 그대로 쓴다. (최종 판정 전까지 절대 읽지 않으므로 이 코드에서도 열지 않는다.)
# - Train / Valid : data/train.csv 를 80:20 으로 나눈다.
#   성과 유형(예 찾기 / 전수 확인 / 논리 증명)의 비율이 양쪽에서 비슷하도록 "층화 분할"을 쓴다.
#   전수 확인은 123개 중 28개뿐이라서, 그냥 무작위로 나누면 Valid 에 너무 적게 들어갈 수도 있기 때문이다.

import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42  # 실행할 때마다 똑같이 나뉘도록 고정

# 라벨(증명 방법) → 성과 유형 3개로 묶는 고정 규칙 (CLAUDE.md 표 그대로, 데이터에서 학습하지 않음)
LABEL_TO_TYPE = {
    "반례 찾기": "예 찾기",
    "귀류": "전수 확인",
    "직접 증명": "논리 증명",
    "귀납": "논리 증명",
}

# utf-8-sig : 파일 맨 앞에 붙은 보이지 않는 표시(BOM)를 지우고 읽는다.
df = pd.read_csv("data/train.csv", encoding="utf-8-sig")

# 정답 열 만들기
df["성과유형"] = df["라벨"].map(LABEL_TO_TYPE)
if df["성과유형"].isna().any():
    unknown = df.loc[df["성과유형"].isna(), "라벨"].unique()
    raise ValueError(f"규칙에 없는 라벨이 있습니다: {unknown}")

# 80:20 층화 분할
train_df, valid_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["성과유형"],
    random_state=RANDOM_STATE,
)

train_df.to_csv("data/train_split.csv", index=False, encoding="utf-8-sig")
valid_df.to_csv("data/valid_split.csv", index=False, encoding="utf-8-sig")

# 결과 확인용 표: 각 세트에 성과 유형이 몇 개씩 들어갔는지
summary = pd.DataFrame({
    "전체": df["성과유형"].value_counts(),
    "Train": train_df["성과유형"].value_counts(),
    "Valid": valid_df["성과유형"].value_counts(),
})
summary.loc["합계"] = summary.sum()
print(summary)
print("\n겹치는 id 개수:", len(set(train_df["id"]) & set(valid_df["id"])))
