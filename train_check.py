import pandas as pd
from preprocess import MissingOutlierHandler, TEXT_COLS, CAT_COLS, NUM_COLS
tr = pd.read_csv("data/train_split.csv", encoding="utf-8-sig")
va = pd.read_csv("data/valid_split.csv", encoding="utf-8-sig")

h = MissingOutlierHandler().fit(tr[TEXT_COLS + CAT_COLS + NUM_COLS])
print("Train 값과 같은가:", h.year_median_ == tr["연도"].median(),
      h.year_min_ == tr["연도"].min(), h.year_max_ == tr["연도"].max())
both = pd.concat([tr, va])
print("Train+Valid로 구했다면:", both["연도"].median(), both["연도"].min(), both["연도"].max())