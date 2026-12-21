# 여러 파일에서 같이 쓰는 부분 (데이터 불러오기, 글 → 숫자 → 분류기 Pipeline)
# compare_models.py 를 import 하면 그 파일이 통째로 다시 실행돼 scoreboard.csv 에 줄이 또 붙으므로,
# 같은 설정을 여기에 따로 둔다. (3차시 compare_models.py 와 똑같은 설정)
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from human_rule import join_text

RANDOM_STATE = 42
TYPES = ["예 찾기", "전수 확인", "논리 증명"]
INPUT_COLS = ["문제명", "설명"]


def load_split():
    """Train(train_split.csv)과 Valid(valid_split.csv)만 불러온다. Test 는 열지 않는다."""
    tr = pd.read_csv("data/train_split.csv", encoding="utf-8-sig")
    va = pd.read_csv("data/valid_split.csv", encoding="utf-8-sig")
    return tr[INPUT_COLS], tr["성과유형"], va[INPUT_COLS], va["성과유형"]


def text_model(clf):
    """글을 이어 붙이고 → TF-IDF(글자 2~3개 묶음)로 숫자로 바꾸고 → 분류기로 맞히는 Pipeline.
    단어 사전은 fit 할 때(=Train)만 만들어진다."""
    return Pipeline([
        ("글합치기", FunctionTransformer(join_text)),
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3))),
        ("분류기", clf),
    ])
