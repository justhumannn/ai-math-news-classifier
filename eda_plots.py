# 탐색 그래프 2개 그리기
# - Train(train_split.csv)만 사용한다. Valid와 Test는 보지 않는다.
# - 그래프 ① 성과 유형별 개수: 정답 라벨이 고르게 있는지(불균형) 확인
# - 그래프 ② 연도 구간별 성과 유형: 시대에 따라 어떤 유형의 성과가 많은지 확인

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 화면 없이 그림 파일로만 저장
import matplotlib.pyplot as plt
import pandas as pd

# 한글이 네모로 깨지지 않도록 맥 기본 한글 글꼴을 쓴다
plt.rcParams["font.family"] = "Apple SD Gothic Neo"
plt.rcParams["axes.unicode_minus"] = False

DATA = Path("data/train_split.csv")
OUT = Path("figures")
OUT.mkdir(exist_ok=True)

# 성과 유형 순서와 색을 고정한다 (두 그래프에서 같은 유형은 같은 색)
TYPES = ["예 찾기", "논리 증명", "전수 확인"]
COLORS = {"예 찾기": "#257de0", "논리 증명": "#f47230", "전수 확인": "#00b894"}
TEXT = "#191919"
SUB = "#666666"
GRID = "#e5e5e5"


def tidy_axes(ax):
    """눈금선과 테두리를 옅게 해서 막대가 잘 보이게 한다."""
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(SUB)
    ax.tick_params(colors=SUB, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


df = pd.read_csv(DATA)
print(f"Train 행 수: {len(df)}")

# ---------------- 그래프 ① 성과 유형별 개수 ----------------
counts = df["성과유형"].value_counts().reindex(TYPES)
fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
bars = ax.bar(TYPES, counts.values, color=[COLORS[t] for t in TYPES], width=0.55)
for bar, n in zip(bars, counts.values):
    # 막대 위에 개수와 비율을 직접 적는다
    ax.text(bar.get_x() + bar.get_width() / 2, n + 0.8,
            f"{n}개 ({n / len(df):.0%})", ha="center", va="bottom", color=TEXT, fontsize=11)
ax.set_title(f"① Train의 성과 유형별 개수 (총 {len(df)}개)", loc="left", color=TEXT, fontsize=13, pad=12)
ax.set_ylabel("성과 소개 글 수", color=SUB)
ax.set_ylim(0, counts.max() * 1.18)
tidy_axes(ax)
fig.tight_layout()
fig.savefig(OUT / "eda1_type_counts.png")
plt.close(fig)
print("성과 유형별 개수:\n", counts.to_string())

# ---------------- 그래프 ② 연도 구간별 성과 유형 ----------------
# 최근 AI 뉴스가 많으므로 2020년 이후는 1년 단위로 자세히 나눈다
bins = [0, 1999, 2019, 2023, 2024, 2025, 2026]
names = ["~1999", "2000~2019", "2020~2023", "2024", "2025", "2026"]
df["연도구간"] = pd.cut(df["연도"], bins=bins, labels=names)
table = pd.crosstab(df["연도구간"], df["성과유형"]).reindex(columns=TYPES, fill_value=0)

fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
bottom = pd.Series(0, index=table.index)
for t in TYPES:
    vals = table[t]
    # edgecolor를 흰색으로 줘서 쌓인 칸 사이에 얇은 틈을 만든다
    ax.bar(names, vals.values, bottom=bottom.values, color=COLORS[t],
           edgecolor="white", linewidth=1.5, width=0.6, label=t)
    for i, v in enumerate(vals.values):
        if v >= 2:  # 너무 작은 칸에는 숫자를 쓰지 않는다
            ax.text(i, bottom.iloc[i] + v / 2, str(v), ha="center", va="center",
                    color="white", fontsize=10, fontweight="bold")
    bottom += vals
for i, total in enumerate(bottom.values):
    ax.text(i, total + 0.4, f"합 {total}", ha="center", va="bottom", color=SUB, fontsize=9)
ax.set_title("② 연도 구간별 성과 유형 (Train)", loc="left", color=TEXT, fontsize=13, pad=12)
ax.set_ylabel("성과 소개 글 수", color=SUB)
ax.set_ylim(0, bottom.max() * 1.15)
ax.legend(frameon=False, loc="upper left", ncols=3, labelcolor=TEXT)
tidy_axes(ax)
fig.tight_layout()
fig.savefig(OUT / "eda2_year_by_type.png")
plt.close(fig)
print("연도 구간별 성과 유형:\n", table.to_string())
