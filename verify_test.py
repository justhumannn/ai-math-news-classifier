# 5차시 — AI(final_test.py)가 낸 Test 숫자 3개를 다른 방법으로 다시 계산하기
# ------------------------------------------------------------
# 다시 확인하는 숫자: ① 정확도  ② macro F1  ③ 전수 확인 재현율
# 다른 방법이란?
#   - 모델도, scikit-learn 채점 함수도 쓰지 않는다.
#   - figures/final_test_predictions.csv (글마다 '정답'과 '예측'만 적힌 표)를 읽어서
#     손으로 세듯이 개수를 세고, 공식에 직접 넣어 계산한다.
#   - 그리고 scoreboard.csv 에 적힌 test 줄의 숫자와 비교한다.
# 공식
#   정확도   = 맞힌 개수 ÷ 전체 개수
#   정밀도   = (그 유형이라고 말해서 맞은 개수) ÷ (그 유형이라고 말한 개수)
#   재현율   = (그 유형이라고 말해서 맞은 개수) ÷ (진짜 그 유형인 개수)
#   F1       = 2 × 정밀도 × 재현율 ÷ (정밀도 + 재현율)
#   macro F1 = 세 유형 F1 의 단순 평균 (유형마다 글 수가 달라도 똑같이 1/3씩)
# ------------------------------------------------------------
import csv

TYPES = ["예 찾기", "전수 확인", "논리 증명"]

with open("figures/final_test_predictions.csv", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

# 1) 표를 한 줄씩 보며 개수 세기
total = len(rows)
correct = 0
said = {t: 0 for t in TYPES}       # 모델이 그 유형이라고 말한 개수
real = {t: 0 for t in TYPES}       # 진짜 그 유형인 개수
hit = {t: 0 for t in TYPES}        # 그 유형이라고 말했고 진짜 맞은 개수
for r in rows:
    real[r["정답"]] += 1
    said[r["예측"]] += 1
    if r["정답"] == r["예측"]:
        correct += 1
        hit[r["정답"]] += 1

print(f"[개수 세기] 전체 {total}개, 맞힌 개수 {correct}개")
print(f"{'유형':<8}{'진짜 개수':>8}{'말한 개수':>8}{'맞은 개수':>8}{'정밀도':>8}{'재현율':>8}{'F1':>8}")
f1 = {}
rec = {}
for t in TYPES:
    p = hit[t] / said[t] if said[t] else 0.0
    rec[t] = hit[t] / real[t] if real[t] else 0.0
    f1[t] = 2 * p * rec[t] / (p + rec[t]) if (p + rec[t]) else 0.0
    print(f"{t:<8}{real[t]:>10}{said[t]:>10}{hit[t]:>10}{p:>10.3f}{rec[t]:>10.3f}{f1[t]:>9.3f}")

mine = {
    "정확도": correct / total,
    "macro_F1": sum(f1.values()) / len(TYPES),
    "재현율_전수 확인": rec["전수 확인"],
}
print("\n[식으로 풀어 쓰기]")
print(f"  정확도           = {correct} ÷ {total} = {mine['정확도']:.3f}")
print(f"  macro F1         = ({' + '.join(f'{f1[t]:.3f}' for t in TYPES)}) ÷ 3 = {mine['macro_F1']:.3f}")
print(f"  전수 확인 재현율 = {hit['전수 확인']} ÷ {real['전수 확인']} = {mine['재현율_전수 확인']:.3f}")

# 2) scoreboard.csv 의 test 줄(AI 가 적은 숫자)과 비교
with open("scoreboard.csv", encoding="utf-8-sig") as f:
    board = [r for r in csv.DictReader(f) if r["평가"].startswith("test")]
ai = board[-1]
print(f"\n[비교] scoreboard.csv 의 test 줄: {ai['모델']} / {ai['평가']}")
all_ok = True
for key, val in mine.items():
    same = abs(float(ai[key]) - round(val, 3)) < 1e-9
    all_ok &= same
    print(f"  {key:<14} AI {float(ai[key]):.3f}  |  다시 계산 {val:.3f}  →  {'일치' if same else '다름!'}")
print("\n결론:", "세 숫자 모두 일치" if all_ok else "다른 숫자가 있음 — 확인 필요")
