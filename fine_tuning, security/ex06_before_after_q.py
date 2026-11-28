"""ex06 학습 전후 비교: 원래 모델과 원래 모델 + adapter_sft를 같은 문항, 같은 조건으로 (M13 실습 3)

학습 목표
- 같은 평가 티켓, 같은 생성 조건(늘 가장 확률 높은 토큰)으로 학습 전과 후를 잼
  - 도메인: 평가 티켓 → json_valid, category_acc, priority_acc, exact_acc
  - 일반: 일반 지식 20문항 정답률, 일반 글 PPL → 원래 알던 것을 잊었는지(망각)
- 두 모델을 함께 올리지 않음: 원래 모델 평가 → 내림 → 어댑터를 얹은 모델 평가
- 지표마다 전, 후, 변화를 표로 만들고, 정해 둔 규칙으로 판정 글을 남김
- 읽는 순서: 형식(json_valid) → 내용(category, priority) → 일반(정답률, PPL)
- 덱 상세본의 장: M13 '학습 사고 도감 · 평가·효과', M14 '망각(Catastrophic Forgetting) 측정 설계'

TODO (q에서 비우는 함수 2개, 평가, 저장, 화면 출력, 판정 확인은 제공)
- TODO(1) make_table: 지표마다 {metric, before, after, delta} 행 만들기 (delta = 후 − 전)
- TODO(2) verdict: 개선 폭과 망각 폭을 노이즈 폭(5%p)과 견주어 판정 글 만들기
- --self-test는 TODO(1), (2)를 작은 예로 먼저 확인 (GPU 불필요)

- 기호
  어댑터: LoRA로 학습한 가중치 묶음 (outputs/adapter_sft, ex05가 만듦)
  json_valid: 답이 JSON 객체로 읽힌 비율 (형식)
  category_acc, priority_acc: 범주, 우선순위가 맞은 비율 (내용)
  exact_acc: 범주와 우선순위가 둘 다 맞은 비율
  general_qa_acc: 일반 지식 20문항 정답률 (한 문항 = 5%p)
  general_ppl: 일반 글의 perplexity = exp(토큰당 평균 손실), 낮을수록 잘 예측
  delta: 후 − 전
  %p: 퍼센트포인트 (비율의 차이, 0.05 = 5%p)
  노이즈 폭(NOISE_PP): 이보다 작은 차이는 우연으로 봄 (0.05)
  개선 폭(gain): json_valid, category_acc, priority_acc의 변화 가운데 가장 큰 값
  망각 폭(forget): 일반 정답률의 하락 (전 − 후)
  n: 평가 티켓 수
실행: pyc ex06_before_after_q.py --self-test   (판정 규칙 대조, GPU 불필요)
      pyc ex06_before_after_q.py               (원래 모델과 어댑터를 차례로 평가)
      pyc ex06_before_after_q.py --n 40        (평가 티켓 앞 40건으로 평가)
산출: results/ex06_before_after.json
"""

import argparse
import os

import axlab_common as ax
import ticket_common as tickets
import train_common as train

METRICS = ["json_valid", "category_acc", "priority_acc", "exact_acc", "general_qa_acc",
           "general_ppl"]
NOISE_PP = 0.05     # 이보다 작은 차이는 우연으로 봄 (일반 20문항에서 한 문항 = 0.05)
PPL_JUMP = 1.5      # 일반 PPL이 이 배수보다 커지면 망각 의심


def make_table(before, after):
    """지표마다 전, 후, 변화를 한 행으로.

    입력
      before: 학습 전 지표 dict
      after: 학습 후 지표 dict
    반환: 행 dict의 리스트 (METRICS 순)
      {"metric": 이름, "before": 전, "after": 후, "delta": 후 − 전} (소수 넷째 자리까지)
    """
    # TODO(1): METRICS의 이름마다 전, 후, 변화(후 − 전)를 round(값, 4)로 한 행
    #   힌트: before, after = 학습 전, 학습 후 지표 dict (키는 METRICS의 이름)
    #         예) before["exact_acc"] = 0.1, after["exact_acc"] = 0.85 → delta 0.75
    #         round(값, 4) = 소수 넷째 자리까지 반올림한 값
    #   힌트: ① 행을 담을 빈 리스트를 만듦
    #         ② METRICS의 지표 이름을 하나씩 돌며 아래를 함
    #            키가 metric, before, after, delta인 dict를 만듦
    #              metric = 지표 이름
    #              before, after = 그 지표의 학습 전 값, 학습 후 값 (소수 넷째 자리까지)
    #              delta = 후 − 전 (소수 넷째 자리까지)
    #            그 dict를 리스트에 붙임
    #         ③ 다 돌면 그 리스트를 return
    #   힌트: 행의 순서는 METRICS의 순서
    #   힌트: --self-test가 exact_acc 0.1 → 0.85면 delta 0.75인지 확인
    rows = []
    for metric in METRICS:
        rows.append({"metric": metric,
                     "before": round(before[metric], 4),
                     "after": round(after[metric], 4),
                     "delta": round(after[metric] - before[metric], 4)})
    return rows


def verdict(before, after):
    """정해 둔 규칙으로 판정 글을 만듦.

    입력
      before: 학습 전 지표 dict
      after: 학습 후 지표 dict
    반환: 판정 글 리스트
    - 개선 폭 gain = json_valid, category_acc, priority_acc 변화 가운데 가장 큰 값
    - 망각 폭 forget = 학습 전 일반 정답률 − 학습 후 일반 정답률
    - 규칙 (위에서부터)
      gain > 0.05 이고 forget ≤ 0.05 → "채택 후보: 형식, 내용 개선 + 일반 정답률 유지"
      gain ≤ 0.05 → "개선 미미(노이즈 범위): seed를 바꿔 다시 학습하거나 데이터, 학습률 점검"
      forget > 0.05 → "망각 의심: 일반 정답률 X 하락" (위 두 줄과 함께 붙을 수 있음)
      학습 후 PPL > 학습 전 PPL × 1.5 → "일반 PPL 급등: 망각 의심"
    """
    # TODO(2): gain, forget을 계산하고 규칙에 맞는 글을 notes에 차례로 넣음
    #   힌트: before, after = 학습 전, 학습 후 지표 dict
    #         NOISE_PP = 노이즈 폭 0.05 (이보다 작은 차이는 우연으로 봄)
    #         PPL_JUMP = 1.5 (일반 PPL이 이 배수보다 커지면 망각 의심)
    #         max(a, b, c) = 셋 가운데 가장 큰 값
    #   힌트: ① 준비 — 판정 글을 담을 빈 리스트를 만듦
    #            개선 폭 = json_valid, category_acc, priority_acc의 변화(후 − 전) 가운데 가장 큰 값
    #            망각 폭 = general_qa_acc의 전 − 후
    #   힌트: ② 개선 판정 — if와 elif로 둘 가운데 하나만 고름
    #            개선 폭이 NOISE_PP보다 크고 망각 폭이 NOISE_PP 이하이면
    #              "채택 후보: 형식, 내용 개선 + 일반 정답률 유지"를 붙임 (글자 그대로)
    #            그렇지 않고 개선 폭이 NOISE_PP 이하이면
    #              "개선 미미(노이즈 범위): seed를 바꿔 다시 학습하거나 데이터, 학습률 점검"을 붙임 (글자 그대로)
    #   힌트: ③ 망각 판정 — ②와 따로 검사하는 if (②의 글과 함께 붙을 수 있음)
    #            망각 폭이 NOISE_PP보다 크면 f"망각 의심: 일반 정답률 {forget:.2f} 하락"을 붙임 (글자 그대로)
    #            ← :.2f = 소수 둘째 자리, {} 안에는 망각 폭을 넣음
    #   힌트: ④ PPL 판정 — 따로 검사하는 if
    #            학습 후 general_ppl이 학습 전 general_ppl × PPL_JUMP보다 크면
    #              "일반 PPL 급등: 망각 의심"을 붙임 (글자 그대로)
    #   힌트: ⑤ 네 검사가 끝나면 판정 글 리스트를 return (어느 if에도 넣지 않고 함수의 마지막 줄에 둠)
    #   힌트: 판정 글은 --self-test가 글자까지 견주므로 위에 적힌 그대로 씀
    #   힌트: --self-test가 아래 예로 확인
    #         채택
    #         개선 미미 + 망각 의심 + PPL 급등
    #         우선순위만 개선
    notes = []
    gain = max(after["json_valid"] - before["json_valid"],
               after["category_acc"] - before["category_acc"],
               after["priority_acc"] - before["priority_acc"])   # 가장 크게 오른 폭
    forget = before["general_qa_acc"] - after["general_qa_acc"]   # 일반 정답률이 떨어진 폭

    if gain > NOISE_PP and forget <= NOISE_PP:
        notes.append("채택 후보: 형식, 내용 개선 + 일반 정답률 유지")
    elif gain <= NOISE_PP:
        notes.append("개선 미미(노이즈 범위): seed를 바꿔 다시 학습하거나 데이터, 학습률 점검")
    if forget > NOISE_PP:
        notes.append(f"망각 의심: 일반 정답률 {forget:.2f} 하락")
    if after["general_ppl"] > before["general_ppl"] * PPL_JUMP:
        notes.append("일반 PPL 급등: 망각 의심")
    return notes


# ---------- --self-test: 작은 예와 대조 (GPU 없이) ----------
def self_test():
    """TODO(1), (2)를 작은 예로 확인.

    입력: 없음
    반환: 없음 (값이 다르면 assert에서 멈춤)
    """
    before = {"json_valid": 1.0, "category_acc": 0.65, "priority_acc": 0.25, "exact_acc": 0.1,
              "general_qa_acc": 0.7, "general_ppl": 18.0}
    good = {"json_valid": 1.0, "category_acc": 0.95, "priority_acc": 0.9, "exact_acc": 0.85,
            "general_qa_acc": 0.7, "general_ppl": 19.0}
    table = make_table(before, good)                     # TODO(1)
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    # 행 수를 먼저 봄 (행이 모자라면 아래 print의 table[3]이 IndexError로 멈춤)
    assert len(table) == len(METRICS), "지표마다 한 행이어야 함 (6행), return이 for 안에 들어가지 않았는지 확인"
    print("[self-test] TODO(1)", table[1], table[3])
    assert table[3]["metric"] == "exact_acc", "4번째 행은 exact_acc여야 함"
    assert table[3]["delta"] == 0.75, "0.85 − 0.1 = 0.75"
    assert table[5]["delta"] == 1.0, "PPL 19 − 18 = 1"
    print("[self-test] TODO(2) 개선:", verdict(before, good))   # TODO(2)
    assert verdict(before, good) == ["채택 후보: 형식, 내용 개선 + 일반 정답률 유지"], "채택"
    small = {"json_valid": 1.0, "category_acc": 0.68, "priority_acc": 0.27, "exact_acc": 0.12,
             "general_qa_acc": 0.6, "general_ppl": 30.0}
    notes = verdict(before, small)
    print("[self-test] TODO(2) 미미 + 망각:", notes)
    assert len(notes) == 3, "개선 미미, 망각 의심, PPL 급등 세 줄"
    assert notes[0].startswith("개선 미미"), "변화 0.03은 노이즈 폭 안"
    assert notes[1] == "망각 의심: 일반 정답률 0.10 하락", "0.7 − 0.6 = 0.10"
    priority_only = {"json_valid": 1.0, "category_acc": 0.65, "priority_acc": 0.5,
                     "exact_acc": 0.2, "general_qa_acc": 0.7, "general_ppl": 18.0}
    assert verdict(before, priority_only)[0].startswith("채택"), "우선순위만 올라도 개선"
    print("[PASS] ex06 self-test")


# ---------- 제공 함수 ----------
def evaluate(rows, adapter):
    """모델 하나를 올려 도메인과 일반 지표를 잼 → 내림.

    입력
      rows: 평가 티켓 dict의 리스트
      adapter: 어댑터 폴더 (""이면 원래 모델만)
    반환: 지표 dict (도메인 지표 + general_qa_acc, general_ppl)
    """
    tokenizer = train.load_tokenizer()
    model = train.load_model(train.BASE_MODEL, False, adapter)
    result = train.eval_domain(model, tokenizer, rows)
    general = train.eval_general(model, tokenizer)
    result["general_qa_acc"] = general["general_qa_acc"]
    result["general_ppl"] = general["general_ppl"]
    model = None
    train.free_gpu()                            # 다음 모델을 올리기 전에 GPU 메모리를 돌려줌
    return result


# ---------- wrapper 이름표 ----------
# 실제 동작
#   setup_: 준비
#   run_: 실행
#   save_: 저장
# 디버깅, 로그
#   debug_: 검증
#   log_: 화면 출력
def main():
    """실행 인자에 따라 self-test만, 또는 학습 전후 평가.

    입력: 없음 (실행 인자는 setup_args가 읽음)
    반환: 없음
    """
    args = setup_args()
    self_test()                                 # 모델을 올리기 전에 TODO(1), (2)부터 확인
    if args.self_test:
        return
    rows = setup_rows(args.n)
    adapter = ax.output_path("adapter_sft")     # ex05 기본 실행이 만든 어댑터
    ready = setup_adapter(adapter)
    if not ready:
        return
    print("[1/2] 원래 모델 평가")
    before = evaluate(rows, "")
    print("[2/2] 어댑터를 얹은 모델 평가")
    after = evaluate(rows, adapter)
    table = make_table(before, after)           # TODO(1)
    notes = verdict(before, after)              # TODO(2)
    save_result(before, after, table, notes)
    log_table(table, notes)
    debug_check(table, notes, before, after)


def setup_args():
    """실행 인자 읽기: --n(평가 건수, 0 = 전부), --self-test.

    입력: 없음
    반환: 실행 인자
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=0)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def setup_rows(n):
    """평가 티켓을 읽음.

    입력: n: 앞에서 몇 건 쓸지 (0이면 전부)
    반환: 티켓 dict의 리스트
    """
    rows = tickets.load_split("test")
    if n > 0:
        rows = rows[:n]                         # [:n] = 앞에서 n개
    assert len(rows) > 0, "평가 티켓이 없음"
    for key in ["ticket", "category", "priority"]:
        assert key in rows[0], "평가 티켓에 " + key + " 키가 없음"
    return rows


def setup_adapter(adapter):
    """어댑터 폴더가 있는지 확인.

    입력: adapter: 어댑터 폴더
    반환: 있으면 True, 없으면 안내를 보이고 False
    """
    if os.path.exists(adapter):
        return True
    print(f"[안내] 어댑터가 없음: {adapter}")
    print("조치: pyc ex05_qlora_train_q.py 를 먼저 실행해 outputs/adapter_sft를 만듦")
    return False


def save_result(before, after, table, notes):
    """결과를 results/ex06_before_after.json에 저장.

    입력: before, after, table, notes: 앞 단계의 결과
    반환: 없음
    """
    result = {"before": before, "after": after, "table": table, "verdict": notes}
    ax.save_json(result, ax.result_path("ex06_before_after.json"))


def log_table(table, notes):
    """전후 표와 판정을 화면에 보임.

    입력: table, notes: 앞 단계의 결과
    반환: 없음
    """
    print("\n지표            | 학습 전 | 학습 후 | 변화")
    for row in table:
        # {:<15} = 왼쪽 맞춤 15칸, {:7.3f} = 7칸에 소수 셋째 자리, {:+.3f} = 부호를 붙여 소수 셋째 자리
        print(f"{row['metric']:<15} | {row['before']:7.3f} | {row['after']:7.3f} | "
              f"{row['delta']:+.3f}")
    for note in notes:
        print("판정:", note)


def debug_check(table, notes, before, after):
    """결과 확인 → [PASS] 출력.

    입력: table, notes, before, after: 앞 단계의 결과
    반환: 없음 (기준에 맞지 않으면 assert에서 멈춤)
    - 꼴: 지표 6행, 판정 글 1줄 이상
    - 실측에서 성립한 방향만 판정: 학습 뒤 exact_acc가 노이즈 폭보다 크게 오름
    """
    assert len(table) == len(METRICS), "지표 6행"
    assert len(notes) >= 1, "판정 글이 없음"
    assert after["exact_acc"] - before["exact_acc"] > NOISE_PP, "학습 뒤 exact_acc가 오르지 않음"
    print(f"산출: {ax.result_path('ex06_before_after.json')}")
    print("[PASS] ex06")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
