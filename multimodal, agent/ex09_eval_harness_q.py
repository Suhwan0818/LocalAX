"""ex09 평가 하네스: 과업셋, 러너, 채점기, 반복 실행 (M11 실습 2)

학습 목표
- 과업셋(data/tasks_m11.json, 20건)을 과업마다 k = 3번 실행하고 결과와 상태로 채점
- 같은 결과표에서 pass@1, pass@k, pass^k를 계산해 세 값이 어떻게 갈리는지 확인
- 과업당 비용과 지연 p50, p95를 함께 뽑아 한 표(요약)로 남김

TODO (q에서 비우는 함수 2개, 러너, 채점, 요약 지표, pass^k 조합식, 저장은 제공)
- TODO(1) pass_metrics: 과업별 성공 여부에서 pass@1, pass@k, pass^k 계산
- TODO(2) cost_per_task: 과업당 비용 = 입력 토큰 합 × 입력 단가 + 출력 토큰 합 × 출력 단가
- --self-test는 TODO(1), (2)와 제공 함수 pass_hat_k만 씀 → GPU 없이 덱의 예 숫자와 먼저 대조

- 기호
  과업(task): 평가 문항 하나 (질문, 기대 답, 꼭 써야 할 도구, 쓰면 안 되는 도구, 스텝 한도)
  시행: 과업 하나를 한 번 실행한 것
  k: 과업 하나의 반복 수 (--k, 기본 3)
  pass@1: 성공한 시행 수 ÷ 전체 시행 수
  pass@k: k번 가운데 한 번이라도 성공한 과업 수 ÷ 과업 수
  pass^k: k번 모두 성공한 과업 수 ÷ 과업 수
  n: 과업 하나의 시행 수 (기본 실행은 n = k)
  c: n번 가운데 성공한 수
  j: pass^j에서 함께 고르는 시행 수 (1~n)
  C(a, b): a개 가운데 b개를 고르는 방법의 수 (조합)
  in_tok, out_tok: 시행 하나의 입력 토큰 합, 출력 토큰 합
  USD: 미국 달러
  단가: 가정값, 토큰 100만 개당 입력 0.10 USD, 출력 0.40 USD
  p50, p95: 시행 시간을 크기 순으로 세웠을 때 50%, 95% 자리의 값
  seed: 난수의 출발값 (반복 r의 seed = 100 + r)
  temperature: 답의 무작위 정도 (이 실습은 0.7)
  tag: 결과 파일 이름에 붙이는 이름표 (기본 baseline)
실행: pyc ex09_eval_harness_q.py   (LLM 서버를 켬, 과업 20건 × 3번)
      pyc ex09_eval_harness_q.py --k 3 --tag baseline
      pyc ex09_eval_harness_q.py --self-test   (GPU 없이 손계산 대조)
산출: results/ex09_rows_<tag>.csv, results/ex09_summary_<tag>.json
"""

import argparse
import math

import axlab_common as ax
import harness_common as harness
import serving_utils

BASE_SEED = 100   # 반복 r의 seed = 100 + r (ex10이 같은 seed로 변경 후를 잼)


def pass_metrics(by_task):
    """과업별 성공 여부 리스트에서 pass@1, pass@k, pass^k를 계산.

    입력: by_task: dict 과업 id → [그 과업 시행들의 성공 여부(True, False)]
    반환: dict {"pass@1", "pass@k", "pass^k"} (소수 셋째 자리까지)
    - 예: T1 O O O, T2 O O X, T3 O X X, T4 X X X
      pass@1 = 6 ÷ 12 = 0.5, pass@k = 3 ÷ 4 = 0.75, pass^k = 1 ÷ 4 = 0.25
    """
    # TODO(1): 과업별 성공 여부에서 pass@1, pass@k, pass^k 계산
    #   힌트: by_task = dict, 과업 id → 그 과업 시행들의 성공 여부 리스트
    #         예) {"T1": [True, True, True], "T2": [True, True, False],
    #              "T3": [True, False, False], "T4": [False, False, False]}
    #         by_task를 for로 돌면 과업 id(키)가 하나씩 나옴 → 그 과업의 성공 여부 리스트는 그 키로 by_task에서 꺼냄
    #         참인 것의 개수는 아래 pass_hat_k가 c를 세는 부분과 같은 꼴로 셈
    #         pass@1 = 성공한 시행 수 ÷ 전체 시행 수
    #         pass@k = 한 번이라도 성공한 과업 수 ÷ 과업 수
    #         pass^k = 모두 성공한 과업 수 ÷ 과업 수
    #   힌트: ① 아래 네 값을 0에서 셈
    #            전체 시행 수
    #            성공한 시행 수
    #            한 번이라도 성공한 과업 수
    #            모두 성공한 과업 수
    #   힌트: ② by_task의 과업을 하나씩 돌며 아래를 함
    #            그 과업의 성공 여부 리스트에서 참인 것의 개수(이 과업의 성공 수)를 셈
    #            전체 시행 수에 리스트 길이를, 성공한 시행 수에 이 과업의 성공 수를 더함
    #            이 과업의 성공 수가 0보다 크면 한 번이라도 성공한 과업 수에 1을 더함
    #            이 과업의 성공 수가 리스트 길이와 같으면 모두 성공한 과업 수에 1을 더함
    #   힌트: ③ 과업 수는 by_task의 길이, 키가 아래와 같은 dict를 return (키는 글자 그대로, 모두 소수 셋째 자리까지)
    #            "pass@1"은 성공한 시행 수 ÷ 전체 시행 수
    #            "pass@k"는 한 번이라도 성공한 과업 수 ÷ 과업 수
    #            "pass^k"는 모두 성공한 과업 수 ÷ 과업 수
    #   힌트: pass@1만 시행 수로 나누고, pass@k와 pass^k는 과업 수로 나눔
    #   힌트: --self-test에서 6 ÷ 12 = 0.5, 3 ÷ 4 = 0.75, 1 ÷ 4 = 0.25
    trials = 0          # 전체 시행 수
    successes = 0       # 성공한 시행 수
    any_pass = 0        # 한 번이라도 성공한 과업 수
    all_pass = 0        # 모두 성공한 과업 수
    for task_id in by_task:
        passes = by_task[task_id]
        c = 0
        for passed in passes:
            if passed:
                c = c + 1
        trials = trials + len(passes)
        successes = successes + c
        if c > 0:
            any_pass = any_pass + 1
        if c == len(passes):
            all_pass = all_pass + 1
    n_tasks = len(by_task)
    return {"pass@1": round(successes / trials, 3),     # 시행 수로 나눔
            "pass@k": round(any_pass / n_tasks, 3),     # 과업 수로 나눔
            "pass^k": round(all_pass / n_tasks, 3)}


def cost_per_task(rows):
    """과업당 비용(시행 하나의 평균 비용, USD).

    입력: rows: 결과표(행마다 in_tok, out_tok이 있음)
    반환: (입력 토큰 합 × 입력 단가 + 출력 토큰 합 × 출력 단가) ÷ 시행 수 (소수 일곱째 자리까지)
    - 입력 단가 harness.PRICE_IN = 0.10 ÷ 10 ** 6, 출력 단가 harness.PRICE_OUT = 0.40 ÷ 10 ** 6
    """
    # TODO(2): 과업당 비용 = 입력 토큰 합 × 입력 단가 + 출력 토큰 합 × 출력 단가
    #   힌트: rows = 결과표 (행 dict의 리스트, 행 하나 = 시행 하나)
    #         row["in_tok"] = 그 시행의 입력 토큰 합
    #         row["out_tok"] = 그 시행의 출력 토큰 합
    #         harness.PRICE_IN = 입력 단가 (0.10 ÷ 10 ** 6 USD)
    #         harness.PRICE_OUT = 출력 단가 (0.40 ÷ 10 ** 6 USD)
    #   힌트: ① 입력 토큰 합과 출력 토큰 합을 0에서 셈
    #         ② rows의 행을 하나씩 돌며 in_tok과 out_tok을 각각 더함
    #         ③ 전체 비용 = 입력 토큰 합 × 입력 단가 + 출력 토큰 합 × 출력 단가
    #         ④ 전체 비용 ÷ 시행 수를 return (소수 일곱째 자리까지)
    #   힌트: 과업당 비용 = 시행 하나의 평균 비용 → 전체 비용을 시행 수(rows의 길이)로 나눔
    #   힌트: --self-test에서 2,000 × 0.10 ÷ 10^6 + 100 × 0.40 ÷ 10^6 = 0.00024
    in_total = 0
    out_total = 0
    for row in rows:
        in_total = in_total + row["in_tok"]
        out_total = out_total + row["out_tok"]
    cost = in_total * harness.PRICE_IN + out_total * harness.PRICE_OUT
    return round(cost / len(rows), 7)   # 시행 하나의 평균 비용


def pass_hat_k(by_task, j):
    """pass^j: 과업마다 n번 중 j번을 골랐을 때 고른 j번이 모두 성공일 비율의 과업 평균.

    입력
      by_task: dict 과업 id → [성공 여부 리스트]
      j: 함께 고르는 시행 수 (1 ≤ j ≤ n)
    반환: 0~1 실수
    - 과업마다 C(c, j) ÷ C(n, j)
      C(n, j): n번 가운데 j번을 고르는 방법의 수
      C(c, j): 그 가운데 고른 j번이 모두 성공인 방법의 수 (성공 c번 가운데 j번을 고름)
    - 예: O O O X X (n = 5, c = 3)
      j = 1 → C(3, 1) ÷ C(5, 1) = 3 ÷ 5 = 0.6
      j = 2 → C(3, 2) ÷ C(5, 2) = 3 ÷ 10 = 0.3
      j = 3 → C(3, 3) ÷ C(5, 3) = 1 ÷ 10 = 0.1
    - j = n이면 '모두 성공했으면 1, 아니면 0' → pass_metrics의 pass^k와 같은 값
    - j = 1이면 c ÷ n → 과업마다 반복 수가 같을 때 pass@1과 같은 값
    """
    total = 0.0
    for task_id in by_task:                             # dict를 for로 돌면 키(과업 id)가 하나씩 나옴
        passes = by_task[task_id]                       # 그 키의 값 = 그 과업의 성공 여부 리스트
        n = len(passes)
        c = 0
        for passed in passes:
            if passed:
                c = c + 1
        # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
        assert n >= j, "pass^j는 시행 수 n이 j 이상일 때만 계산"
        total = total + math.comb(c, j) / math.comb(n, j)   # math.comb(a, b) = C(a, b)
    return total / len(by_task)


def self_test():
    """덱의 예 숫자로 TODO(1), (2)와 pass_hat_k를 확인(GPU 불필요).

    입력: 없음
    반환: 없음
    """
    by_task = {"T1": [True, True, True], "T2": [True, True, False],
               "T3": [True, False, False], "T4": [False, False, False]}
    metrics = pass_metrics(by_task)                     # TODO(1)
    print("과업 4개 × 3번:", metrics, "(손계산 6 ÷ 12, 3 ÷ 4, 1 ÷ 4)")
    assert metrics["pass@1"] == 0.5, "pass@1 = 6 ÷ 12 = 0.5"
    assert metrics["pass@k"] == 0.75, "pass@k = 3 ÷ 4 = 0.75"
    assert metrics["pass^k"] == 0.25, "pass^k = 1 ÷ 4 = 0.25"
    rows = []
    for task_id in by_task:                             # 같은 예를 결과표 꼴로 바꿔 TODO(2)에 넘김
        for rep in range(3):
            rows.append({"task_id": task_id, "pass": by_task[task_id][rep],
                         "in_tok": 2000, "out_tok": 100})
    cost = cost_per_task(rows)                          # TODO(2)
    print("과업당 비용:", cost, "USD (손계산 2,000 × 0.10 ÷ 10^6 + 100 × 0.40 ÷ 10^6 = 0.00024)")
    assert abs(cost - 0.00024) < 0.0000001, "과업당 비용 = 0.0002 + 0.00004 = 0.00024"
    example = {"T": [True, True, True, False, False]}   # O O O X X
    values = []
    for j in [1, 2, 3]:
        values.append(round(pass_hat_k(example, j), 3))
    print("O O O X X의 pass^1, pass^2, pass^3:", values, "(손계산 0.6, 0.3, 0.1)")
    assert values == [0.6, 0.3, 0.1], "C(3, j) ÷ C(5, j)"
    print("[PASS] ex09 (self-test)")


# ---------- wrapper 이름표 ----------
# 실제 동작
#   setup_: 준비
#   run_: 실행
#   save_: 저장
# 디버깅, 로그
#   debug_: 검증
#   log_: 화면 출력
def main():
    """서버 켜기 → 과업 전체 × k번 → 지표 → 저장 → 검증.

    입력: 없음
    반환: 없음
    """
    args = setup_args()
    if args.self_test:
        self_test()
        return
    tasks = harness.load_tasks()
    server = serving_utils.start_llm_server("ex09_llm.log")
    serving_utils.chat(server["base_url"], [{"role": "user", "content": "hi"}], 4)   # 준비 호출
    rows = harness.run_suite(server["base_url"], tasks, args.k, BASE_SEED)
    serving_utils.stop_server(server)
    summary = run_summary(rows)
    log_summary(summary)
    save_results(rows, summary, args.tag)
    debug_check(rows, summary, len(tasks), args.k)


def setup_args():
    """실행 인자 읽기: --k(반복 수), --tag(파일 이름표), --self-test.

    입력: 없음
    반환: 실행 인자 (args.k, args.tag, args.self_test)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--tag", default="baseline")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def run_summary(rows):
    """결과표에서 요약 지표를 모음.

    입력: rows: 결과표
    반환: 요약 dict
    - harness.summarize의 지표에 TODO(1), (2)로 다시 계산한 값을 더함
    """
    summary = harness.summarize(rows)
    by_task = harness.passes_by_task(rows)          # 과업 id → [성공 여부, …]
    summary["my_pass"] = pass_metrics(by_task)      # TODO(1)
    summary["my_cost_per_task_usd"] = cost_per_task(rows)   # TODO(2)
    n_llm_calls = 0                                 # LLM 호출 수 = 시행마다 스텝 수의 합
    for row in rows:
        n_llm_calls = n_llm_calls + row["steps"]
    summary["n_llm_calls"] = n_llm_calls
    return summary


def log_summary(summary):
    """요약을 화면에 출력.

    입력: summary: run_summary의 결과
    반환: 없음
    """
    print("\n[요약]")
    for key in summary:
        print(f"  {key}: {summary[key]}")


def save_results(rows, summary, tag):
    """결과표(CSV)와 요약(JSON)을 저장.

    입력: rows: 결과표, summary: 요약 dict, tag: 파일 이름표
    반환: 없음
    """
    harness.save_rows(rows, ax.result_path(f"ex09_rows_{tag}.csv"))
    ax.save_json(summary, ax.result_path(f"ex09_summary_{tag}.json"))
    print("저장:", ax.result_path(f"ex09_rows_{tag}.csv"),
          ax.result_path(f"ex09_summary_{tag}.json"))


def debug_check(rows, summary, n_tasks, k):
    """결과표의 꼴과 지표가 식과 맞는지 확인 → [PASS].

    입력: rows: 결과표, summary: 요약 dict, n_tasks: 과업 수, k: 반복 수
    반환: 없음
    - temperature 0.7이라 성공률은 실행마다 달라질 수 있음 → 값이 아니라 꼴과 식을 확인
    """
    assert len(rows) == n_tasks * k, "결과표 행 수 = 과업 수 × k"
    for name in harness.ROW_COLUMNS:
        assert name in rows[0], "결과표 열: " + name
    for key in ["pass@1", "pass@k", "pass^k"]:
        assert summary["my_pass"][key] == summary[key], "TODO(1)과 summarize의 " + key
    gap = abs(summary["my_cost_per_task_usd"] - summary["cost_per_task_usd"])
    assert gap < 0.0000002, "TODO(2)와 summarize의 과업당 비용"
    assert summary["pass^k"] <= summary["pass@1"], "pass^k ≤ pass@1"
    assert summary["pass@1"] <= summary["pass@k"], "pass@1 ≤ pass@k"
    print("[PASS] ex09")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
