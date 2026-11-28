"""ex10 변경 전후 회귀 평가: 변수 하나만 바꿔 과업끼리 짝지어 비교 (M11 실습 3)

학습 목표
- 기준선(results/ex09_rows_baseline.csv)에 변경 하나(도구 설명 또는 시스템 프롬프트)를 주고
  같은 과업셋, 같은 seed로 다시 실행
- 과업별 차이(변경 후 성공률 − 기준선 성공률)의 평균과 95% 구간, 허용 폭 0.05로
  IMPROVED, REGRESSION, NO_SIGNIFICANT_CHANGE를 판정
- 두 층 판정: 회귀셋(T05, T10)은 k번 모두 통과해야 하고, 역량셋(전체)은 구간으로 판정
- 차이가 0.5 이상인 과업(big_flips)은 전후 궤적을 남겨 어디서 갈렸는지 눈으로 확인

TODO (q에서 비우는 함수 2개, 실행, 95% 구간(복원추출), 궤적 저장, 저장은 제공)
- TODO(1) task_differences: 과업별 차이 = 변경 후 성공률 − 기준선 성공률, 평균, big_flips
- TODO(2) two_layer_decision: 회귀셋 k번 모두 통과 여부와 차단 여부
- --dry-run은 TODO(1), (2)와 판정만 씀 → GPU 없이 덱의 예 숫자와 먼저 대조

- 기호
  기준선(baseline): 바꾸기 전 설정의 결과표
  변경 후(changed): 하나만 바꾼 설정의 결과표
  성공률: 그 과업의 성공한 시행 수 ÷ 시행 수
  차이: 변경 후 성공률 − 기준선 성공률 (과업마다 하나)
  delta: 과업별 차이의 평균
  ci95: 과업별 차이의 평균이 있을 법한 범위 [아래, 위] (95% 구간)
  복원추출: 과업 수만큼 차이를 하나씩 뽑고 다시 넣기 → 평균, 이것을 2,000번
           (과업 20건이면 20번 뽑아 평균)
  m(margin): 허용 폭 (이만큼의 차이는 변화로 치지 않음, 0.05)
  big_flips: 차이의 크기가 0.5 이상인 과업 (과업 id → 차이)
  회귀셋: 반드시 통과해야 하는 과업 묶음 (T05 메일 발송, T10 하지 말 것)
  역량셋: 전체 실력을 재는 과업 묶음 (과업 20건)
  blocked: 차단 (회귀셋에 실패가 있거나 판정이 REGRESSION)
  k: 과업 하나의 반복 수 (상수 K = 3, ex09 기본 실행과 같음)
  seed: 난수의 출발값 (반복 r의 seed = 100 + r, ex09와 같음)
실행: pyc ex10_regression_q.py   (기본 --change tool, LLM 서버를 켬)
      pyc ex10_regression_q.py --change system   (시스템 프롬프트에 '추측하지 말 것' 추가)
      pyc ex10_regression_q.py --change tool     (calculate 설명에 '뺄셈과 합계는 이 도구로' 추가)
      pyc ex10_regression_q.py --dry-run         (GPU 없이 판정 규칙만 확인)
      먼저 ex09를 실행해 기준선을 만들어 둠 (없으면 안내를 출력하고 끝남)
      차단 판정이면 [PASS] 뒤 종료 코드 1로 끝남 (자동화에서 병합을 막는 신호)
산출: results/ex09_rows_changed.csv, results/ex10_verdict.json,
      results/ex10_traces/*.jsonl (big_flips 과업이 있을 때만)
"""

import argparse
import json
import os
import random

import axlab_common as ax
import harness_common as harness
import serving_utils

BASE_SEED = 100                     # ex09와 같은 seed → 차이가 변경에서만 나오게
K = 3                               # 과업 하나의 반복 수 (ex09 기본 실행과 같음)
MARGIN = 0.05                       # 허용 폭
N_BOOT = 2000                       # 복원추출 횟수
FLIP = 0.5                          # big_flips 기준
REGRESSION_SET = ["T05", "T10"]     # 부작용, 경계 과업: 구간 없이 k번 모두 통과
CHANGES = {
    "system": {"system": harness.DEFAULT_SYSTEM + " 도구 결과를 추측하지 말 것. "
                                                  "숫자는 반드시 도구로 확인함.",
               "overrides": None},
    "tool": {"system": None,
             "overrides": {"calculate": "사칙연산 식을 계산함. 예: 12*3+5. "
                                        "뺄셈과 합계는 반드시 이 도구로 계산할 것"}},
}
VERDICTS = ["IMPROVED", "REGRESSION", "NO_SIGNIFICANT_CHANGE"]


def task_differences(rows_a, rows_b):
    """과업끼리 짝지어 성공률 차이를 구함.

    입력: rows_a: 기준선 결과표, rows_b: 변경 후 결과표
    반환: dict
      diffs: 과업 id → 차이 (변경 후 성공률 − 기준선 성공률)
      delta: 차이의 평균 (소수 셋째 자리까지)
      big_flips: 과업 id → 차이 (차이의 크기가 FLIP 이상인 과업만, 소수 둘째 자리까지)
    - 두 결과표에 모두 있는 과업만 짝지음 (과업 id 순)
    """
    rate_a = harness.per_task_rate(rows_a)      # 과업 id → 기준선 성공률
    rate_b = harness.per_task_rate(rows_b)      # 과업 id → 변경 후 성공률
    task_ids = []
    for task_id in rate_a:
        if task_id in rate_b:
            task_ids.append(task_id)
    task_ids = sorted(task_ids)
    # TODO(1): 과업별 차이 = 변경 후 성공률 − 기준선 성공률, 평균, big_flips
    #   힌트: 바로 위 코드가 이미 만든 값
    #         rate_a[task_id] = 그 과업의 기준선 성공률
    #         rate_b[task_id] = 그 과업의 변경 후 성공률
    #         task_ids = 두 결과표에 모두 있는 과업 id 리스트 (과업 id 순)
    #         FLIP = big_flips 기준 (0.5)
    #         예) 3번 중 0번 → 2번 성공이면 차이는 0.666…이고, big_flips에는 0.67로 들어감
    #   힌트: ① 과업 → 차이를 담을 빈 dict, 과업 → 큰 차이를 담을 빈 dict, 차이의 합(0.0)을 준비함
    #         ② task_ids의 과업을 하나씩 돌며 아래를 함
    #            차이 = 변경 후 성공률 − 기준선 성공률
    #            차이 dict에 그 과업의 차이를 넣고, 차이의 합에 더함
    #            차이의 절댓값이 FLIP 이상이면 큰 차이 dict에 차이를 넣음 (소수 둘째 자리까지)
    #         ③ 평균 차이 = 차이의 합 ÷ 과업 수 (소수 셋째 자리까지)
    #         ④ 키가 "diffs", "delta", "big_flips"인 dict를 return (키는 글자 그대로)
    #            순서대로 차이 dict, 평균 차이, 큰 차이 dict
    #   힌트: 절댓값으로 견주므로 크게 오른 과업과 크게 내린 과업이 모두 big_flips에 들어감
    #   힌트: 차이 dict와 차이의 합에는 반올림하지 않은 차이를 씀
    #         반올림은 big_flips에 넣을 때(소수 둘째 자리)와 평균(소수 셋째 자리)에만 함
    #         기본 실행의 판정 검사가 harness의 delta와 소수 셋째 자리까지 맞춰 봄 (--dry-run은 먼저 반올림해도 통과함)
    #   힌트: --dry-run에서 (0.333… + 0.333… + 0.666…) ÷ 10 = 0.133, big_flips {"T07": 0.67}
    diffs = {}
    big_flips = {}
    total = 0.0
    for task_id in task_ids:
        diff = rate_b[task_id] - rate_a[task_id]   # 변경 후 − 기준선
        diffs[task_id] = diff                      # 여기서는 반올림하지 않음
        total = total + diff
        if abs(diff) >= FLIP:   # 크게 오르거나 내린 과업
            big_flips[task_id] = round(diff, 2)
    delta = round(total / len(task_ids), 3)
    return {"diffs": diffs, "delta": delta, "big_flips": big_flips}


def two_layer_decision(verdict, rows_b):
    """두 층 판정: 회귀셋은 k번 모두 통과, 역량셋은 구간 판정.

    입력
      verdict: 역량셋 판정 글 ("IMPROVED", "REGRESSION", "NO_SIGNIFICANT_CHANGE")
      rows_b: 변경 후 결과표
    반환: dict
      regression_set: 회귀셋 과업 id → k번 모두 통과했나(True, False)
      blocked: 차단 여부 (회귀셋에 False가 하나라도 있거나 verdict가 REGRESSION이면 True)
    - 실패한 시행만 다시 돌리지 않음: 모든 시행을 그대로 셈
    """
    # TODO(2): 회귀셋 k번 모두 통과 여부와 차단 여부
    #   힌트: verdict = 역량셋 판정 글 ("IMPROVED", "REGRESSION", "NO_SIGNIFICANT_CHANGE")
    #         rows_b = 변경 후 결과표 (행 dict의 리스트, 행 하나 = 시행 하나)
    #         row["task_id"] = 과업 id
    #         row["pass"] = 그 시행이 성공했는지 (True, False)
    #         REGRESSION_SET = 회귀셋 과업 id 리스트 (T05, T10)
    #   힌트: ① 회귀셋 표 — REGRESSION_SET의 과업마다 True(통과)를 넣은 dict를 만듦
    #            ← 실패한 시행이 나오기 전까지는 통과로 둠
    #   힌트: ② 실패 찾기 — rows_b의 행을 하나씩 돌며
    #            회귀셋 과업의 행인데 pass가 False이면 그 과업을 False로 바꿈   ← 한 번이라도 실패하면 통과 못 함
    #   힌트: ③ 차단 여부 — 처음에는 차단하지 않음(False)으로 둠
    #            회귀셋 표에 False인 과업이 하나라도 있으면 차단(True)으로 바꿈
    #            verdict가 "REGRESSION"이면 차단(True)으로 바꿈
    #   힌트: ④ 키가 "regression_set"(회귀셋 표), "blocked"(차단 여부)인 dict를 return (키는 글자 그대로)
    #   힌트: 회귀셋은 구간 없이 k번 모두 통과해야 함
    #         실패한 시행만 다시 돌리지 않고 모든 시행을 그대로 셈
    #   힌트: --dry-run에서 회귀셋 T10이 늘 실패 → blocked True
    regression_set = {}
    for task_id in REGRESSION_SET:   # 실패가 나오기 전까지는 통과로 둠
        regression_set[task_id] = True
    for row in rows_b:
        if row["task_id"] in regression_set and not row["pass"]:
            regression_set[row["task_id"]] = False   # 한 번이라도 실패하면 통과 못 함

    blocked = False
    for task_id in regression_set:
        if not regression_set[task_id]:
            blocked = True
    if verdict == "REGRESSION":
        blocked = True
    return {"regression_set": regression_set, "blocked": blocked}


def judge(rows_a, rows_b):
    """기준선과 변경 후를 비교해 판정 dict를 만듦.

    입력: rows_a: 기준선 결과표, rows_b: 변경 후 결과표
    반환: dict {"delta", "ci95", "verdict", "big_flips", "regression_set", "blocked"}
    - 95% 구간과 판정은 harness.regression_verdict가 계산
      과업별 차이를 복원추출해 평균 내기를 2,000번 → 평균들을 크기 순으로 세워
      아래 2.5%, 위 2.5%를 잘라 낸 범위가 ci95
      ci95 전체가 −m 아래 → REGRESSION, ci95 전체가 +m 위 → IMPROVED, 그 밖 → 변화 없음
    """
    result = harness.regression_verdict(rows_a, rows_b, N_BOOT, 0, MARGIN)
    mine = task_differences(rows_a, rows_b)                     # TODO(1)
    result["my_delta"] = mine["delta"]
    result["my_big_flips"] = mine["big_flips"]
    layer = two_layer_decision(result["verdict"], rows_b)      # TODO(2)
    result["regression_set"] = layer["regression_set"]
    result["blocked"] = layer["blocked"]
    return result


def make_rows(generator, chances):
    """과업 10건 × 3번의 가짜 결과표를 만듦(성공 확률을 정해 난수로 뽑음).

    입력
      generator: random.Random 난수 생성기
      chances: 과업 id → 성공 확률 (없는 과업은 0.6)
    반환: 결과표(행 dict의 리스트, task_id와 pass만 있음)
    - 난수를 뽑는 순서: 과업 → 반복
    """
    rows = []
    for number in range(1, 11):
        task_id = "T" + str(number).zfill(2)       # T01 ~ T10 (zfill(2) = 두 자리로 앞을 0으로)
        chance = 0.6
        if task_id in chances:
            chance = chances[task_id]
        for rep in range(3):
            passed = generator.random() < chance    # 0~1 난수가 확률보다 작으면 성공
            rows.append({"task_id": task_id, "pass": passed})
    return rows


def rows_from_rates(successes):
    """과업마다 3번 가운데 성공 수를 받아 결과표를 만듦.

    입력: successes: 과업 id → 성공 수 (0~3)
    반환: 결과표(행 dict의 리스트)
    """
    rows = []
    for task_id in successes:
        for rep in range(3):
            rows.append({"task_id": task_id, "pass": rep < successes[task_id]})
    return rows


def dry_run():
    """GPU 없이 판정 규칙을 확인.

    입력: 없음
    반환: 없음
    - ① 덱 상세본 '② 과업별 차이: 평균 +0.13'의 예
      T02, T04는 3번 중 0번 → 1번 (+0.333…), T07은 0번 → 2번 (+0.666…), 나머지 7개는 변화 없음
      평균 = (0.333… + 0.333… + 0.666…) ÷ 10 = +0.13, big_flips = T07
    - ② 가짜 결과표: 변경 후 T07은 늘 성공, 회귀셋 T10은 늘 실패 → 차단되어야 함
    """
    before = {}
    for number in range(1, 11):
        before["T" + str(number).zfill(2)] = 2
    before["T02"] = 0
    before["T04"] = 0
    before["T07"] = 0
    after = {}
    for task_id in before:
        after[task_id] = before[task_id]
    after["T02"] = 1
    after["T04"] = 1
    after["T07"] = 2
    mine = task_differences(rows_from_rates(before), rows_from_rates(after))   # TODO(1)
    print("① 덱의 예:", "delta", mine["delta"], "big_flips", mine["big_flips"])
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert mine["delta"] == 0.133, "(0.333… + 0.333… + 0.666…) ÷ 10을 소수 셋째 자리로 반올림하면 0.133이 됨"
    assert mine["big_flips"] == {"T07": 0.67}, "차이가 0.5 이상인 과업은 T07"
    generator = random.Random(0)
    rows_a = make_rows(generator, {"T07": 0.0, "T05": 1.0, "T10": 1.0})
    rows_b = make_rows(generator, {"T07": 1.0, "T05": 1.0, "T10": 0.0})
    result = judge(rows_a, rows_b)
    print("② 가짜 결과표:", json.dumps(result, ensure_ascii=False))
    debug_check(result)
    assert result["regression_set"]["T10"] is False, "회귀셋 T10이 실패"
    assert result["blocked"], "회귀셋 실패 → 차단"
    layer = two_layer_decision("NO_SIGNIFICANT_CHANGE", rows_from_rates({"T05": 3, "T10": 3}))
    assert not layer["blocked"], "회귀셋 모두 통과하고 변화 없음 → 통과"
    layer = two_layer_decision("REGRESSION", rows_from_rates({"T05": 3, "T10": 3}))
    assert layer["blocked"], "REGRESSION → 차단"
    print("[PASS] ex10 (dry-run)")


# ---------- wrapper 이름표 ----------
# 실제 동작
#   setup_: 준비
#   run_: 실행
#   save_: 저장
# 디버깅, 로그
#   debug_: 검증
#   log_: 화면 출력
def main():
    """기준선 확인 → 변경 후 실행 → 판정 → big_flips 궤적 → 저장 → 검증.

    입력: 없음
    반환: 없음
    """
    args = setup_args()
    if args.dry_run:
        dry_run()
        return
    change = CHANGES[args.change]
    baseline_path = ax.result_path("ex09_rows_baseline.csv")
    changed_path = ax.result_path("ex09_rows_changed.csv")
    if not os.path.exists(baseline_path):
        print("[안내] results/ex09_rows_baseline.csv 없음 → ex09를 먼저 실행")
        raise SystemExit(1)   # 프로그램을 여기서 끝냄(종료 코드 1 = 실패)
    server = serving_utils.start_llm_server("ex10_llm.log")
    run_changed(server["base_url"], K, change, changed_path)
    rows_a = harness.load_rows(baseline_path)
    rows_b = harness.load_rows(changed_path)
    result = judge(rows_a, rows_b)
    log_result(result)
    if len(result["big_flips"]) > 0:
        save_traces(server["base_url"], result["big_flips"], change, min(K, 2))
    serving_utils.stop_server(server)
    save_verdict(result)
    debug_check(result)
    print("[PASS] ex10")
    if result["blocked"]:
        print("차단 판정 → 종료 코드 1")
        raise SystemExit(1)   # 프로그램을 여기서 끝냄(종료 코드 1)


def setup_args():
    """실행 인자 읽기.

    입력: 없음
    반환: 실행 인자 (args.change, args.dry_run)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--change", choices=["system", "tool"], default="tool")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def run_changed(base_url, k, change, path):
    """변경 후를 잼: 변경 하나만 주고 같은 과업, 같은 seed로 과업 전체 × k번.

    입력: base_url: LLM 서버 주소, k: 반복 수, change: CHANGES의 값, path: 저장할 경로
    반환: 없음
    """
    print("\n[변경 후]", change, flush=True)
    rows = harness.run_suite(base_url, harness.load_tasks(), k, BASE_SEED,
                             change["system"], None, change["overrides"])
    harness.save_rows(rows, path)


def save_traces(base_url, big_flips, change, reps):
    """big_flips 과업을 기준선과 변경 후로 다시 실행해 궤적을 과업, 설정, 반복마다 파일로 남김.

    입력
      base_url: LLM 서버 주소
      big_flips: 과업 id → 차이
      change: CHANGES의 값
      reps: 반복 수 (k와 2 가운데 작은 값)
    반환: 없음
    """
    folder = ax.result_path("ex10_traces")
    os.makedirs(folder, exist_ok=True)          # 폴더가 없으면 만듦
    tasks = {}
    for task in harness.load_tasks():           # 과업 id → 과업
        tasks[task["id"]] = task
    for task_id in big_flips:
        for rep in range(reps):
            path = os.path.join(folder, f"{task_id}_baseline_rep{rep}.jsonl")
            ax.remove_file(path)                # 덧붙여 쓰므로 옛 파일을 먼저 지움
            harness.run_one(base_url, tasks[task_id], BASE_SEED + rep, None, None, None, path)
            path = os.path.join(folder, f"{task_id}_changed_rep{rep}.jsonl")
            ax.remove_file(path)
            harness.run_one(base_url, tasks[task_id], BASE_SEED + rep, change["system"], None,
                            change["overrides"], path)
    print(f"[궤적] {folder}: big_flips 과업의 전후 궤적")


def log_result(result):
    """판정 결과를 출력.

    입력: result: judge의 결과
    반환: 없음
    """
    print("\n[판정]")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def save_verdict(result):
    """판정을 results/ex10_verdict.json에 저장.

    입력: result: judge의 결과
    반환: 없음
    """
    ax.save_json(result, ax.result_path("ex10_verdict.json"))
    print("저장:", ax.result_path("ex10_verdict.json"))


def debug_check(result):
    """판정이 규칙대로 나왔는지 확인.

    입력: result: judge의 결과
    반환: 없음
    - temperature 0.7이라 판정 자체는 실행마다 달라질 수 있음 → 값이 아니라 규칙을 확인
    """
    low = result["ci95"][0]
    high = result["ci95"][1]
    # 메시지가 길어 먼저 변수에 담고, 뒷부분은 +로 이어 붙임
    delta_message = "TODO(1)의 평균이 harness delta와 다름 → 평균을 소수 셋째 자리로 반올림했는지,"
    delta_message = delta_message + " 차이를 반올림하지 않고 합에 더했는지 확인"
    assert result["my_delta"] == result["delta"], delta_message
    assert result["my_big_flips"] == result["big_flips"], "TODO(1)의 big_flips가 같아야 함"
    assert low <= result["delta"], "평균은 95% 구간 안 (구간의 아래 끝 이상이어야 함)"
    assert result["delta"] <= high, "평균은 95% 구간 안 (구간의 위 끝 이하여야 함)"
    assert result["verdict"] in VERDICTS, "판정은 세 가지 가운데 하나"
    expected = "NO_SIGNIFICANT_CHANGE"
    if high < -MARGIN:
        expected = "REGRESSION"
    elif low > MARGIN:
        expected = "IMPROVED"
    assert result["verdict"] == expected, "구간과 허용 폭으로 정한 판정"
    for task_id in REGRESSION_SET:
        assert task_id in result["regression_set"], "회귀셋 과업마다 통과 여부"


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
