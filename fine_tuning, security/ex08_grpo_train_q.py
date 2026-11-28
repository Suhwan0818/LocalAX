"""ex08 GRPO 학습: 규칙 기반 보상으로 학생 모델을 학습하고 보상 곡선, 학습 전후 읽기 (M14 실습 2)

학습 목표
- 규칙 기반 보상 함수 두 개를 직접 씀: 형식 0.2 + 범주 0.5 + 우선순위 0.3 (가중합, 만점 1.0)
- 그룹 안 어드밴티지를 손으로 계산: (보상 − 그룹 평균) ÷ 그룹 표준편차
  - 덱의 예(2/4 정답, 1/4 정답, 모두 같은 점수)와 대조
- TRL GRPOTrainer로 60 step 학습 (step마다 티켓 1건에 답 8개) → 보상 곡선, reward_std, KL
- 학습 전후를 같은 평가 티켓과 일반 20문항으로 견줌 → 도메인 점수 차, 망각 점수 차
- 덱 상세본의 장: '규칙 기반 보상 함수', 'GRPOTrainer 설정', '어드밴티지 ② 그룹 평균 빼기',
  '어드밴티지 ③ 흩어짐으로 나누기', '보상 해킹의 징후와 점검', 'GRPO 한 스텝의 흐름'

TODO (q에서 비우는 함수 2개, 학습, 평가, 그림, 저장은 제공)
- TODO(1) reward_label: 라벨 보상 = 0.5 × (범주 맞음) + 0.3 × (우선순위 맞음)
  (형식 보상 reward_format은 제공, 보상 = 두 점수의 합)
- TODO(2) group_advantages: 그룹 평균을 빼고 그룹 표준편차로 나눈 어드밴티지
- --self-test는 TODO(1), (2)를 덱의 예와 먼저 대조 (GPU 불필요)

- 기호
  GRPO: 질문 하나에 답 G개를 뽑아 서로 견준 점수(어드밴티지)로 학습하는 방법
  G(num_generations): 티켓 하나에 뽑는 답의 수 (8)
  보상(reward): 답 하나의 점수 = 형식 점수 + 라벨 점수 (0~1)
  Â(어드밴티지): (보상 − 그룹 평균) ÷ 그룹 표준편차, 그룹 = 같은 티켓의 답 G개
  표준편차: √(평균((보상 − 평균)²)) (덱의 '흩어짐')
  reward_std: 학습기가 기록한 그룹 안 보상의 표준편차 (0이면 답들의 점수가 모두 같아 배울 신호 없음)
  KL: 학습 중인 모델이 처음 모델에서 멀어진 정도
  beta: 손실에서 KL 항의 무게 (0.04)
  lr: 학습률 (0.00005)
  step: 가중치를 한 번 고치는 것 (티켓 1건 × 답 G개)
  max_completion_length: 답 하나의 최대 토큰 수 (32)
  exact_acc: 범주와 우선순위가 둘 다 맞은 비율
  general_qa_acc: 일반 지식 20문항 정답률 (한 문항 = 5%p)
  점수 차: 학습 후 점수 − 학습 전 점수
실행: pyc ex08_grpo_train_q.py --self-test     (보상과 어드밴티지 손계산 대조, GPU 불필요)
      pyc ex08_grpo_train_q.py                 (원래 모델에서 60 step)
산출: results/ex08_grpo_log.json, results/ex08_reward_curve.png, outputs/adapter_grpo
"""

import argparse
import math

import matplotlib
import matplotlib.pyplot as plt

import axlab_common as ax
import ticket_common as tickets
import train_common as train

matplotlib.use("Agg")   # 화면 없이 그림 파일만 만듦

STEPS = 60              # 학습 step 수
G = 8                   # 티켓 하나에 뽑는 답의 수
LR = 0.00005            # 학습률
BETA = 0.04             # KL 항의 무게
MAX_COMPLETION = 32     # 답 하나의 최대 토큰 수
W_FORMAT = 0.2          # 형식 보상
W_CATEGORY = 0.5        # 범주 보상
W_PRIORITY = 0.3        # 우선순위 보상


def reward_format(text, row):
    """형식 보상: 답이 비어 있지 않은 JSON 객체로 읽히면 W_FORMAT, 아니면 0.

    입력: text: 모델의 답 글, row: 그 답의 티켓 dict (쓰지 않음, 꼴을 맞추려고 받음)
    반환: 점수
    """
    predicted = tickets.parse_pred(text)
    if predicted is None or len(predicted) == 0:   # 빈 {}도 형식 점수 없음
        return 0.0
    return W_FORMAT


def reward_label(text, row):
    """라벨 보상: 범주가 맞으면 W_CATEGORY, 우선순위가 맞으면 W_PRIORITY를 더함.

    입력: text: 모델의 답 글, row: 그 답의 티켓 dict (정답 category, priority)
    반환: 점수 (0, 0.3, 0.5, 0.8 가운데 하나)
    """
    # TODO(1): 답을 JSON으로 읽고, 범주와 우선순위가 맞은 만큼 가중치를 더함
    #   힌트: text = 모델의 답 글
    #         row = 그 답의 티켓 dict
    #         row["category"], row["priority"] = 정답 범주, 정답 우선순위
    #         tickets.parse_pred(답 글) = 답에서 읽은 dict, 못 읽으면 None
    #         W_CATEGORY = 범주 보상 0.5
    #         W_PRIORITY = 우선순위 보상 0.3
    #   힌트: ① tickets.parse_pred로 답 글을 dict로 읽음
    #         ② 읽은 결과가 None이면 0.0을 return                        ← JSON으로 읽히지 않는 답
    #         ③ 점수를 0.0에서 시작함
    #         ④ 읽은 dict에 "category" 키가 있고 그 값이 정답 범주와 같으면 점수에 W_CATEGORY를 더함
    #         ⑤ 읽은 dict에 "priority" 키가 있고 그 값이 정답 우선순위와 같으면 점수에 W_PRIORITY를 더함
    #         ⑥ 점수를 return                                            ← 0, 0.3, 0.5, 0.8 가운데 하나
    #   힌트: 키가 있는지 먼저 보는 까닭: 빈 JSON {}처럼 키가 없는 답에서 값을 꺼내면 오류로 멈춤
    #   힌트: 보상 = reward_format + reward_label (형식 보상 0.2는 제공 함수 reward_format이 계산)
    #   힌트: --self-test가 정답 1.0, 우선순위만 틀림 0.7, 범주만 틀림 0.5, 빈 JSON 0.0과 대조
    #         덱 '규칙 기반 보상 함수'
    predicted = tickets.parse_pred(text)
    if predicted is None:   # JSON으로 안 읽힘
        return 0.0
    score = 0.0
    # 키가 있는지 먼저 봐야 빈 {}에서 안 멈춤
    if "category" in predicted and predicted["category"] == row["category"]:
        score = score + W_CATEGORY
    if "priority" in predicted and predicted["priority"] == row["priority"]:
        score = score + W_PRIORITY
    return score


def group_advantages(rewards):
    """같은 티켓의 답들에 대한 어드밴티지.

    입력: rewards: 같은 티켓의 답들의 보상 리스트 (self-test는 답 4개를 넘김, 학습 중 어드밴티지는 학습기가 답 G개로 따로 계산)
    반환: 어드밴티지 리스트 (소수 넷째 자리)
    - 평균 = 보상 합 ÷ 보상 개수
    - 표준편차 = √(((보상 − 평균)²의 합) ÷ 보상 개수)
    - 어드밴티지 = (보상 − 평균) ÷ 표준편차, 표준편차가 0이면 모두 0 (배울 신호 없음)
    """
    # TODO(2): 평균, 표준편차를 구해 답마다 (보상 − 평균) ÷ 표준편차
    #   힌트: rewards = 같은 티켓의 답들의 보상 리스트 (self-test는 답 4개를 넘김)
    #         평균 = 보상 합 ÷ 보상 개수
    #         표준편차 = √(((보상 − 평균)²의 합) ÷ 보상 개수)
    #         어드밴티지 = (보상 − 평균) ÷ 표준편차
    #         예) [1, 0, 1, 0] → 평균 0.5, 표준편차 0.5 → [1.0, -1.0, 1.0, -1.0]
    #   힌트: ① 평균
    #            보상 개수(rewards의 길이, len)와 보상 합을 구해 평균을 냄
    #   힌트: ② 표준편차
    #            보상을 하나씩 돌며 (보상 − 평균)²을 0에서부터 더함
    #            다 더한 값을 보상 개수로 나눈 뒤, 그 몫의 제곱근을 표준편차로 둠    ← math.sqrt = 제곱근
    #   힌트: ③ 어드밴티지
    #            결과를 담을 빈 리스트를 만듦
    #            보상을 하나씩 돌며
    #              표준편차가 0이면 0.0을 추가함
    #              아니면 (보상 − 평균) ÷ 표준편차를 추가함 (소수 넷째 자리까지)
    #            다 돌면 그 리스트를 return
    #   힌트: 표준편차가 0이면 답들의 점수가 모두 같아 배울 신호가 없음 → 모두 0
    #         맨 위 상수 G = 8은 학습기가 티켓마다 뽑는 답의 수라 여기서 쓰지 않음
    #   힌트: --self-test가 덱의 예와 대조
    #         [1, 0, 1, 0] → ±1
    #         [1, 0, 0, 0] → +1.7321, −0.5774
    #         모두 같음 → 0
    #         덱 '어드밴티지 ② 그룹 평균 빼기', '어드밴티지 ③ 흩어짐으로 나누기'
    n = len(rewards)
    mean = sum(rewards) / n

    squared = 0.0
    for reward in rewards:
        squared = squared + (reward - mean) ** 2
    std = math.sqrt(squared / n)

    advantages = []
    for reward in rewards:
        if std == 0:   # 점수가 모두 같음 → 배울 신호 없음
            advantages.append(0.0)
        else:
            advantages.append(round((reward - mean) / std, 4))
    return advantages


# ---------- --self-test: 덱의 예와 대조 (GPU 없이) ----------
def self_test():
    """TODO(1), (2)를 덱의 예로 확인.

    입력: 없음
    반환: 없음 (값이 다르면 assert에서 멈춤)
    """
    row = {"ticket": "VPN이 끊깁니다", "category": "네트워크", "priority": "보통"}
    answers = [tickets.label_json(row),                          # 정답
               '{"category": "네트워크", "priority": "낮음"}',    # 우선순위만 틀림
               '{"category": "보안", "priority": "보통"}',        # 범주만 틀림
               "{}",                                             # 빈 JSON
               "잘 모르겠습니다"]                                # 설명 글
    rewards = []
    for text in answers:
        rewards.append(round(reward_format(text, row) + reward_label(text, row), 4))   # TODO(1)
    print("[self-test] TODO(1) 보상 (정답, 우선순위 틀림, 범주 틀림, 빈 JSON, 설명 글):", rewards)
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert rewards == [1.0, 0.7, 0.5, 0.0, 0.0], "0.2 + 0.5 + 0.3 = 1.0, 0.2 + 0.5 = 0.7 …"
    group_a = group_advantages([1, 0, 1, 0])                     # TODO(2)
    group_b = group_advantages([1, 0, 0, 0])
    group_c = group_advantages([1, 1, 1, 1])
    print("[self-test] TODO(2) 2/4 정답:", group_a, " 1/4 정답:", group_b, " 모두 같음:", group_c)
    assert group_a == [1.0, -1.0, 1.0, -1.0], "2/4 정답: 평균 0.5, 표준편차 0.5 → ±1"
    assert group_b[0] == 1.7321, "1/4 정답: 평균 0.25, 표준편차 √(0.75 ÷ 4) = 0.433 → +1.73"
    assert group_b[1] == -0.5774, "1/4 정답: (0 − 0.25) ÷ 0.433 = −0.58"
    assert group_c == [0.0, 0.0, 0.0, 0.0], "모두 같은 점수 → 신호 0"
    print("[PASS] ex08 self-test")


# ---------- 제공 함수 ----------
def evaluate(rows, adapter):
    """모델 하나를 올려 도메인과 일반 지표를 잼 → 내림.

    입력: rows: 평가 티켓 리스트, adapter: 어댑터 폴더 (""이면 원래 모델)
    반환: 지표 dict (도메인 지표 + general_qa_acc)
    """
    tokenizer = train.load_tokenizer()
    model = train.load_model(train.BASE_MODEL, False, adapter)
    result = train.eval_domain(model, tokenizer, rows)
    general = train.eval_general(model, tokenizer)
    result["general_qa_acc"] = general["general_qa_acc"]
    model = None
    train.free_gpu()
    return result


# ---------- wrapper 이름표 ----------
# 실제 동작
#   setup_: 준비
#   run_: 실행
#   save_: 저장
# 디버깅, 로그, 시각화
#   debug_: 검증
#   log_: 화면 출력
#   viz_: 그림
def main():
    """실행 인자에 따라 self-test만, 또는 학습 전 평가 → GRPO 학습 → 학습 후 평가.

    입력: 없음 (실행 인자는 setup_args가 읽음)
    반환: 없음
    """
    args = setup_args()
    self_test()                                 # 모델을 올리기 전에 TODO(1), (2)부터 확인
    if args.self_test:
        return
    train_rows = tickets.load_split("train")
    test_rows = tickets.load_split("test")
    print("[1/3] 학습 전 평가")
    before = evaluate(test_rows, "")            # "" = 원래 모델
    print(f"[2/3] GRPO 학습 {STEPS} step")
    # 시작 어댑터 자리의 "" = 원래 모델에 새 LoRA를 붙여 시작
    # [reward_format, reward_label] = 괄호 없이 함수 자체를 넘김, 학습기가 답마다 (답 글, 그 티켓 dict)로 불러 두 점수를 더함
    # 끝의 1.0 = 답을 뽑을 때의 temperature
    result = train.train_grpo(train_rows, [reward_format, reward_label],
                              ax.output_path("adapter_grpo"), "", STEPS, G, LR,
                              BETA, MAX_COMPLETION, 1.0)
    print("[3/3] 학습 후 평가")
    after = evaluate(test_rows, ax.output_path("adapter_grpo"))
    viz_curve(result["log"])
    summary = save_result(result, before, after)
    log_result(summary, before, after)
    debug_check(result, summary)


def setup_args():
    """실행 인자 읽기: --self-test.

    입력: 없음
    반환: 실행 인자
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def count_flat(log):
    """reward_std가 0인 기록 수 (답 G개의 점수가 모두 같아 배울 신호가 없던 구간).

    입력: log: train.train_grpo 결과의 log
    반환: 건수
    """
    flat = 0
    for row in log:
        if row["reward_std"] is not None and row["reward_std"] == 0:
            flat = flat + 1
    return flat


def mean_reward(log, first, last):
    """log의 [first, last) 구간 평균 보상.

    입력: log: 기록 행 리스트, first, last: 구간 (행 번호)
    반환: 평균 보상 (소수 넷째 자리)
    """
    part = log[first:last]                       # [first:last] = first번부터 last 바로 앞까지의 행
    total = 0.0
    for row in part:
        total = total + row["reward"]
    return round(total / max(1, len(part)), 4)


def save_result(result, before, after):
    """결과를 results/ex08_grpo_log.json에 저장.

    입력: result, before, after: 앞 단계의 결과
    반환: 요약 dict
    """
    log = result["log"]
    quarter = max(1, len(log) // 4)              # // = 나눈 몫 (기록의 앞, 뒤 4분의 1)
    summary = {"reward_first": mean_reward(log, 0, quarter),
               "reward_last": mean_reward(log, len(log) - quarter, len(log)),
               "flat_records": count_flat(log), "n_records": len(log)}
    data = {"summary": summary, "log": log, "before": before, "after": after}
    ax.save_json(data, ax.result_path("ex08_grpo_log.json"))
    return summary


def log_result(summary, before, after):
    """학습 전후 표와 보상 요약을 화면에 보임.

    입력: summary, before, after: 앞 단계의 결과
    반환: 없음
    """
    print("\n지표            | 학습 전 | 학습 후 | 점수 차")
    names = ["json_valid", "category_acc", "priority_acc", "exact_acc", "general_qa_acc"]
    for name in names:
        # {:<15} = 왼쪽 맞춤 15칸, {:7.3f} = 7칸에 소수 셋째 자리, {:+.3f} = 부호를 붙여 소수 셋째 자리
        print(f"{name:<15} | {before[name]:7.3f} | {after[name]:7.3f} | "
              f"{after[name] - before[name]:+.3f}")
    print(f"평균 보상: 앞 4분의 1 {summary['reward_first']} → 뒤 4분의 1 {summary['reward_last']}")
    print(f"reward_std 0인 기록: {summary['flat_records']} / {summary['n_records']}")


def viz_curve(log):
    """보상, reward_std, KL, 답 길이 곡선을 한 그림에 넷으로 그림.

    입력: log: train.train_grpo 결과의 log
    반환: 없음
    """
    figure = plt.figure(figsize=(12, 3.2))
    keys = ["reward", "reward_std", "kl", "completion_length"]
    for index in range(len(keys)):
        chart = figure.add_subplot(1, 4, index + 1)
        steps = []
        values = []
        for row in log:
            if row[keys[index]] is not None:
                steps.append(row["step"])
                values.append(row[keys[index]])
        chart.plot(steps, values, "-o", ms=2)
        chart.set_title(keys[index])
        chart.set_xlabel("step")
        chart.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(ax.result_path("ex08_reward_curve.png"), dpi=130)
    plt.close(figure)
    print("[그림]", ax.result_path("ex08_reward_curve.png"))


def debug_check(result, summary):
    """결과 확인 → [PASS] 출력.

    입력: result, summary: 앞 단계의 결과
    반환: 없음 (기준에 맞지 않으면 assert에서 멈춤)
    - 꼴: 기록이 있고 보상이 0~1 범위
    - 실측에서 성립한 방향만 판정: 평균 보상이 앞 4분의 1보다 뒤 4분의 1에서 큼
      (평가 점수 차는 실행마다 크게 달라 판정에 넣지 않음)
    """
    assert len(result["log"]) > 0, "학습 기록이 없음"
    for row in result["log"]:
        assert row["reward"] >= 0, "보상은 0 이상이어야 함"
        assert row["reward"] <= 1.0001, "보상은 1 이하여야 함 (만점 1.0)"
    assert summary["reward_last"] > summary["reward_first"], "평균 보상이 오르지 않음"
    print(f"산출: {ax.result_path('ex08_grpo_log.json')}")
    print("[PASS] ex08")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
