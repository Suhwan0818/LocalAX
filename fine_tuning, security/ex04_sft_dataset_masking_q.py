"""ex04 SFT 데이터셋과 손실 마스킹: 응답 토큰만 손실에 넣기 (M13 실습 1)

학습 목표
- 헬프데스크 티켓 데이터(data/tickets_*.jsonl)가 챗 메시지(system, user, assistant) 꼴임을 확인
- 대화 하나를 토큰으로 바꾸고, 프롬프트 칸의 labels는 IGNORE(−100), 응답 칸은 토큰 id 그대로 둠
- 학습 대상 토큰만 되돌려 읽으면 정답 JSON과 끝 토큰만 남는지 확인
- 학습 데이터 전체에서 손실을 세는 토큰 수와 비율(학습 대상 토큰 합 ÷ 전체 토큰 합)을 잼
- 같은 토큰별 손실로 '응답만 평균'과 '전체 평균'을 계산해, 마스킹을 빼면 손실이 작아 보이는 착시를 확인
- 덱 상세본의 장: '응답 토큰만 손실에 반영', '마스킹 구현과 누락 증상', '학습 대상 토큰 비율',
  '마스킹 유무별 손실 비교', '챗 템플릿 렌더 결과'

TODO (q에서 비우는 함수 3개, 데이터 읽기, 토크나이저, 저장, 판정은 제공)
- TODO(1) tokenize_with_mask: 프롬프트 칸은 IGNORE, 응답 칸만 학습 대상인 labels 만들기
- TODO(2) token_stats: 샘플들의 평균 전체 토큰, 평균 학습 대상 토큰, 학습 대상 비율
- TODO(3) average_loss: 토큰별 손실의 평균 (응답 칸만, 또는 전체 칸)
- --self-test는 TODO(2), (3)을 덱의 예 숫자(128 + 17 = 145)와 먼저 대조 (토크나이저, GPU 불필요)

- 기호
  SFT: 지도 미세조정(Supervised Fine-Tuning), 질문과 정답 쌍으로 학습
  messages: 챗 메시지 리스트 (system: 지시, user: 티켓 글, assistant: 정답 JSON)
  챗 템플릿: messages를 모델이 읽는 글 한 줄로 이어 붙이는 규칙
  프롬프트: assistant 답이 시작되기 직전까지의 글
  토큰: 모델이 글을 나누어 읽는 단위
  input_ids: 대화 전체의 토큰 id 리스트
  labels: input_ids와 길이가 같은 정답 줄 (손실을 계산할 칸)
  IGNORE(−100): labels에서 손실 계산에 넣지 않는 칸의 표시
  학습 대상 토큰: labels가 IGNORE가 아닌 칸 (응답 토큰)
  학습 대상 비율: 학습 대상 토큰 합 ÷ 전체 토큰 합
  MAX_LEN: 샘플 하나의 최대 토큰 수 (256, 넘으면 뒤를 자름)
  토큰별 손실: −log(그 칸의 정답 토큰 확률)
  JSONL: 한 줄에 JSON 값 하나씩 적는 파일 형식
실행: pyc ex04_sft_dataset_masking_q.py --self-test   (손계산 대조, 몇 초)
      pyc ex04_sft_dataset_masking_q.py               (토크나이저만 올림, GPU 불필요)
산출: results/ex04_dataset_stats.json
"""

import argparse

import axlab_common as ax
import ticket_common as tickets
import train_common as train

IGNORE = -100        # labels에서 손실에 넣지 않는 칸의 표시
MAX_LEN = 256        # 샘플 하나의 최대 토큰 수


def tokenize_with_mask(tokenizer, messages, max_len):
    """대화 하나를 학습 샘플로 바꿈: 프롬프트 칸은 IGNORE, 응답 칸만 학습 대상.

    입력
      tokenizer: 토크나이저
      messages: 메시지 리스트 (system, user, assistant)
      max_len: 최대 토큰 수 (넘으면 뒤를 자름)
    반환: dict {"input_ids", "attention_mask", "labels"}
      labels = [IGNORE] × (프롬프트 토큰 수) + 응답 토큰 id들, input_ids와 길이가 같음
    """
    # TODO(1): 프롬프트와 대화 전체를 각각 토큰으로 바꾸고, 프롬프트 길이만큼 labels를 IGNORE로
    #   힌트: messages = 메시지 리스트 [system, user, assistant]
    #         messages[:-1] = 마지막(assistant)을 뺀 앞부분
    #         IGNORE = labels에서 손실에 넣지 않는 칸의 표시 (−100)
    #   힌트: 쓰는 도구
    #         train.chat_prompt(tokenizer, 메시지 리스트) = 프롬프트 글 (assistant 답이 시작될 자리까지)
    #         train.chat_text(tokenizer, 메시지 리스트) = 답까지 든 대화 전체 글
    #         train.encode(tokenizer, 글) = 토큰 id 리스트
    #         리스트[:n] = 앞에서 n개
    #         리스트[n:] = n번째부터 끝까지
    #         [IGNORE] * n = IGNORE가 n개 든 리스트
    #   힌트: ① 글 두 개를 만듦
    #            train.chat_prompt에 assistant를 뺀 앞부분을 넘겨 프롬프트 글을 만듦   ← assistant 직전까지
    #            train.chat_text에 messages 전체를 넘겨 대화 전체 글을 만듦
    #         ② assert로 대화 전체 글이 프롬프트 글로 시작하는지 확인 (startswith 사용)
    #            ← assert 조건, "메시지" = 조건이 거짓이면 메시지를 보이며 멈춤
    #            메시지는 "대화 전체 글이 프롬프트 글로 시작하지 않음" (글자 그대로)
    #         ③ train.encode로 두 글을 각각 토큰 id 리스트로 바꿈
    #            대화 전체의 리스트는 앞에서 max_len개만 남겨 full_ids로 둠            ← 길면 뒤를 자름
    #         ④ IGNORE로 채울 칸 수 = 프롬프트 토큰 수와 full_ids 길이 가운데 작은 값 (min)
    #            labels = IGNORE를 그 칸 수만큼 + full_ids에서 프롬프트 토큰 수 번째부터 끝까지
    #            ← 프롬프트 칸은 IGNORE, 응답 칸은 토큰 id 그대로
    #   힌트: 이 TODO는 바로 아래 raise NotImplementedError 줄을 지우고 그 자리에 씀
    #         ← 남겨 두면 다 채워도 TODO(1) 오류로 멈춤 (다른 TODO와 달리 return 줄이 따로 있음)
    #         여기서 만든 full_ids와 labels를 raise 줄 아래의 return 줄이 씀
    #         ← 이 두 이름은 그대로 쓰고, 이 TODO에서는 return하지 않음
    #         labels는 full_ids와 길이가 같아야 함
    #         min을 쓰는 까닭: 잘렸을 때도 labels가 input_ids보다 길지 않게 함
    #   힌트: 실행하면 학습 대상 복원이 '{"category": …, "priority": …}'와 끝 토큰만 남아야 함
    #         덱 '마스킹 구현과 누락 증상'의 순서와 같음
    #         labels 길이가 full_ids와 다르면 'labels와 input_ids의 길이가 다름'으로 멈춤
    prompt_text = train.chat_prompt(tokenizer, messages[:-1])   # assistant 답 직전까지
    full_text = train.chat_text(tokenizer, messages)            # 답까지 든 전체
    assert full_text.startswith(prompt_text), "대화 전체 글이 프롬프트 글로 시작하지 않음"
    prompt_ids = train.encode(tokenizer, prompt_text)
    full_ids = train.encode(tokenizer, full_text)[:max_len]     # 길면 뒤를 자름
    n_ignore = min(len(prompt_ids), len(full_ids))              # 잘려도 labels가 더 길지 않게
    labels = [IGNORE] * n_ignore + full_ids[len(prompt_ids):]   # 프롬프트 칸은 IGNORE, 응답 칸만 학습
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


def token_stats(samples):
    """샘플들의 토큰 수를 셈.

    입력: samples: tokenize_with_mask 결과 dict의 리스트
    반환: dict
      avg_tokens: 샘플당 평균 전체 토큰 수
      avg_target_tokens: 샘플당 평균 학습 대상 토큰 수 (labels가 IGNORE가 아닌 칸)
      target_ratio: 학습 대상 토큰 합 ÷ 전체 토큰 합
      max_tokens: 가장 긴 샘플의 토큰 수
      n_zero_target: 학습 대상 토큰이 0개인 샘플 수 (0이 정상)
    """
    # TODO(2): 샘플마다 전체 토큰 수와 IGNORE가 아닌 칸 수를 세어 더함
    #   힌트: samples = tokenize_with_mask 결과 dict의 리스트
    #         sample["input_ids"] = 대화 전체의 토큰 id 리스트
    #         sample["labels"] = 같은 길이의 정답 줄 (프롬프트 칸은 IGNORE)
    #         예) 전체 145칸 = 프롬프트 128 + 응답 17 → 학습 대상 17칸, 비율 17 ÷ 145 = 0.117
    #   힌트: ① 전체 토큰 합, 학습 대상 토큰 합, 가장 긴 길이, 학습 대상 0개 샘플 수를 0에서 셈
    #         ② samples의 샘플을 하나씩 돌며 아래를 함
    #            이 샘플의 전체 토큰 수 = input_ids의 길이
    #            이 샘플의 labels를 하나씩 보며 IGNORE가 아닌 칸을 셈   ← 손실을 세는 칸
    #            두 수를 각각 전체 합과 학습 대상 합에 더함
    #            전체 토큰 수가 지금까지의 가장 긴 길이보다 크면 가장 긴 길이를 바꿈
    #            학습 대상 칸이 0개면 0개 샘플 수에 1을 더함   ← 잘려서 응답이 모두 사라진 샘플
    #         ③ 다 돌면 키가 avg_tokens, avg_target_tokens, target_ratio,
    #            max_tokens, n_zero_target인 dict를 return
    #              avg_tokens = 전체 토큰 합 ÷ 샘플 수
    #              avg_target_tokens = 학습 대상 토큰 합 ÷ 샘플 수
    #              target_ratio = 학습 대상 토큰 합 ÷ 전체 토큰 합
    #              max_tokens, n_zero_target = 위에서 센 가장 긴 길이, 0개 샘플 수
    #   힌트: target_ratio는 합 ÷ 합으로 구함
    #         --self-test 예: 145칸 샘플에 응답 칸이 없는 10칸 샘플을 더하면 17 ÷ 155
    #   힌트: --self-test가 145칸 가운데 17칸 → 비율 17 ÷ 145 = 0.117과 대조 (덱 '학습 대상 토큰 비율')
    total_tokens = 0
    total_target = 0
    max_tokens = 0
    n_zero_target = 0
    for sample in samples:
        n_tokens = len(sample["input_ids"])
        n_target = 0
        for label in sample["labels"]:
            if label != IGNORE:   # 손실을 세는 칸
                n_target = n_target + 1
        total_tokens = total_tokens + n_tokens
        total_target = total_target + n_target
        if n_tokens > max_tokens:
            max_tokens = n_tokens
        if n_target == 0:   # 잘려서 응답이 모두 사라진 샘플
            n_zero_target = n_zero_target + 1
    n = len(samples)
    return {"avg_tokens": total_tokens / n,
            "avg_target_tokens": total_target / n,
            "target_ratio": total_target / total_tokens,   # 합 ÷ 합
            "max_tokens": max_tokens,
            "n_zero_target": n_zero_target}


def average_loss(token_losses, labels, mask_prompt):
    """토큰별 손실의 평균.

    입력
      token_losses: 칸마다의 손실 리스트 (−log(정답 토큰 확률))
      labels: 같은 길이의 labels 리스트 (IGNORE = 프롬프트 칸)
      mask_prompt: True면 응답 칸만 평균, False면 모든 칸 평균
    반환: 평균 손실
      응답만 = 응답 칸 손실 합 ÷ 응답 칸 수
      전체 = 모든 칸 손실 합 ÷ 칸 수
    """
    # TODO(3): mask_prompt이면 labels가 IGNORE인 칸을 합과 개수에서 모두 뺌
    #   힌트: token_losses = 칸마다의 손실 리스트
    #         labels = 같은 길이의 labels 리스트 (IGNORE인 칸 = 프롬프트 칸)
    #         mask_prompt = True면 응답 칸만 평균, False면 모든 칸 평균
    #         예) 프롬프트 128칸은 손실 0.3, 응답 17칸은 손실 2.0
    #             → 응답만 2.0, 전체 (128 × 0.3 + 17 × 2.0) ÷ 145 ≈ 0.499
    #   힌트: ① 손실 합은 0.0에서, 칸 수는 0에서 시작함
    #         ② 칸 번호 0부터 끝까지 하나씩 돌며 아래를 함 (손실과 label을 같은 번호로 봄)
    #            mask_prompt가 True이고 그 칸의 label이 IGNORE이면 건너뜀
    #            ← 프롬프트 칸은 합에도 개수에도 넣지 않음
    #            그렇지 않으면 그 칸의 손실을 합에 더하고, 칸 수에 1을 더함
    #         ③ 다 돌면 손실 합 ÷ 칸 수를 return
    #   힌트: 마스킹을 빼면(전체 평균) 손실이 작아 보이는 착시가 생김 → 예에서 0.5 아래
    #   힌트: --self-test가 응답만 2.0, 전체 (128 × 0.3 + 17 × 2.0) ÷ 145 ≈ 0.499와 대조
    #         덱 '마스킹 유무별 손실 비교'
    total = 0.0
    count = 0
    for i in range(len(token_losses)):
        if mask_prompt and labels[i] == IGNORE:   # 프롬프트 칸은 합에도 개수에도 넣지 않음
            continue
        total = total + token_losses[i]
        count = count + 1
    return total / count


# ---------- 제공 함수 ----------
def example_losses(n_prompt, n_answer, prompt_loss, answer_loss):
    """설명용 토큰별 손실: 프롬프트 칸은 모두 prompt_loss, 응답 칸은 모두 answer_loss.

    입력
      n_prompt, n_answer: 프롬프트 칸 수, 응답 칸 수
      prompt_loss, answer_loss: 칸 하나의 손실
    반환: dict {"losses": 손실 리스트, "labels": labels 리스트 (응답 칸은 1로 채움)}
    """
    losses = [prompt_loss] * n_prompt + [answer_loss] * n_answer
    labels = [IGNORE] * n_prompt + [1] * n_answer
    return {"losses": losses, "labels": labels}


def target_text(tokenizer, sample):
    """학습 대상 칸(labels가 IGNORE가 아닌 칸)의 토큰만 모아 글로 되돌림.

    입력
      tokenizer: 토크나이저
      sample: tokenize_with_mask 결과
    반환: 글
    """
    target_ids = []
    for index in range(len(sample["input_ids"])):   # 칸 index: input_ids[index] ↔ labels[index]
        if sample["labels"][index] != IGNORE:
            target_ids.append(sample["input_ids"][index])
    return train.decode(tokenizer, target_ids)


# ---------- --self-test: 덱의 예 숫자와 대조 (토크나이저 없이) ----------
def self_test():
    """TODO(2), (3)을 손계산 예로 확인.

    입력: 없음
    반환: 없음 (값이 다르면 assert에서 멈춤)
    - 덱 예: 전체 145칸 = 프롬프트 128 + 응답 17, 비율 17 ÷ 145 = 11.7%
    - 손실 가정값: 프롬프트 칸 0.3, 응답 칸 2.0
    """
    # list(range(145)) = 0부터 144까지의 정수 145개 리스트 (토큰 id 자리에 채운 아무 값)
    sample_a = {"input_ids": list(range(145)), "labels": [IGNORE] * 128 + list(range(17))}
    sample_b = {"input_ids": list(range(10)), "labels": [IGNORE] * 10}
    stats = token_stats([sample_a])                       # TODO(2)
    both = token_stats([sample_a, sample_b])
    print("[self-test] TODO(2)", stats)
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert stats["avg_tokens"] == 145, "전체 145칸"
    assert stats["avg_target_tokens"] == 17, "학습 대상 17칸"
    assert abs(stats["target_ratio"] - 17 / 145) < 0.000001, "비율 17 ÷ 145 = 0.117"
    assert both["n_zero_target"] == 1, "응답 칸이 없는 샘플 1개"
    assert abs(both["target_ratio"] - 17 / 155) < 0.000001, "비율은 합 ÷ 합 (17 ÷ 155)"
    example = example_losses(128, 17, 0.3, 2.0)
    masked = average_loss(example["losses"], example["labels"], True)    # TODO(3)
    unmasked = average_loss(example["losses"], example["labels"], False)
    print(f"[self-test] TODO(3) 응답만 {masked:.4f}, 전체 {unmasked:.4f}")   # :.4f = 소수 넷째 자리
    assert abs(masked - 2.0) < 0.000001, "응답만 = 17 × 2.0 ÷ 17 = 2.0"
    assert abs(unmasked - (128 * 0.3 + 17 * 2.0) / 145) < 0.000001, "전체 = (38.4 + 34) ÷ 145"
    assert unmasked < 0.5, "마스킹을 빼면 손실이 0.5 아래로 작아 보임 (착시)"
    print("[PASS] ex04 self-test")


# ---------- wrapper 이름표 ----------
# 실제 동작
#   setup_: 준비
#   run_: 실행
#   save_: 저장
# 디버깅, 로그
#   debug_: 검증
#   log_: 화면 출력
def main():
    """실행 인자에 따라 self-test만, 또는 데이터 확인 → 마스킹 → 통계 → 저장.

    입력: 없음 (실행 인자는 setup_args가 읽음)
    반환: 없음
    """
    args = setup_args()
    self_test()                                 # 토크나이저를 올리기 전에 TODO(2), (3)부터 확인
    if args.self_test:
        return
    rows = setup_data()
    tokenizer = train.load_tokenizer()
    first = run_first_sample(tokenizer, rows[0])
    samples = run_all_samples(tokenizer, rows)
    stats = token_stats(samples)                # TODO(2)
    illusion = run_loss_illusion(stats)
    result = save_stats(rows, first, stats, illusion)
    log_summary(result)
    debug_check(result, samples, tokenizer, rows)


def setup_args():
    """실행 인자 읽기: --self-test.

    입력: 없음
    반환: 실행 인자 (args.self_test)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def setup_data():
    """학습 데이터를 읽고, 같은 생성 방식으로 다시 만든 것과 같은지 확인.

    입력: 없음
    반환: 학습 티켓 dict의 리스트
    - make_splits: 학습, 검증, 평가를 만들고 학습과 글자까지 같은 티켓을 검증, 평가에서 뺌(누수 방지)
    """
    splits = tickets.make_splits()
    for name in ["train", "val", "test"]:
        saved = tickets.load_split(name)
        assert splits[name] == saved, f"data/tickets_{name}.jsonl이 생성 방식과 다름"
        print(f"[데이터] {name} {len(saved)}건")
    rows = splits["train"]
    return rows


def run_first_sample(tokenizer, row):
    """첫 학습 샘플의 챗 템플릿 렌더 결과와 학습 대상 토큰을 화면에 보임.

    입력
      tokenizer: 토크나이저
      row: 티켓 dict (messages 포함)
    반환: dict {"rendered": 렌더 글, "target": 학습 대상 글}
    - target_text가 input_ids와 labels를 같은 칸 번호로 읽으므로, 두 리스트의 길이가 같은지 먼저 확인
    """
    sample = tokenize_with_mask(tokenizer, row["messages"], MAX_LEN)   # TODO(1)
    n_ids = len(sample["input_ids"])
    n_labels = len(sample["labels"])
    assert n_labels == n_ids, "labels와 input_ids의 길이가 다름 (TODO(1)의 labels가 full_ids와 길이가 같은지 확인)"
    rendered = train.chat_text(tokenizer, row["messages"])
    target = target_text(tokenizer, sample)
    print("[렌더] 챗 템플릿을 적용한 첫 샘플")
    print(rendered)
    print("[마스킹] 학습 대상 복원:", repr(target))   # repr = 따옴표와 줄바꿈 표시까지 보이게 출력
    return {"rendered": rendered, "target": target}


def run_all_samples(tokenizer, rows):
    """학습 데이터 전체를 샘플로 바꿈.

    입력
      tokenizer: 토크나이저
      rows: 티켓 dict의 리스트
    반환: 샘플 dict의 리스트
    """
    samples = []
    for row in rows:
        samples.append(tokenize_with_mask(tokenizer, row["messages"], MAX_LEN))   # TODO(1)
    return samples


def run_loss_illusion(stats):
    """잰 평균 토큰 수로 '응답만 평균'과 '전체 평균'을 계산 (손실은 설명용 가정값).

    입력: stats: token_stats 결과
    반환: dict {"n_prompt", "n_answer", "prompt_loss", "answer_loss", "masked", "unmasked"}
    - 프롬프트 칸은 매번 같은 글이라 금방 맞히게 됨(가정 0.3), 응답 칸은 아직 어려움(가정 2.0)
    """
    n_answer = round(stats["avg_target_tokens"])
    n_prompt = round(stats["avg_tokens"]) - n_answer
    example = example_losses(n_prompt, n_answer, 0.3, 2.0)
    masked = average_loss(example["losses"], example["labels"], True)       # TODO(3)
    unmasked = average_loss(example["losses"], example["labels"], False)
    return {"n_prompt": n_prompt, "n_answer": n_answer, "prompt_loss": 0.3, "answer_loss": 2.0,
            "masked": masked, "unmasked": unmasked}


def save_stats(rows, first, stats, illusion):
    """통계를 results/ex04_dataset_stats.json에 저장.

    입력: rows, first, stats, illusion: 앞 단계의 결과
    반환: 저장한 dict
    """
    result = {"n_train": len(rows),
              "avg_tokens": stats["avg_tokens"], "avg_target_tokens": stats["avg_target_tokens"],
              "target_ratio": stats["target_ratio"], "max_tokens": stats["max_tokens"],
              "n_zero_target": stats["n_zero_target"], "max_len": MAX_LEN,
              "target_decoded_example": first["target"], "rendered_example": first["rendered"],
              "loss_illusion": illusion}
    ax.save_json(result, ax.result_path("ex04_dataset_stats.json"))
    return result


def log_summary(result):
    """통계를 화면에 보임.

    입력: result: save_stats가 저장한 dict
    반환: 없음
    """
    print("\n" + "=" * 70)
    print(f"평균 전체 토큰 {result['avg_tokens']:.1f}, 평균 학습 대상 토큰 "
          f"{result['avg_target_tokens']:.1f}, 비율 {result['target_ratio']:.3f}, "
          f"최대 {result['max_tokens']} (MAX_LEN {result['max_len']})")
    illusion = result["loss_illusion"]
    print(f"손실 착시 (가정: 프롬프트 칸 {illusion['prompt_loss']}, 응답 칸 "
          f"{illusion['answer_loss']}, 칸 수 {illusion['n_prompt']} + {illusion['n_answer']})")
    print(f"  응답만 평균 {illusion['masked']:.3f}, 전체 평균 {illusion['unmasked']:.3f}")
    print("=" * 70)


def debug_check(result, samples, tokenizer, rows):
    """결과 확인 → [PASS] 출력.

    입력: result, samples, tokenizer, rows: 앞 단계의 결과
    반환: 없음 (기준에 맞지 않으면 assert에서 멈춤)
    - 샘플마다 labels와 input_ids의 길이가 같은지도 확인 (다르면 TODO(1)의 labels를 고침)
    - TODO(1)의 결과가 도우미 train.tokenize_with_mask와 모든 샘플에서 같은지도 확인
      (ex05가 학습에 쓰는 함수)
    """
    target = result["target_decoded_example"]
    stripped_target = target.strip()            # strip = 앞뒤의 공백과 줄바꿈을 뗀 글
    assert stripped_target.startswith("{"), "학습 대상이 정답 JSON으로 시작하지 않음 (마스킹 경계 오류)"
    assert tickets.label_json(rows[0]) in target, "학습 대상에 정답 JSON이 그대로 들어 있지 않음"
    assert result["n_zero_target"] == 0, "학습 대상이 0개인 샘플이 있음 (MAX_LEN에 응답이 잘림)"
    assert result["max_tokens"] < MAX_LEN, "MAX_LEN에 닿은 샘플이 있음"
    for sample in samples:                      # 샘플마다 labels와 input_ids의 길이를 견줌
        n_ids = len(sample["input_ids"])
        n_labels = len(sample["labels"])
        assert n_labels == n_ids, "labels와 input_ids의 길이가 다른 샘플이 있음 (TODO(1) 확인)"
    # 아래 두 assert는 같은 메시지를 씀 (비율이 0.05 이하이거나 0.3 이상이면 멈춤)
    message = "학습 대상 비율이 0.05~0.3을 벗어남 (TODO(1)에서 프롬프트 칸은 IGNORE이고 응답 칸만 토큰 id로 남았는지 확인)"
    assert result["target_ratio"] > 0.05, message
    assert result["target_ratio"] < 0.3, message
    message = "train.tokenize_with_mask와 결과가 다름 (TODO(1)의 input_ids 길이, labels 길이, IGNORE 칸 수를 견줌)"
    for index in range(len(samples)):
        helper = train.tokenize_with_mask(tokenizer, rows[index]["messages"], MAX_LEN)
        assert samples[index] == helper, message
    illusion = result["loss_illusion"]
    assert illusion["unmasked"] < illusion["masked"], "마스킹을 빼면 평균 손실이 작아 보임"
    print(f"산출: {ax.result_path('ex04_dataset_stats.json')}")
    print("[PASS] ex04")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
