"""ex05 QLoRA 학습: 4비트 모델 위에 LoRA 어댑터를 학습하고 손실 곡선 읽기 (M13 실습 2)

학습 목표
- 학습 전에 손으로 어림: LoRA 파라미터 수, 배율, 정적 메모리, 유효 배치와 step 수
- 기본 실행: QLoRA(4비트 + LoRA r 16)로 2 epoch 학습 → outputs/adapter_sft, 손실 곡선
  - 어림한 step 수가 실제 step 수와 같은지, 손실이 내려가는지 확인
- --compare: 같은 step 수를 4비트(QLoRA)와 bf16(LoRA)으로 돌려 메모리, 시간, 평가 점수 비교
  - 모델을 올린 직후 메모리(가중치 몫)와 학습 중 최대 메모리를 따로 봄
  - 짧게 학습하면 4비트 점수가 조금 낮고, step을 늘리면(--steps 150) 둘 다 같은 점수
- 덱 상세본의 장: 'LoRA(Low-Rank Adaptation) 원리', 'LoRA 학습 파라미터 수',
  'rank·alpha·target 출발점', 'QLoRA의 세 장치', 'QLoRA 설정 코드', 'VRAM 판정 절차',
  '학습률·스케줄·에포크 출발점', '워밍업 + cosine 학습률 곡선 (ex05)',
  '메모리와 시간을 맞바꾸는 손잡이', '학습 사고 도감 · 자원·학습 신호'

TODO (q에서 비우는 함수 3개, 학습, 평가, 저장, 그림, 판정은 제공)
- TODO(1) lora_layer: 층 하나의 LoRA 파라미터 수 r × (d_in + d_out), 원래 층 대비 비율, 배율 α ÷ r
- TODO(2) static_memory: 파라미터 수 × 파라미터당 바이트 (Full 16, LoRA 2, QLoRA 약 0.52)
- TODO(3) plan_steps: 유효 배치 = 배치 × 누적, epoch당 step = 올림(건수 ÷ 유효 배치), 전체 step
- --self-test는 TODO(1), (2), (3)을 덱의 예 숫자와 먼저 대조 (GPU 불필요)

- 기호
  LoRA: 원래 가중치 W₀는 얼리고 작은 행렬 A(r × d_in), B(d_out × r)만 학습
        W′ = W₀ + (α ÷ r) × B × A
  QLoRA: 원래 가중치를 4비트(NF4)로 줄여 올리고 그 위에 LoRA를 학습
  bf16: 16비트 부동소수점, 파라미터 하나 2바이트
  d_in, d_out: 층의 입력, 출력 차원
  r: LoRA 랭크 (16)
  α(alpha): LoRA 크기 조절 값 (32), 배율 = α ÷ r
  NF4: QLoRA의 4비트 눈금 (정규분포에 맞춘 16개 값)
  파라미터당 비트(QLoRA) = 4 + 8 ÷ 64 + 32 ÷ (64 × 256)
        (4비트 값 + 블록 64개마다 8비트 상수 + 그 상수 256개마다 32비트 상수)
  정적 메모리: 파라미터 수 × 파라미터당 바이트 (활성화 메모리는 뺀 값)
  활성화 메모리: 학습 중 역전파를 위해 잠시 들고 있는 중간 계산값
  Full 16바이트: 가중치 2 + 기울기 2 + 옵티마이저 상태 12 (Adam)
  배치: 한 step에 넣는 샘플 수 (8)
  누적: 기울기를 모은 뒤 한 번 고치는 배치 수 (1)
  유효 배치: 배치 × 누적
  step: 가중치를 한 번 고치는 것
  epoch: 학습 데이터 전체를 한 번 도는 것 (2)
  lr: 학습률 (0.0002, 워밍업 5 step 뒤 cosine으로 줄어듦)
  train loss, eval loss: 학습 데이터, 검증 데이터로 잰 손실 (5 step, 10 step마다)
  trainable%: 학습되는 파라미터 수 ÷ 전체 파라미터 수 × 100
  peak_vram_gb: 텐서가 차지한 GPU 메모리 최대치 (GiB)
  GiB: 2^30바이트, GB: 10^9바이트
  exact_acc: 평가 티켓에서 범주와 우선순위가 둘 다 맞은 비율
실행: pyc ex05_qlora_train_q.py --self-test   (손계산 대조, GPU 불필요)
      pyc ex05_qlora_train_q.py                (QLoRA 2 epoch → outputs/adapter_sft)
      pyc ex05_qlora_train_q.py --compare      (4비트와 bf16을 30 step씩, --steps로 바꿈)
산출: results/ex05_train.json, results/ex05_loss_curve.png, outputs/adapter_sft
      results/ex05_qlora_vs_lora.json, outputs/cmp_q, outputs/cmp_b      (--compare)
"""

import argparse
import math

import matplotlib
import matplotlib.pyplot as plt

import axlab_common as ax
import ticket_common as tickets
import train_common as train

matplotlib.use("Agg")   # 화면 없이 그림 파일만 만듦

R = 16              # LoRA 랭크
ALPHA = 32          # LoRA 크기 조절 값
LR = 0.0002         # 학습률
EPOCHS = 2
BATCH = 8           # 배치 크기 (누적 1)
ACCUM = 1           # 그래디언트 누적 (도우미는 1로 고정)
BYTES_FULL = 2 + 2 + 12   # 가중치 + 기울기 + Adam 상태 (파라미터 하나, 바이트)
BYTES_BF16 = 2            # bf16 가중치만 (LoRA: 원래 가중치는 얼려 기울기, 상태가 없음)


def lora_layer(d_in, d_out, r, alpha):
    """층 하나에 LoRA를 붙였을 때의 수를 계산.

    입력
      d_in, d_out: 층의 입력, 출력 차원
      r: LoRA 랭크
      alpha: LoRA 크기 조절 값
    반환: dict
      lora_params: A(r × d_in) + B(d_out × r)의 원소 수 = r × (d_in + d_out)
      full_params: 원래 층 W₀(d_out × d_in)의 원소 수
      ratio: lora_params ÷ full_params
      scale: 배율 α ÷ r
    """
    # TODO(1): A와 B의 원소 수를 더하고, 원래 층 크기로 나누고, 배율을 계산
    #   힌트: d_in, d_out = 층의 입력, 출력 차원
    #         r = LoRA 랭크, alpha = LoRA 크기 조절 값
    #         A = LoRA 행렬 (r × d_in), B = LoRA 행렬 (d_out × r), W₀ = 원래 층 (d_out × d_in)
    #         예) 1,024 × 1,024 층, r 16, alpha 32 → 32,768개, 3.1%, 배율 2
    #   힌트: ① LoRA 파라미터 수 = A의 원소 수 r × d_in + B의 원소 수 d_out × r = r × (d_in + d_out)
    #         ② 원래 층 파라미터 수 = W₀의 원소 수 d_out × d_in
    #         ③ 비율 = LoRA 파라미터 수 ÷ 원래 층 파라미터 수
    #         ④ 배율 = α ÷ r
    #         ⑤ 키가 lora_params, full_params, ratio, scale인 dict에 ①~④ 값을 차례로 담아 return
    #   힌트: r을 2배로 하면 LoRA 파라미터 수도 2배
    #   힌트: --self-test가 1,024 × 1,024 층, r 16 → 32,768개, 3.1%, 배율 2와 대조 (덱 'LoRA 학습 파라미터 수')
    lora_params = r * d_in + d_out * r   # A(r × d_in) + B(d_out × r)
    full_params = d_out * d_in           # 원래 층 W₀
    return {"lora_params": lora_params, "full_params": full_params,
            "ratio": lora_params / full_params, "scale": alpha / r}


def static_memory(n_params):
    """학습 방식별 정적 메모리 어림 (활성화 메모리는 뺌).

    입력: n_params: 모델의 파라미터 수
    반환: dict
      qlora_bits: QLoRA의 파라미터당 비트 = 4 + 8 ÷ 64 + 32 ÷ (64 × 256)
      full_gb: n_params × 16바이트 ÷ 10^9
      lora_gb: n_params × 2바이트 ÷ 10^9
      qlora_gb: n_params × (qlora_bits ÷ 8)바이트 ÷ 10^9
    - LoRA, QLoRA는 원래 가중치 몫만 셈 (어댑터 몫은 1% 안팎이라 뺌)
    """
    # TODO(2): 파라미터당 바이트를 곱하고 10^9로 나눠 GB로
    #   힌트: n_params = 모델의 파라미터 수 (예: 8B 모델은 8 * 10 ** 9)
    #         BYTES_FULL = Full의 파라미터당 바이트 16 (가중치 2 + 기울기 2 + Adam 상태 12)
    #         BYTES_BF16 = bf16 가중치의 파라미터당 바이트 2 (LoRA는 원래 가중치를 얼려 기울기, 상태가 없음)
    #         QLoRA의 파라미터당 비트 = 4 + 8 ÷ 64 + 32 ÷ (64 × 256)
    #           4비트 값 + 블록 64개마다 8비트 상수 + 그 상수 256개마다 32비트 상수
    #         10^9 = 10의 9제곱, 파이썬은 거듭제곱을 **로 씀 (위 예의 8 * 10 ** 9와 같은 꼴)
    #         파이썬의 ^는 거듭제곱이 아닌 다른 연산이라 그대로 쓰면 TypeError가 나거나 엉뚱한 값이 나옴
    #           예) 10 ^ 9는 1,000,000,000이 아니라 3이 됨
    #         ×는 *, ÷는 /로 씀
    #   힌트: 정적 메모리(GB) = 파라미터 수 × 파라미터당 바이트 ÷ 10^9
    #         ① QLoRA 파라미터당 비트 = 4 + 8 ÷ 64 + 32 ÷ (64 × 256)     ← 4 + 0.125 + 0.002 = 4.127비트
    #         ② Full = 파라미터 수 × BYTES_FULL ÷ 10^9
    #         ③ LoRA = 파라미터 수 × BYTES_BF16 ÷ 10^9
    #         ④ QLoRA = 파라미터 수 × (①의 비트 ÷ 8) ÷ 10^9            ← 비트 ÷ 8 = 바이트
    #         ⑤ 키가 qlora_bits, full_gb, lora_gb, qlora_gb인 dict에 ①~④ 값을 차례로 담아 return
    #   힌트: LoRA, QLoRA는 원래 가중치 몫만 셈 (어댑터 몫은 1% 안팎이라 뺌)
    #         활성화 메모리는 이 어림에서 뺌
    #   힌트: --self-test가 8B 모델 → 128 GB, 16 GB, 약 4.1 GB와 대조
    qlora_bits = 4 + 8 / 64 + 32 / (64 * 256)   # 4비트 값 + 블록 상수 + 상수의 상수
    return {"qlora_bits": qlora_bits,
            "full_gb": n_params * BYTES_FULL / 10 ** 9,
            "lora_gb": n_params * BYTES_BF16 / 10 ** 9,
            "qlora_gb": n_params * (qlora_bits / 8) / 10 ** 9}   # 비트 ÷ 8 = 바이트


def plan_steps(n_rows, batch, accum, epochs):
    """학습이 몇 step 돌지 어림.

    입력
      n_rows: 학습 건수
      batch: 배치 크기
      accum: 그래디언트 누적 수
      epochs: epoch 수
    반환: dict
      effective_batch: 배치 × 누적
      steps_per_epoch: 올림(n_rows ÷ 유효 배치) (마지막 덜 찬 묶음도 한 step)
      total_steps: epoch당 step × epochs
    """
    # TODO(3): 유효 배치 → epoch당 step(올림) → 전체 step
    #   힌트: n_rows = 학습 건수, batch = 배치 크기, accum = 그래디언트 누적 수, epochs = epoch 수
    #         math.ceil(수) = 올림 (75.5 → 76)
    #         예) 400건, 배치 8, 누적 1, 2 epoch → 400 ÷ 8 = 50 step × 2 epoch = 100 step
    #   힌트: ① 유효 배치 = 배치 × 누적
    #         ② epoch당 step = 올림(학습 건수 ÷ 유효 배치)
    #         ③ 전체 step = epoch당 step × epoch 수
    #         ④ 키가 effective_batch, steps_per_epoch, total_steps인 dict에 ①~③ 값을 차례로 담아 return
    #   힌트: 올림을 쓰는 까닭: 마지막 덜 찬 묶음도 한 step
    #         예) 401건, 배치 8이면 남은 1건도 한 step이라 epoch당 51 step
    #   힌트: --self-test가 400건, 배치 8, 2 epoch → 100 step과 대조
    #         배치 4, 누적 4이면 유효 배치 4 × 4 = 16
    #         본 학습 뒤 실제 step 수와 같은지 debug_main이 확인
    effective_batch = batch * accum
    steps_per_epoch = math.ceil(n_rows / effective_batch)   # 마지막 덜 찬 묶음도 한 step
    return {"effective_batch": effective_batch, "steps_per_epoch": steps_per_epoch,
            "total_steps": steps_per_epoch * epochs}


# ---------- --self-test: 덱의 예 숫자와 대조 (GPU 없이) ----------
def self_test():
    """TODO(1), (2), (3)을 손계산 예로 확인.

    입력: 없음
    반환: 없음 (값이 다르면 assert에서 멈춤)
    """
    layer = lora_layer(1024, 1024, 16, 32)                 # TODO(1)
    print("[self-test] TODO(1) 1,024 × 1,024 층, r 16:", layer)
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert layer["lora_params"] == 32768, "16 × (1,024 + 1,024) = 32,768"
    assert abs(layer["ratio"] - 0.03125) < 0.000001, "32,768 ÷ 1,048,576 = 3.1%"
    assert layer["scale"] == 2, "배율 32 ÷ 16 = 2"
    double = lora_layer(1024, 1024, 32, 32)
    assert double["lora_params"] == 2 * layer["lora_params"], "r을 2배로 하면 파라미터도 2배"
    memory = static_memory(8 * 10 ** 9)                    # TODO(2)
    print("[self-test] TODO(2) 8B 모델:", memory)
    assert abs(memory["full_gb"] - 128) < 0.001, "8B × 16바이트 = 128 GB"
    assert abs(memory["lora_gb"] - 16) < 0.001, "8B × 2바이트 = 16 GB"
    assert abs(memory["qlora_bits"] - 4.127) < 0.001, "4 + 0.125 + 0.002 = 4.127비트"
    assert abs(memory["qlora_gb"] - 4.127) < 0.01, "8B × 0.516바이트 ≈ 4.1 GB"
    steps = plan_steps(400, 8, 1, 2)                       # TODO(3)
    print("[self-test] TODO(3) 400건, 배치 8, 누적 1, 2 epoch:", steps)
    assert steps["total_steps"] == 100, "400 ÷ 8 = 50 step × 2 epoch = 100"
    leftover = plan_steps(401, 8, 1, 2)                    # 8건씩 묶으면 1건이 남는 경우
    assert leftover["steps_per_epoch"] == 51, "남은 1건도 한 step (올림)"
    accum_4 = plan_steps(400, 4, 4, 1)                     # 배치 4, 누적 4
    assert accum_4["effective_batch"] == 16, "유효 배치 4 × 4 = 16"
    accum_8 = plan_steps(400, 2, 8, 1)                     # 배치 2, 누적 8
    assert accum_8["steps_per_epoch"] == 25, "유효 배치 16이면 400 ÷ 16 = 25"
    print("[PASS] ex05 self-test")


# ---------- 제공 함수 ----------
def messages_of(rows):
    """티켓 dict 리스트에서 messages만 모음.

    입력: rows: 티켓 dict의 리스트
    반환: 메시지 리스트의 리스트
    """
    messages = []
    for row in rows:
        messages.append(row["messages"])
    return messages


def evaluate_adapter(adapter, rows):
    """bf16 모델에 어댑터를 얹어 평가 티켓의 점수를 잼.

    입력
      adapter: 어댑터 폴더
      rows: 평가 티켓 dict의 리스트
    반환: 지표 dict (json_valid, category_acc, priority_acc, exact_acc 등)
    """
    tokenizer = train.load_tokenizer()
    model = train.load_model(train.BASE_MODEL, False, adapter)
    score = train.eval_domain(model, tokenizer, rows)
    model = None
    train.free_gpu()
    return score


def load_memory(four_bit):
    """모델을 올리기만 했을 때 텐서가 차지한 GPU 메모리 (가중치 몫).

    입력: four_bit: True면 4비트, False면 bf16
    반환: GiB 값
    """
    train.reset_gpu_peak()
    model = train.load_model(train.BASE_MODEL, four_bit)
    used = train.gpu_peak_gib()
    model = None
    train.free_gpu()
    return used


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
    """실행 인자에 따라 self-test만, 또는 본 학습, --compare.

    입력: 없음 (실행 인자는 setup_args가 읽음)
    반환: 없음
    """
    args = setup_args()
    self_test()                                 # GPU를 쓰기 전에 TODO(1), (2), (3)부터 확인
    if args.self_test:
        return
    data = setup_data()
    if args.compare:
        rows = run_compare(data, args.steps)
        log_compare(rows)
        debug_compare(rows, args.steps)
    else:
        result = run_main(data)
        viz_loss(result, "QLoRA r 16", "ex05_loss_curve.png")
        debug_main(result)


def setup_args():
    """실행 인자 읽기: --self-test, --compare, --steps(비교 step 수, 기본 30).

    입력: 없음
    반환: 실행 인자
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--steps", type=int, default=30)
    return parser.parse_args()


def setup_data():
    """학습, 검증, 평가 데이터를 읽음.

    입력: 없음
    반환: dict {"train": 학습 행, "val": 검증 행, "test": 평가 행}
    """
    data = {"train": tickets.load_split("train"), "val": tickets.load_split("val"),
            "test": tickets.load_split("test")}
    print(f"[데이터] 학습 {len(data['train'])}건, 검증 {len(data['val'])}건, "
          f"평가 {len(data['test'])}건")
    return data


def run_main(data):
    """QLoRA 2 epoch 학습 → outputs/adapter_sft, results/ex05_train.json.

    입력: data: setup_data 결과
    반환: train.train_sft 결과 dict (+ plan, memory_estimate)
    """
    plan = plan_steps(len(data["train"]), BATCH, ACCUM, EPOCHS)   # TODO(3)
    print(f"[어림] 유효 배치 {plan['effective_batch']}, epoch당 {plan['steps_per_epoch']} step, "
          f"전체 {plan['total_steps']} step")
    result = train.train_sft(messages_of(data["train"]), messages_of(data["val"]),
                             ax.output_path("adapter_sft"), True, R, ALPHA, LR, EPOCHS, BATCH)
    result["plan"] = plan
    result["memory_estimate"] = static_memory(result["total_params"])   # TODO(2)
    ax.save_json(result, ax.result_path("ex05_train.json"))
    memory = result["memory_estimate"]
    print(f"[학습] {result['steps']} step, {result['elapsed_s']}초, "
          f"텐서 최대 {result['peak_vram_gb']} GiB")
    print(f"[학습] 학습 파라미터 {result['trainable_params']:,} / 전체 {result['total_params']:,}"
          f" = {result['trainable_pct']:.3f}%")      # :, = 세 자리마다 쉼표, :.3f = 소수 셋째 자리까지 표시
    # :.2f = 소수 둘째 자리까지 표시
    print(f"[어림] 이 모델의 정적 메모리: Full {memory['full_gb']:.2f} GB, "
          f"LoRA {memory['lora_gb']:.2f} GB, QLoRA {memory['qlora_gb']:.2f} GB")
    # [:2] = 앞의 2개, [-1:] = 마지막 1개 (리스트에서 잘라 낸 리스트)
    print("[손실] train", result["train_loss"][:2], "…", result["train_loss"][-1:])
    print("[손실] eval ", result["eval_loss"][:2], "…", result["eval_loss"][-1:])
    return result


def run_compare(data, steps):
    """같은 step 수를 4비트와 bf16으로 학습하고, 올린 직후 메모리와 평가 점수까지 잼.

    입력
      data: setup_data 결과
      steps: 학습 step 수
    반환: 비교 행 리스트 (4비트, bf16 순) → results/ex05_qlora_vs_lora.json
    """
    rows = []
    for four_bit in [True, False]:
        name = "cmp_b"
        if four_bit:
            name = "cmp_q"
        loaded = load_memory(four_bit)
        result = train.train_sft(messages_of(data["train"]), messages_of(data["val"]),
                                 ax.output_path(name), four_bit, R, ALPHA, LR, EPOCHS, BATCH,
                                 steps)
        score = evaluate_adapter(ax.output_path(name), data["test"])
        row = {"four_bit": four_bit, "steps": result["steps"], "elapsed_s": result["elapsed_s"],
               "load_gib": loaded, "peak_vram_gb": result["peak_vram_gb"],
               "trainable_params": result["trainable_params"],
               "last_eval_loss": result["eval_loss"][-1][1],     # [-1] = 마지막 기록
               "exact_acc": score["exact_acc"]}
        print(row)
        rows.append(row)
    ax.save_json(rows, ax.result_path("ex05_qlora_vs_lora.json"))
    return rows


def log_compare(rows):
    """4비트와 bf16 비교표를 화면에 보임.

    입력: rows: run_compare 결과
    반환: 없음
    """
    print("\n" + "=" * 78)
    # :6s = 6칸 너비 글, :>5s = 5칸 오른쪽 맞춤 글, :5d = 5칸 정수, :6.1f = 6칸 소수 첫째 자리
    # :9.2f = 9칸 소수 둘째 자리, :10.4f = 10칸 소수 넷째 자리, :6.3f = 6칸 소수 셋째 자리
    print(f"{'설정':6s} {'step':>5s} {'초':>6s} {'올린 직후':>9s} {'학습 최대':>9s} "
          f"{'eval loss':>10s} {'exact':>6s}")
    for row in rows:
        label = "bf16"
        if row["four_bit"]:
            label = "4비트"
        print(f"{label:6s} {row['steps']:5d} {row['elapsed_s']:6.1f} {row['load_gib']:9.2f} "
              f"{row['peak_vram_gb']:9.2f} {row['last_eval_loss']:10.4f} {row['exact_acc']:6.3f}")
    print("(메모리 단위 GiB, 텐서가 차지한 값)")
    print("=" * 78)


def viz_loss(result, label, file_name):
    """학습 손실과 검증 손실 곡선을 그림 (세로축은 로그 눈금).

    입력
      result: train.train_sft 결과
      label: 범례 이름
      file_name: results/ 안의 그림 파일 이름
    반환: 없음
    """
    figure = plt.figure(figsize=(6, 3.5))       # 가로 6, 세로 3.5 인치
    chart = figure.add_subplot(1, 1, 1)
    steps = []
    losses = []
    for pair in result["train_loss"]:           # pair = [step, 손실]
        steps.append(pair[0])
        losses.append(pair[1])
    chart.plot(steps, losses, label=label + " train")
    steps = []
    losses = []
    for pair in result["eval_loss"]:
        steps.append(pair[0])
        losses.append(pair[1])
    chart.plot(steps, losses, "--o", ms=3, label=label + " eval")
    chart.set_xlabel("step")
    chart.set_ylabel("loss")
    chart.set_yscale("log")
    chart.legend()
    chart.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(ax.result_path(file_name), dpi=130)
    plt.close(figure)
    print("[그림]", ax.result_path(file_name))


def debug_main(result):
    """본 학습 결과 확인 → [PASS] 출력.

    입력: result: run_main 결과
    반환: 없음 (기준에 맞지 않으면 assert에서 멈춤)
    """
    first_train = result["train_loss"][0][1]
    last_train = result["train_loss"][-1][1]
    first_eval = result["eval_loss"][0][1]
    last_eval = result["eval_loss"][-1][1]
    assert result["steps"] == result["plan"]["total_steps"], "어림한 step 수와 실제 step 수가 다름"
    assert last_train < first_train, "학습 손실이 내려가지 않음"
    assert last_eval < first_eval, "검증 손실이 내려가지 않음"
    assert result["trainable_pct"] > 0.1, "학습 비율은 0.1%보다 커야 함"
    assert result["trainable_pct"] < 5, "학습 비율은 5%보다 작아야 함"
    assert result["peak_vram_gb"] < train.GPU_LIMIT_GIB, "GPU 메모리 상한 안"
    assert result["memory_estimate"]["qlora_gb"] < result["memory_estimate"]["lora_gb"], "어림"
    print(f"산출: {ax.result_path('ex05_train.json')}, {ax.result_path('ex05_loss_curve.png')}, "
          f"{ax.output_path('adapter_sft')}")
    print("[PASS] ex05")


def debug_compare(rows, steps):
    """비교 결과 확인 → [PASS] 출력.

    입력
      rows: run_compare 결과
      steps: 학습 step 수
    반환: 없음
    - 판정은 구성상 성립하는 것만: 같은 step, 같은 학습 파라미터 수, 4비트가 올린 직후 메모리가 작음
    - 학습 중 최대 메모리와 시간의 우열은 모델 크기에 따라 달라 판정에 넣지 않음
    """
    quantized = rows[0]
    plain = rows[1]
    assert quantized["steps"] == steps, "4비트 학습 step 수가 steps와 같아야 함"
    assert plain["steps"] == steps, "bf16 학습 step 수가 steps와 같아야 함"
    assert quantized["trainable_params"] == plain["trainable_params"], "학습 파라미터 수가 같음"
    assert quantized["load_gib"] < plain["load_gib"], "4비트는 올린 직후(가중치 몫) 메모리가 작음"
    print(f"산출: {ax.result_path('ex05_qlora_vs_lora.json')}")
    print("[PASS] ex05 (compare)")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
