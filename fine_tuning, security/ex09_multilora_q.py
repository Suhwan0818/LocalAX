"""ex09 멀티 LoRA 서빙: 어댑터 여러 개를 요청마다 골라 쓰고 병합본과 견주기 (M14 실습 3)

학습 목표
- 서버 하나에 원래 모델(GGUF)을 한 번 올리고 어댑터(GGUF) 여러 개를 함께 올림
  - 요청마다 어댑터를 고름: 고른 어댑터만 scale 1, 나머지는 0
  - 어댑터별로 점수, 지연(p50, p95), 동시 4요청 처리량을 같은 평가 티켓으로 잼
- 병합: W′ = W₀ + (α ÷ r) × B × A 를 작은 행렬로 손계산
  - --merge: adapter_sft를 원래 모델에 합친 모델을 따로 올려, 어댑터를 얹은 답과 글자까지 같은지 견줌
- 덱 상세본의 장: 'LoRA 병합(Merge)의 원리', '병합 단일 모델 vs 기저 + 멀티 LoRA',
  '어댑터 분리 vs 병합 단일 모델', '멀티 LoRA 서빙(Multi-LoRA Serving)', '멀티 LoRA가 가능한 이유와 비용'

TODO (q에서 비우는 함수 2개, 변환, 서버, 요청, 저장은 제공)
- TODO(1) merge_weight: W′ = W₀ + (α ÷ r) × B × A (리스트로 만든 작은 행렬)
- TODO(2) pick_scales: 요청에 실을 어댑터 scale 리스트 (고른 것만 1.0)
- --self-test는 TODO(1), (2)를 손계산과 먼저 대조 (GPU 불필요)

- 기호
  W₀: 원래 가중치 행렬 (d_out × d_in)
  d_out: 출력 차원 = W₀의 행 수
  d_in: 입력 차원 = W₀의 열 수
  A: LoRA 행렬 (r × d_in), B: LoRA 행렬 (d_out × r)
  r: LoRA 랭크 (16), α(alpha): 크기 조절 값 (32), 배율 = α ÷ r
  W′: 병합한 가중치 (d_out × d_in)
  scale: 요청 하나에서 어댑터를 얼마나 적용할지 (1.0 = 적용, 0.0 = 적용하지 않음)
  base: 어댑터 없이 원래 모델만
  GGUF: llama.cpp의 모델 파일 형식
  p50, p95: 요청 하나의 지연을 작은 순으로 늘어놓았을 때 50%, 95% 자리 값 (초)
  rps_c4: 요청 4개를 함께 보냈을 때 초당 처리 건수
  exact_acc: 범주와 우선순위가 둘 다 맞은 비율
  글자 일치율: 두 서버의 답 글이 글자까지 같은 비율
실행: pyc ex09_multilora_q.py --self-test   (병합 식과 어댑터 고르기 대조, GPU 불필요)
      pyc ex09_multilora_q.py               (어댑터 서버로 base와 어댑터별 측정)
      pyc ex09_multilora_q.py --merge       (위 측정 + 병합본 비교)
산출: results/ex09_multilora.json, outputs/student_bf16.gguf, outputs/adapter_*.gguf,
      outputs/merged_sft, outputs/merged_sft.gguf (--merge)
"""

import argparse
import os
import time

import axlab_common as ax
import serving_utils
import ticket_common as tickets
import train_common as train

ADAPTERS = ["sft", "distill", "grpo"]   # 이름 → outputs/adapter_<이름> (있는 것만 올림)
MAX_TOKENS = 48                         # 답의 최대 토큰 수
WORKERS = 4                             # 함께 보내는 요청 수


def merge_weight(w0, a, b, alpha, r):
    """LoRA를 원래 가중치에 합친 행렬.

    입력
      w0: 원래 가중치 (d_out × d_in, 리스트의 리스트)
      a: LoRA A (r × d_in), b: LoRA B (d_out × r)
      alpha, r: 크기 조절 값, 랭크
    반환: W′ = W₀ + (α ÷ r) × B × A (d_out × d_in, 소수 넷째 자리)
    """
    # TODO(1): 칸 (i, j)마다 W₀[i][j] + 배율 × (B의 i행과 A의 j열의 곱의 합)
    #   힌트: w0 = 원래 가중치 W₀ (d_out × d_in, 리스트의 리스트)
    #         a = LoRA A (r × d_in)
    #         b = LoRA B (d_out × r)
    #         w0[i][j] = i행 j열의 값, len(w0) = 행 수, len(w0[0]) = 열 수
    #         예) w0 = [[1.0]], a = [[0.4]], b = [[0.5]], alpha 2, r 1 → 1.0 + 2 × (0.5 × 0.4) = 1.4
    #   힌트: ① 배율 α ÷ r을 구함
    #            결과 행렬을 담을 빈 리스트를 만듦
    #         ② 바깥 루프는 W₀의 행 번호를 0부터 하나씩 돎
    #            행마다 그 행의 값을 담을 빈 리스트를 만듦
    #         ③ 가운데 루프는 W₀의 열 번호를 0부터 하나씩 돎
    #            칸마다 B × A의 그 칸 값을 0에서 시작함
    #         ④ 안쪽 루프는 랭크 번호를 0부터 r − 1까지 돎
    #            B의 (행, 랭크) 값 × A의 (랭크, 열) 값을 더함   ← B × A의 (i, j) 칸
    #         ⑤ 안쪽 루프가 끝나면 W₀의 그 칸 + 배율 × 위에서 더한 값을 행 리스트에 추가함 (소수 넷째 자리까지)
    #         ⑥ 가운데 루프가 끝나면 그 행 리스트를 결과 행렬에 추가함
    #         ⑦ 바깥 루프가 끝나면 결과 행렬을 return
    #   힌트: 병합한 가중치와 분리한 어댑터는 같은 출력을 냄
    #   힌트: --self-test가 칸 하나 1.0 + 2 × (0.5 × 0.4) = 1.4와 대조
    #         r 2인 예(답 11)로 랭크마다 더했는지도 확인
    scale = alpha / r
    merged = []
    for i in range(len(w0)):            # 행
        row = []
        for j in range(len(w0[0])):     # 열
            ba = 0.0
            for k in range(r):          # (B × A)의 (i, j) 칸 = 랭크마다 곱해서 더함
                ba = ba + b[i][k] * a[k][j]
            row.append(round(w0[i][j] + scale * ba, 4))
        merged.append(row)
    return merged


def pick_scales(names, chosen):
    """요청 하나에 실을 어댑터 scale 리스트.

    입력
      names: 서버에 올린 어댑터 이름 리스트 (올린 순서 = 어댑터 번호)
      chosen: 쓸 어댑터 이름 ("base"면 어댑터 없이)
    반환: [{"id": 번호, "scale": 1.0 또는 0.0}, …] (고른 것만 1.0)
    """
    # TODO(2): 번호마다 이름이 chosen과 같으면 1.0, 아니면 0.0
    #   힌트: names = 서버에 올린 어댑터 이름 리스트 (올린 순서 = 어댑터 번호)
    #         chosen = 쓸 어댑터 이름
    #         예) names = ["sft", "distill", "grpo"], chosen = "distill"
    #             → [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 1.0}, {"id": 2, "scale": 0.0}]
    #   힌트: ① 결과를 담을 빈 리스트를 만듦
    #         ② 어댑터 번호를 0부터 names의 개수 − 1까지 하나씩 돌며 아래를 함
    #            그 번호의 이름이 chosen과 같으면 scale 값 1.0, 아니면 0.0으로 정함   ← 고른 것만 1.0
    #            {"id": 번호, "scale": scale 값}을 리스트에 추가함 (키는 글자 그대로)
    #         ③ 다 돌면 그 리스트를 return
    #   힌트: scale 1.0 = 적용, 0.0 = 적용하지 않음
    #   힌트: --self-test가 ["sft", "distill", "grpo"]에서 distill → 0.0, 1.0, 0.0인지 확인
    #         "base"면 모두 0.0 (어댑터 없이 원래 모델)
    scales = []
    for i in range(len(names)):
        scale = 0.0
        if names[i] == chosen:   # 고른 것만 적용
            scale = 1.0
        scales.append({"id": i, "scale": scale})
    return scales


# ---------- --self-test: 손계산과 대조 (GPU 없이) ----------
def self_test():
    """TODO(1), (2)를 손계산으로 확인.

    입력: 없음
    반환: 없음 (값이 다르면 assert에서 멈춤)
    """
    one = merge_weight([[1.0]], [[0.4]], [[0.5]], 2, 1)                 # TODO(1)
    print("[self-test] TODO(1) 칸 하나: 1.0 + 2 × (0.5 × 0.4) =", one[0][0])
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert one == [[1.4]], "1.0 + 2 × 0.2 = 1.4"
    w0 = [[1.0, 0.0], [0.0, 1.0]]
    a = [[1.0, 2.0]]                       # r 1 × d_in 2
    b = [[0.5], [-1.0]]                    # d_out 2 × r 1
    merged = merge_weight(w0, a, b, 2, 1)
    print("[self-test] TODO(1) 2 × 2:", merged)
    assert merged == [[2.0, 2.0], [-2.0, -3.0]], "W₀ + 2 × B × A"
    a = [[1.0], [2.0]]                     # r 2 × d_in 1
    b = [[3.0, 4.0]]                       # d_out 1 × r 2
    rank_two = merge_weight([[0.0]], a, b, 2, 2)
    print("[self-test] TODO(1) r 2: 0.0 + (2 ÷ 2) × (3 × 1 + 4 × 2) =", rank_two[0][0])
    assert rank_two == [[11.0]], "(2 ÷ 2) × (3 × 1 + 4 × 2) = 11, 랭크마다 더했는지와 ÷ r를 확인"
    names = ["sft", "distill", "grpo"]
    picked = pick_scales(names, "distill")                             # TODO(2)
    print("[self-test] TODO(2) distill:", picked)
    expected = [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 1.0}, {"id": 2, "scale": 0.0}]
    assert picked == expected, "distill(번호 1)만 1.0이고 나머지는 0.0이어야 함 (번호는 0부터 셈)"
    base_picked = pick_scales(names, "base")
    print("[self-test] TODO(2) base:", base_picked)
    base_expected = serving_utils.lora_scales({"adapters": names}, "base")
    assert base_picked == base_expected, '"base"면 모두 0.0이어야 함 (도우미 lora_scales와 같아야 함)'
    assert picked == serving_utils.lora_scales({"adapters": names}, "distill"), "도우미와 같음"
    print("[PASS] ex09 self-test")


# ---------- 제공 함수 ----------
def run_choice(server, rows, chosen):
    """어댑터 하나를 골라 평가 티켓을 하나씩 보내고(지연), 다시 4개씩 함께 보냄(처리량).

    입력: server: 서버 dict, rows: 평가 티켓, chosen: 어댑터 이름 ("base" = 없음)
    반환: {"score": 지표 dict, "preds": 답 글 리스트}
    """
    scales = None
    if len(server["adapters"]) > 0:
        scales = pick_scales(server["adapters"], chosen)                 # TODO(2)
    preds = []
    seconds = []
    lists = []
    for row in rows:                             # 하나씩 → 요청 하나의 지연
        messages = tickets.to_messages(row)
        lists.append(messages)
        reply = serving_utils.chat(server["base_url"], messages, MAX_TOKENS, 0.0, None, scales)
        preds.append(reply["text"])
        seconds.append(reply["seconds"])
    start = time.time()
    replies = serving_utils.chat_many(server["base_url"], lists, MAX_TOKENS, 0.0, None, WORKERS,
                                      scales)
    wall = time.time() - start
    errors = 0
    for reply in replies:
        if reply["error"] != "":
            errors = errors + 1
    assert errors == 0, "동시 요청에 오류가 있음"
    score = tickets.score_predictions(rows, preds)
    score["p50_s"] = round(tickets.percentile(seconds, 50), 4)
    score["p95_s"] = round(tickets.percentile(seconds, 95), 4)
    score["rps_c4"] = round(len(rows) / wall, 2)
    return {"score": score, "preds": preds}


# ---------- wrapper 이름표 ----------
# 실제 동작
#   setup_: 준비
#   run_: 실행
#   save_: 저장
# 디버깅, 로그
#   debug_: 검증
#   log_: 화면 출력
def main():
    """실행 인자에 따라 self-test만, 또는 어댑터 서버 측정 (+ 병합본 비교).

    입력: 없음 (실행 인자는 setup_args가 읽음)
    반환: 없음
    """
    args = setup_args()
    self_test()                                 # 서버를 켜기 전에 TODO(1), (2)부터 확인
    if args.self_test:
        return
    rows = tickets.load_split("test")
    if args.n > 0:
        rows = rows[:args.n]                    # [:n] = 앞에서 n개
    folders = setup_adapters()
    if "sft" not in folders:
        print("[안내] outputs/adapter_sft가 없음")
        print("조치: pyc ex05_qlora_train_q.py 를 먼저 실행")
        return
    adapters = run_convert(folders)
    measured = run_adapters(adapters, rows)
    merged = None
    if args.merge:
        merged = run_merged(rows, measured)
    save_result(measured, merged)
    log_result(measured, merged)
    debug_check(measured, merged)


def setup_args():
    """실행 인자 읽기: --n(평가 건수, 0 = 전부), --merge, --self-test.

    입력: 없음
    반환: 실행 인자
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=0)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def setup_adapters():
    """outputs/에 있는 어댑터 폴더를 찾음.

    입력: 없음
    반환: {이름: 폴더} (ADAPTERS 가운데 있는 것만)
    """
    folders = {}
    for name in ADAPTERS:
        folder = ax.output_path("adapter_" + name)
        if os.path.exists(os.path.join(folder, "adapter_config.json")):
            folders[name] = folder
    return folders


def run_convert(folders):
    """원래 모델과 어댑터를 GGUF로 바꿈 (이미 있고 원본보다 새것이면 건너뜀).

    입력: folders: {이름: 어댑터 폴더}
    반환: {"base": 원래 모델 GGUF 경로, "list": [{"name", "path"}]}
    """
    base = serving_utils.convert_model_to_gguf(serving_utils.STUDENT_REPO,
                                               ax.output_path("student_bf16.gguf"))
    print(f"[변환] 원래 모델 {base['size_mb']} MB, 건너뜀 {base['skipped']}")
    adapters = []
    for name in folders:
        out = ax.output_path("adapter_" + name + ".gguf")
        done = serving_utils.convert_adapter_to_gguf(folders[name], out)
        print(f"[변환] {name} {done['size_mb']} MB, 건너뜀 {done['skipped']}")
        adapters.append({"name": name, "path": done["path"]})
    return {"base": base["path"], "list": adapters}


def run_adapters(adapters, rows):
    """어댑터 서버를 켜고 base와 어댑터마다 측정 → 서버를 끔.

    입력: adapters: run_convert 결과, rows: 평가 티켓
    반환: {이름: {"score", "preds"}} + "_server": GPU 메모리
    """
    server = serving_utils.start_lora_server(adapters["base"], adapters["list"], "ex09_lora.log")
    print(f"[서버] 어댑터 {server['adapters']}")
    measured = {"_server": {"gpu_mib": ax.gpu_mem_used_mib()}}
    choices = ["base"]
    for name in server["adapters"]:
        choices.append(name)
    for chosen in choices:
        print(f"[측정] {chosen}")
        measured[chosen] = run_choice(server, rows, chosen)
    serving_utils.stop_server(server)
    return measured


def run_merged(rows, measured):
    """adapter_sft를 합친 모델을 만들어 따로 올리고, 어댑터를 얹은 답과 견줌.

    입력: rows: 평가 티켓, measured: run_adapters 결과
    반환: 비교 dict
    - 어댑터 서버를 끈 뒤에 합침 (GPU 작업은 한 번에 하나)
    """
    merged = train.merge_adapter(ax.output_path("adapter_sft"), ax.output_path("merged_sft"))
    print(f"[병합] {merged['path']}")
    gguf = serving_utils.convert_model_to_gguf(merged["path"], ax.output_path("merged_sft.gguf"),
                                               "convert_merged.log")
    print(f"[변환] 병합본 {gguf['size_mb']} MB")
    server = serving_utils.start_lora_server(gguf["path"], [], "ex09_merged.log")
    result = run_choice(server, rows, "base")
    serving_utils.stop_server(server)
    adapter_preds = measured["sft"]["preds"]
    same_text = 0
    same_label = 0
    for index in range(len(rows)):
        if result["preds"][index].strip() == adapter_preds[index].strip():
            same_text = same_text + 1
        if tickets.parse_pred(result["preds"][index]) == tickets.parse_pred(adapter_preds[index]):
            same_label = same_label + 1
    return {"score": result["score"], "text_agree": round(same_text / len(rows), 4),
            "label_agree": round(same_label / len(rows), 4)}


def save_result(measured, merged):
    """결과를 results/ex09_multilora.json에 저장.

    입력: measured, merged: 앞 단계의 결과
    반환: 없음
    """
    scores = {}
    for name in measured:
        if name != "_server":
            scores[name] = measured[name]["score"]
    result = {"server": measured["_server"], "results": scores, "merged_vs_adapter": merged}
    ax.save_json(result, ax.result_path("ex09_multilora.json"))


def log_result(measured, merged):
    """어댑터별 표와 병합본 비교를 화면에 보임.

    입력: measured, merged: 앞 단계의 결과
    반환: 없음
    """
    print("\n고른 어댑터 | json  | category | priority | exact | p50(s) | p95(s) | rps_c4")
    for name in measured:
        if name == "_server":
            continue
        score = measured[name]["score"]
        # {:<11} = 왼쪽 맞춤 11칸, {:.3f} = 소수 셋째 자리
        print(f"{name:<11} | {score['json_valid']:.3f} | {score['category_acc']:.3f}    | "
              f"{score['priority_acc']:.3f}    | {score['exact_acc']:.3f} | "
              f"{score['p50_s']:.3f}  | {score['p95_s']:.3f}  | {score['rps_c4']}")
    gpu_mib = measured["_server"]["gpu_mib"]
    print(f"서버 하나, GPU 전체 사용량 {gpu_mib} MiB (원래 모델은 한 번만 올라감)")
    if merged is not None:
        score = merged["score"]
        print(f"[병합본] exact {score['exact_acc']:.3f}, p50 {score['p50_s']:.3f}초, "
              f"글자 일치율 {merged['text_agree']}, 라벨 일치율 {merged['label_agree']}")


def debug_check(measured, merged):
    """결과 확인 → [PASS] 출력.

    입력: measured, merged: 앞 단계의 결과
    반환: 없음 (기준에 맞지 않으면 assert에서 멈춤)
    - 꼴: base와 sft가 있고 지연 값이 양수
    - 실측에서 성립한 방향만 판정: sft가 base보다 노이즈 폭(0.05)보다 크게 높음,
      병합본은 어댑터 경로와 라벨이 거의 같음 (0.95 이상)
    """
    assert "base" in measured, "base 측정이 있어야 함"
    assert "sft" in measured, "sft 측정이 있어야 함"
    for name in measured:
        if name != "_server":
            assert measured[name]["score"]["p50_s"] > 0, "지연 값"
    gain = measured["sft"]["score"]["exact_acc"] - measured["base"]["score"]["exact_acc"]
    assert gain > 0.05, "sft 어댑터를 골랐는데 base보다 오르지 않음 (scale이 실렸는지 확인)"
    if merged is not None:
        assert merged["label_agree"] >= 0.95, "병합본과 어댑터 경로의 라벨이 많이 다름"
    print(f"산출: {ax.result_path('ex09_multilora.json')}")
    print("[PASS] ex09")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
