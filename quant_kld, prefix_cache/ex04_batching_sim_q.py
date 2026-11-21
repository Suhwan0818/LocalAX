"""ex04 정적 배칭 vs 연속 배칭, 연속 할당 KV vs PagedAttention 시뮬레이터 (M5 이론 확인)

학습 목표
- GPU 없이 토큰 스텝 단위 시뮬레이션으로 수치 확인
  - ① 연속 배칭의 처리량, 대기 이득
  - ② KV 단편화(낭비율)
- 가정: 1스텝 = 배치 전체가 1토큰 생성 (디코드는 메모리 대역폭 병목 → 스텝 시간은 배치 크기와 거의 무관)
- 백분위: P_p = 작은 쪽부터 올림(p × n ÷ 100)번째 값

구현한 함수 2개 (요청 만들기, 백분위, 출력, 저장, 검증은 원래 제공)
- (1) simulate: 정적, 연속 배칭을 한 스텝씩 돌려 총 스텝, 스텝당 토큰, 슬롯 사용률, 대기 P50, P95 계산
- (2) kv_waste: 연속 예약(최대 길이)과 16토큰 블록 할당에서 예약만 하고 안 쓰는 KV 비율 계산

- 기호
  스텝: 배치 전체가 토큰을 1개씩 만드는 한 번
  슬롯: 배치 안의 자리 1개
  배치: 한 스텝에 함께 도는 요청 묶음
  P50, P95: 백분위(작은 쪽부터 50%, 95% 자리의 값)
  n: 값의 개수
  p: 백분위 숫자(50, 95)
  KV: 이전 토큰의 키와 값 캐시
  블록: PagedAttention이 KV를 나눠 주는 단위(16토큰)
  N: 요청 수
  B: 배치 크기(슬롯 수)
  tok/step: 스텝당 만든 토큰 수(처리량)
실행: pyc ex04_batching_sim_q.py   (GPU 불필요, 1초 이내)
산출: results/ex04_batching_sim.json
"""

import json
import random

import serving_utils

SEED = 0            # 난수 씨앗(같은 값이면 요청 목록이 매번 같음)
N_REQ = 64          # 요청 수
MAX_BATCH = 8       # 배치 크기 = 한 스텝에 함께 도는 요청 수(슬롯 수)
BLOCK = 16          # PagedAttention 블록 크기(토큰)
MAX_LEN = 2048      # 연속 할당은 요청마다 최대 길이를 미리 예약


def make_requests(n=N_REQ, seed=SEED):
    """출력 길이가 제각각인 요청 목록을 만듦(짧은 답 다수 + 긴 답 일부).

    입력
      n: 요청 수
      seed: 난수 씨앗
    반환: 요청 리스트 — 요청 = {"id": 번호, "arrive": 도착 스텝, "out": 출력 토큰 수}
    """
    rnd = random.Random(seed)
    reqs = []
    # 2스텝마다 요청 1개 도착
    # 난수는 i 순서대로 1번씩 뽑음
    for i in range(n):
        out_tokens = rnd.choice([16, 32, 64, 128, 512])
        reqs.append({"id": i, "arrive": i * 2, "out": out_tokens})
    return reqs


def percentile(values, p):
    """백분위 P_p = 작은 쪽부터 순위 올림(p × n ÷ 100)번째 값.

    입력
      values: 숫자 리스트
      p: 백분위 숫자(예: 50, 95)
    반환: 그 순위의 값 (예: 64건이면 P50 = 32번째, P95 = 61번째)
    """
    ordered = sorted(values)                    # 작은 쪽부터 정렬(원본 리스트는 그대로)
    # 순위 = p × n ÷ 100 올림 (// 는 몫만 남기는 나눗셈)
    # 순위는 1부터 셈
    rank = (p * len(ordered) + 99) // 100
    return ordered[rank - 1]                    # 순위 r번째 = 인덱스 r − 1


def sort_by_arrival(reqs):
    """요청을 도착 스텝이 빠른 순으로 늘어놓은 새 리스트를 만듦(같은 스텝이면 원래 순서 유지).

    입력: reqs: 요청 리스트
    반환: 도착 순 요청 리스트(원본은 그대로)
    """
    ordered = []
    for request in reqs:
        placed = []        # request를 제자리에 끼워 넣은 새 리스트
        inserted = False   # request를 이미 넣었는지
        for other in ordered:
            if not inserted and other["arrive"] > request["arrive"]:   # 자기보다 늦게 도착한 첫 요청 앞에 넣음
                placed.append(request)
                inserted = True
            placed.append(other)
        if not inserted:   # 자기보다 늦은 요청이 없으면 맨 뒤
            placed.append(request)
        ordered = placed
    return ordered


def simulate(reqs, mode):
    """배칭을 한 스텝씩 흉내 냄.

    입력
      reqs: 요청 리스트
      mode: "static"(배치가 모두 끝나야 다음 배치) / "continuous"(빈자리를 매 스텝 채움)
    반환: 결과 dict
      mode
      steps(총 스텝)
      tokens_per_step(스텝당 토큰)
      slot_util(슬롯 사용률)
      wait_p50, wait_p95(대기 스텝의 백분위)
    """
    # 준비물
    pending = sort_by_arrival(reqs)   # 도착 순으로 줄 선 대기열
    next_index = 0                    # 대기열에서 다음에 들어갈 요청의 위치
    running = []                      # 지금 배치 안에서 도는 요청(슬롯)들
    waits = []                        # 끝난 요청마다 "도착 후 시작까지 기다린 스텝"
    t = 0                             # 현재 스텝(시계)
    busy_slots = 0                    # 스텝마다 찬 슬롯 수를 모두 더한 값

    # 대기 중인 요청이 남았거나, 아직 도는 요청이 있으면 계속
    while next_index < len(pending) or len(running) > 0:
        # ① 새 요청을 받아도 되나?
        #    continuous(연속): 빈자리가 생기면 언제든 받음
        #    static(정적): 지금 배치가 "전부" 끝나서 비었을 때만 받음
        if mode == "continuous":
            can_admit = True
        else:
            can_admit = len(running) == 0

        # ② 받을 수 있으면 빈 슬롯이 찰 때까지 대기열 앞에서부터 넣음
        if can_admit:
            while len(running) < MAX_BATCH and next_index < len(pending):
                request = pending[next_index]
                if request["arrive"] > t:   # 아직 도착 전인 요청은 못 넣음
                    break
                slot = {"id": request["id"], "arrive": request["arrive"], "out": request["out"],
                        "left": request["out"],   # 앞으로 만들어야 할 토큰 수
                        "start": t}               # 배치에 들어간(시작한) 스텝
                running.append(slot)
                next_index = next_index + 1

        # ③ 돌릴 요청이 하나도 없으면 다음 요청이 도착하는 스텝으로 시계를 건너뜀
        if len(running) == 0:
            t = pending[next_index]["arrive"]
            continue

        # ④ 한 스텝 진행: 배치 안의 요청이 모두 토큰을 1개씩 만듦
        t = t + 1
        busy_slots = busy_slots + len(running)
        for slot in running:
            slot["left"] = slot["left"] - 1

        # ⑤ 다 만든 요청(left == 0)은 빼고 대기 시간을 기록, 남은 요청만 다음 스텝으로
        still_running = []
        for slot in running:
            if slot["left"] == 0:
                waits.append(slot["start"] - slot["arrive"])
            else:
                still_running.append(slot)
        running = still_running

    # 끝난 뒤 지표 계산
    total_tokens = 0
    for request in reqs:
        total_tokens = total_tokens + request["out"]
    return {
        "mode": mode,
        "steps": t,
        "tokens_per_step": total_tokens / t,          # 스텝당 평균 토큰 = 처리량
        "slot_util": busy_slots / (t * MAX_BATCH),    # 찬 칸 ÷ 전체 칸
        "wait_p50": percentile(waits, 50),
        "wait_p95": percentile(waits, 95),
    }


def kv_waste(reqs, prompt=200):
    """연속 예약과 16토큰 블록 할당에서, 예약했지만 안 쓰는 KV 비율(낭비율)을 계산.

    입력
      reqs: 요청 리스트
      prompt: 요청마다 붙는 프롬프트 토큰 수
    반환: 결과 dict
      used_tokens(실제 사용)
      contiguous_reserved(연속 예약)
      paged_reserved(블록 예약)
      contiguous_waste, paged_waste(낭비율 0~1)
    """
    used = 0    # 실제로 쓴 토큰 합
    paged = 0   # 블록(16토큰) 단위로 예약한 토큰 합
    for request in reqs:
        tokens = prompt + request["out"]   # 이 요청이 실제로 쓰는 토큰 = 프롬프트 + 출력
        used = used + tokens
        # 필요한 블록 수 = tokens ÷ 16 을 "올림"
        # (a + b - 1) // b 는 정수 나눗셈으로 올림을 하는 흔한 공식
        # 예) 216토큰 → (216 + 15) // 16 = 14블록 = 224토큰 예약(8토큰만 남음)
        blocks = (tokens + BLOCK - 1) // BLOCK
        paged = paged + blocks * BLOCK

    # 연속 할당: 요청이 얼마나 길어질지 모르니 요청마다 최대 길이(2048)를 통째로 잡아 둠
    contiguous = len(reqs) * MAX_LEN

    # 낭비율 = 1 − (실제 사용 ÷ 예약) → 예약했지만 안 쓴 비율
    return {
        "used_tokens": used,
        "contiguous_reserved": contiguous,
        "paged_reserved": paged,
        "contiguous_waste": 1 - used / contiguous,
        "paged_waste": 1 - used / paged,
    }


# ---------- wrapper 이름표 ----------
# 실제 동작
#   setup_: 준비
#   run_: 실행
#   save_: 저장
# 디버깅, 로그, 시각화
#   debug_: 검증
#   log_: 화면 출력
#   viz_: 그래프
def main():
    reqs = make_requests()
    static_result = simulate(reqs, "static")
    continuous_result = simulate(reqs, "continuous")
    kv = kv_waste(reqs)
    log_report(static_result, continuous_result, kv)
    save_results(static_result, continuous_result, kv)
    debug_check_results(static_result, continuous_result, kv)


def log_report(static_result, continuous_result, kv):
    """정적, 연속 배칭 결과 한 줄씩과 KV 낭비율을 화면에 출력."""
    for result in [static_result, continuous_result]:
        mode = result["mode"]
        steps = result["steps"]
        tokens_per_step = result["tokens_per_step"]
        slot_util = result["slot_util"]
        wait_p50 = result["wait_p50"]
        wait_p95 = result["wait_p95"]
        # f-string 서식
        #   {mode:10}: 10칸에 맞춤
        #   {steps:5}: 5칸 오른쪽 맞춤
        #   {x:.2f}: 소수 2자리
        #   {x:.0%}: 백분율
        line = f"{mode:10} steps {steps:5}  tok/step {tokens_per_step:.2f}"
        line = line + f"  slot util {slot_util:.0%}  wait p50 {wait_p50} p95 {wait_p95}"
        print(line)
    contiguous_waste = kv["contiguous_waste"]
    paged_waste = kv["paged_waste"]
    # {x:.1%} = 백분율 소수 1자리 (0.8207 → 82.1%)
    print(f"KV 낭비: 연속 예약 {contiguous_waste:.1%} vs PagedAttention {paged_waste:.1%}")


def save_results(static_result, continuous_result, kv):
    """결과를 results/ex04_batching_sim.json으로 저장."""
    out = {"static": static_result, "continuous": continuous_result, "kv": kv,
           "params": {"N": N_REQ, "B": MAX_BATCH, "block": BLOCK}}
    path = serving_utils.result_path("ex04_batching_sim.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


def debug_check_results(static_result, continuous_result, kv):
    """연속 배칭이 더 빠른지, 블록 할당의 낭비가 작은지 확인 → [PASS] 출력."""
    static_speed = static_result["tokens_per_step"]
    continuous_speed = continuous_result["tokens_per_step"]
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert continuous_speed > static_speed, "연속 배칭 처리량이 더 높아야 함"
    assert kv["paged_waste"] < 0.05, "블록 할당의 낭비율은 5%보다 작아야 함"
    assert kv["contiguous_waste"] > 0.05, "연속 예약의 낭비율은 5%보다 커야 함"
    print("[PASS] ex04")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
