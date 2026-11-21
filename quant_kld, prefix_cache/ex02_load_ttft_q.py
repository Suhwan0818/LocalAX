"""ex02 동시 1→32명 부하: llama-server vs vLLM TTFT 비교 (M5 실습2)

학습 목표
- 같은 부하 스크립트로 엔진만 바꿔 TTFT, E2E 지연(P50, P95), 처리량(tok/s)을 동시성 1~32에서 측정
- 공정성: 같은 프롬프트, max_tokens, temperature 0, 같은 가중치 계열(양자화가 다르면 표에 밝힘)
- 백분위: P_p = 작은 쪽부터 올림(p × n ÷ 100)번째 값 (100건이면 P99 = 99번째)

구현한 함수 2개 (프롬프트, 백분위, 스윕, 저장, 그림, 검증은 원래 제공)
- (1) one_request: 요청 1건을 스트리밍으로 보내 첫 토큰 시각 = TTFT, 끝난 시각 = E2E, 토큰 수를 잼
- (2) run_level: 동시성 C로 max(8, 2C)건을 보내 TTFT, E2E의 P50, P95와 tok/s 계산

- 기호
  TTFT: 요청을 보낸 뒤 첫 토큰이 올 때까지의 시간
  E2E: 마지막 토큰까지의 시간
  tok/s: 초당 토큰 수(처리량)
  C: 동시성(동시에 진행 중인 요청 수)
  P50, P95: 백분위(작은 쪽부터 50%, 95% 자리의 값)
  n: 값의 개수
  p: 백분위 숫자
  스트리밍: 답을 조각조각 흘려 보내는 응답 방식(조각 1개 ≈ 토큰 1개)
  -np: llama-server 슬롯 수(동시에 처리할 요청 수)
  -c: 컨텍스트 길이(토큰, 슬롯들이 나눠 씀)
  -cb: 연속 배칭
  워밍업: 측정 전에 한 번 보내 두는 요청
실행: pyc ex02_load_ttft_q.py --launch-llama
          (llama-server를 -np 1, -np 32 두 구성으로 차례로 켜서 측정하고 끔)
      pyc ex02_load_ttft_q.py --base-url http://127.0.0.1:9500/v1 --model local-llm --label vllm
          (vLLM 서버를 켠 뒤 같은 스크립트로 측정)
          (켜기: bash start_vllm_server.sh, bash wait_server.sh vllm)
      환경 변수(선택)
          M5_LEVELS=1,4,8 (동시성 목록)
          M5_TARGET_REPO, M5_TARGET_FILE (다른 GGUF로 바꿀 때)
산출: results/ex02_load_<이름>.csv, .json, .png
      (--launch-llama면 이름 = llama, 아니면 --label 값)
"""

import argparse
import json
import time

import matplotlib
import matplotlib.pyplot as plt
import requests

import serving_utils

matplotlib.use("Agg")   # 그림을 화면에 띄우지 않고 파일로만 저장(화면 없는 서버용)

LEVELS = serving_utils.int_list_from_env("M5_LEVELS", [1, 2, 4, 8, 16, 32])   # 측정할 동시성 C 목록
MAX_TOKENS = 64        # 요청 1건의 출력 토큰 상한
TOPICS = ["PagedAttention", "연속 배칭", "프리픽스 캐싱", "추측 디코딩", "KV 캐시", "양자화",
          "FastAPI 스트리밍", "폐쇄망 배포", "컨테이너", "GPU 메모리", "토크나이저", "RadixAttention"]
# llama-server에 올릴 모델(HF 저장소, 그 안의 GGUF 파일)
# 환경 변수로 바꿀 수 있음
GGUF_REPO = serving_utils.env_or_default("M5_TARGET_REPO", "Qwen/Qwen3-8B-GGUF")
GGUF_FILE = serving_utils.env_or_default("M5_TARGET_FILE", "Qwen3-8B-Q4_K_M.gguf")
LLAMA_PORT = 9550      # --launch-llama가 쓰는 llama-server 포트(실습 포트는 9500~9600 범위)


def build_prompts(n):
    """요청 n개의 프롬프트를 만듦(주제 12개를 돌려 가며).

    입력: n: 요청 수
    반환: 프롬프트 리스트(길이 n)
    """
    prompts = []
    for i in range(n):
        topic = TOPICS[i % len(TOPICS)]   # % 는 나머지 → 주제 12개를 처음부터 다시 돌려 씀
        prompts.append(f"{topic}을(를) 신입 개발자에게 3문장으로 설명해줘. (요청 {i})")
    return prompts


def one_request(base_url, model, prompt):
    """요청 1건을 스트리밍으로 보내 TTFT, E2E, 토큰 수를 잼.

    입력
      base_url: 서버 주소(…/v1 까지)
      model: 모델 이름
      prompt: 질문
    반환: 성공 {"ok": True, "ttft": 초, "e2e": 초, "tokens": 글자 조각 수}
          서버가 거절하면 {"ok": False, "err": 이유}
    - 접속 실패처럼 중간에 오류가 나면 이 함수를 부른 쪽(serving_utils)이 실패로 기록함
    """
    # 1) 보낼 내용: 엔진끼리 공정하게 비교하려고 모든 조건을 고정함
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,                            # 출력 길이 상한을 같게
        "temperature": 0,                                    # 매번 같은 답(무작위성 없음)
        "stream": True,                                      # 답을 조각조각 받아야 "첫 토큰 시각"을 잴 수 있음
        "chat_template_kwargs": {"enable_thinking": False},  # 생각 모드 끔 → 바로 답만
    }

    # 2) 시계 켜기 → 요청 보내기
    #    stream=True: 답이 다 올 때까지 기다리지 않고, 도착하는 대로 한 줄씩 읽겠다는 뜻
    start_time = time.perf_counter()
    response = requests.post(base_url + "/chat/completions", json=body, stream=True, timeout=300)
    if response.status_code != 200:   # 200 = 정상, 그 외는 서버가 거절한 것
        return {"ok": False, "err": f"HTTP {response.status_code}"}

    # 3) 도착하는 줄을 하나씩 보며 첫 토큰 시각(TTFT)과 토큰 수를 셈
    ttft = None        # 아직 첫 토큰이 안 옴
    token_count = 0
    for raw_line in response.iter_lines():
        piece = serving_utils.stream_text(raw_line)   # 이 줄에 실린 새 글자(없으면 "")
        if piece == "":
            continue   # 빈 줄, 끝 표시 등은 토큰이 아니므로 건너뜀
        if ttft is None:   # 글자가 든 "첫" 조각일 때 딱 한 번만 기록
            ttft = time.perf_counter() - start_time
        token_count = token_count + 1   # 조각 1개 ≈ 토큰 1개

    # 4) 글자가 하나도 안 왔으면 TTFT를 끝난 시각으로 둠(None으로 남으면 계산이 깨짐)
    if ttft is None:
        ttft = time.perf_counter() - start_time
    e2e = time.perf_counter() - start_time   # 마지막 조각까지 걸린 전체 시간
    return {"ok": True, "ttft": ttft, "e2e": e2e, "tokens": token_count}


def percentile(values, p):
    """백분위 P_p = 작은 쪽부터 순위 올림(p × n ÷ 100)번째 값.

    입력
      values: 숫자 리스트
      p: 백분위 숫자(예: 50, 95)
    반환: 그 순위의 값 (예: 100건이면 P99 = 99번째)
    """
    assert len(values) > 0, "성공한 요청이 없어 백분위를 낼 수 없음 → 서버 주소, 모델 이름 확인"
    ordered = sorted(values)                    # 작은 쪽부터 정렬(원본 리스트는 그대로)
    # 순위 = p × n ÷ 100 올림
    # // 는 몫만 남기는 나눗셈
    # 순위는 1부터 셈
    rank = (p * len(ordered) + 99) // 100
    return ordered[rank - 1]                    # 순위 r번째 = 인덱스 r − 1


def run_level(base_url, model, C):
    """동시성 C로 요청을 보내 지표 한 행을 만듦.

    입력
      base_url: 서버 주소(…/v1 까지)
      model: 모델 이름
      C: 동시성
    반환: 지표 dict — C, n(요청 수), ok(성공 수), ttft_p50, ttft_p95, e2e_p50, e2e_p95, tok_s
    """
    # 1) 요청 수: 최소 8건, 동시성이 크면 2C건 (백분위를 내려면 표본이 어느 정도 있어야 함)
    n_req = max(8, 2 * C)
    prompts = build_prompts(n_req)

    # 2) 스레드 C개가 one_request를 동시에 불러 줌 → 서버에는 늘 C건이 걸려 있음
    #    전체가 끝날 때까지 걸린 시간(wall)은 처리량 계산에 씀
    start_time = time.perf_counter()
    results = serving_utils.run_concurrent_requests(one_request, base_url, model, prompts, C)
    wall = time.perf_counter() - start_time

    # 3) 성공한 요청만 모아서 지연 목록과 토큰 합을 만듦
    #    (실패한 요청은 지연 분포를 왜곡하므로 넣지 않음)
    ok_count = 0
    ttft_list = []
    e2e_list = []
    tokens = 0
    for result in results:
        if result["ok"]:
            ok_count = ok_count + 1
            ttft_list.append(result["ttft"])
            e2e_list.append(result["e2e"])
            tokens = tokens + result["tokens"]

    # 4) 지표 한 행: 백분위는 위의 percentile 함수 사용
    return {
        "C": C,
        "n": n_req,
        "ok": ok_count,
        "ttft_p50": percentile(ttft_list, 50),
        "ttft_p95": percentile(ttft_list, 95),
        "e2e_p50": percentile(e2e_list, 50),
        "e2e_p95": percentile(e2e_list, 95),
        "tok_s": tokens / wall,   # 처리량 = 만든 토큰 합 ÷ 걸린 시간
    }


def sweep(base_url, model, label):
    """동시성 목록 LEVELS를 작은 것부터 차례로 측정.

    입력
      base_url: 서버 주소(…/v1 까지)
      model: 모델 이름
      label: 결과에 적을 엔진 이름
    반환: 행 리스트(행 = run_level 결과 + engine)
    """
    run_level(base_url, model, 1)   # 워밍업(첫 요청의 준비 시간은 측정에서 뺌)
    rows = []
    for C in LEVELS:
        row = run_level(base_url, model, C)
        row["engine"] = label
        rows.append(row)
        ttft_p50 = row["ttft_p50"]
        ttft_p95 = row["ttft_p95"]
        e2e_p50 = row["e2e_p50"]
        tok_s = row["tok_s"]
        # f-string 서식
        #   {C:>2}: 2칸 오른쪽 맞춤
        #   {x:.3f}, {x:.2f}, {x:.1f}: 소수 3, 2, 1자리
        line = f"[{label}] C={C:>2} TTFT p50 {ttft_p50:.3f}s p95 {ttft_p95:.3f}s"
        line = line + f" | E2E p50 {e2e_p50:.2f}s | {tok_s:.1f} tok/s | ok {row['ok']}/{row['n']}"
        print(line)
    return rows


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
    parser = setup_parser()
    args = parser.parse_args()
    if args.launch_llama:
        rows = run_llama_sweep()
        tag = "llama"
    else:
        if args.base_url is None:
            parser.error("--launch-llama 또는 --base-url 중 하나가 필요함")
        base_url = serving_utils.server_root(args.base_url) + "/v1"   # 주소 끝에 /v1이 있든 없든 …/v1로 맞춤
        rows = sweep(base_url, args.model, args.label)
        tag = args.label
    save_csv(rows, tag)
    viz_load_curves(rows, tag)
    save_json(rows, tag)
    debug_self_check(rows)


def setup_parser():
    """실행 인자 정의: --launch-llama, --base-url, --model, --label."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--launch-llama", action="store_true",
                        help="llama-server를 -np 1 / -np 32로 차례로 띄워 측정")
    parser.add_argument("--base-url")
    parser.add_argument("--model", default="local-llm")
    parser.add_argument("--label", default="engine")
    return parser


def run_llama_sweep():
    """llama-server를 두 구성(-np 1, -np 32)으로 차례로 켜서 측정하고 끔.

    입력: 없음
    반환: 두 구성의 행을 이어 붙인 리스트
    """
    model_path = serving_utils.find_gguf(GGUF_REPO, GGUF_FILE)
    configs = {
        "llama-np1(단일 슬롯)": ["-np", "1", "-c", "4096"],
        "llama-np32(연속 배칭)": ["-np", "32", "-c", str(32 * 1024), "-cb"],   # 슬롯당 1,024토큰
    }
    rows = []
    for label in configs:
        options = configs[label]
        extra_args = []
        for option in options:
            extra_args.append(option)
        extra_args.append("--no-webui")
        log_name = "ex02_" + options[1] + ".log"   # ex02_1.log, ex02_32.log
        server = serving_utils.start_llama_server(model_path, LLAMA_PORT, extra_args, log_name)
        startup_sec = server["startup_sec"]
        print(f"== {label} 기동 {startup_sec:.1f}s")
        new_rows = sweep(server["base_url"] + "/v1", "local", label)
        serving_utils.stop_server(server)   # 다음 구성을 켜기 전에 끔
        for row in new_rows:
            rows.append(row)
    return rows


def save_csv(rows, tag):
    """행 리스트를 results/ex02_load_<tag>.csv로 저장."""
    path = serving_utils.result_path(f"ex02_load_{tag}.csv")
    serving_utils.write_csv(path, rows)
    print("saved", path)


def viz_load_curves(rows, tag):
    """엔진별 동시성-TTFT P50, 동시성-처리량 곡선을 results/ex02_load_<tag>.png로 저장."""
    figure = plt.figure(figsize=(10, 4))
    ttft_axes = figure.add_subplot(1, 2, 1)          # 왼쪽 칸: TTFT P50
    throughput_axes = figure.add_subplot(1, 2, 2)    # 오른쪽 칸: 처리량
    engines = []
    for row in rows:   # 엔진 이름을 처음 나온 순서대로 한 번씩
        if row["engine"] not in engines:
            engines.append(row["engine"])
    for engine in engines:
        levels = []
        ttft_values = []
        throughput_values = []
        for row in rows:   # 이 엔진의 동시성별 행만
            if row["engine"] == engine:
                levels.append(row["C"])
                ttft_values.append(row["ttft_p50"])
                throughput_values.append(row["tok_s"])
        legend_name = engine.split("(")[0]   # 범례는 괄호 앞 영문만(그림 기본 글꼴에 한글이 없음)
        ttft_axes.plot(levels, ttft_values, "o-", label=legend_name)
        throughput_axes.plot(levels, throughput_values, "o-", label=legend_name)
    axes_list = [ttft_axes, throughput_axes]
    titles = ["TTFT p50 (s)", "throughput (tok/s)"]
    for i in range(len(axes_list)):
        axes = axes_list[i]
        axes.set_xscale("log", base=2)   # 가로축은 1, 2, 4, … 간격이 같게(로그 눈금)
        axes.set_xlabel("concurrency")
        axes.set_title(titles[i])
        axes.grid(alpha=0.3)
        axes.legend()
    figure.tight_layout()
    figure.savefig(serving_utils.result_path(f"ex02_load_{tag}.png"), dpi=120)
    plt.close(figure)


def save_json(rows, tag):
    """행 리스트를 results/ex02_load_<tag>.json으로 저장."""
    path = serving_utils.result_path(f"ex02_load_{tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


def debug_self_check(rows):
    """모든 요청이 성공했는지, P95 ≥ P50인지 확인 → [PASS] 출력."""
    for row in rows:
        # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
        assert row["ok"] == row["n"], f"실패 요청 존재: {row}"
        assert row["ttft_p95"] >= row["ttft_p50"], "P95는 P50보다 작을 수 없음"
    print("[PASS] ex02 self-check")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
