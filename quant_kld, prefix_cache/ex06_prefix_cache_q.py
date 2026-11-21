"""ex06 프리픽스 캐싱 효과: 긴 공통 시스템 프롬프트의 TTFT (M5 이론 확인)

학습 목표
- 같은 시스템 프롬프트(약 2.6k 토큰)를 공유하는 질문 8개를 캐시 off / on으로 보내 프리필 토큰 수, TTFT 차이를 측정
- SGLang RadixAttention, vLLM automatic prefix caching과 같은 원리를 llama-server 슬롯 캐시로 관찰

구현한 함수 1개 (서버 켜기, 반복, 요약, 저장, 검증은 원래 제공)
- ask: 공통 SYSTEM + 질문을 max_tokens 1로 보내 TTFT, 프리필 토큰 수(prompt_n), 캐시 재사용 토큰 수(cache_n)를 잼

- 기호
  프리픽스(접두부): 여러 요청이 똑같이 시작하는 앞부분
  프리필: 프롬프트를 읽어 KV를 채우는 단계
  TTFT: 첫 토큰이 올 때까지의 시간
  KV: 이전 토큰의 키와 값 캐시
  ms: 밀리초(1/1000초)
  prompt_n: 이번 요청에서 새로 프리필한 토큰 수
  cache_n: 캐시에서 다시 쓴 토큰 수
  usage_prompt: 프롬프트 전체 토큰 수
  배속: off 평균 TTFT ÷ on 평균 TTFT
  cache_prompt: llama-server의 프롬프트 캐시 켬, 끔 옵션
  워밍업: 측정 전에 한 번 보내 두는 요청
실행: pyc ex06_prefix_cache_q.py   (llama-server를 켜서 측정하고 끔, 포트 9520)
      pyc ex06_prefix_cache_q.py --base-url http://127.0.0.1:9530 --sglang
          (SGLang 서버를 켠 뒤 실행)
          (켜기: bash start_sglang_server.sh, bash wait_server.sh sglang)
      환경 변수(선택): M5_TARGET_REPO, M5_TARGET_FILE (다른 GGUF로 바꿀 때)
산출: results/ex06_prefix_cache.json
"""

import argparse
import json
import time

import requests

import serving_utils

# llama-server에 올릴 모델(HF 저장소, 그 안의 GGUF 파일)
# 환경 변수로 바꿀 수 있음
GGUF_REPO = serving_utils.env_or_default("M5_TARGET_REPO", "Qwen/Qwen3-8B-GGUF")
GGUF_FILE = serving_utils.env_or_default("M5_TARGET_FILE", "Qwen3-8B-Q4_K_M.gguf")
PORT = 9520   # 이 실습이 쓰는 llama-server 포트
RULE_LINES = []
for number in range(1, 41):   # 규정 40개 = 공통 시스템 프롬프트(프리픽스) 본문
    grade = number % 3 + 1    # 보안 등급 1~3 (% 는 나머지)
    rule = f"{number}. 사내 규정 {number}조: 보고서는 개조식으로 작성하고, 수치는 출처와 측정 조건을 함께 적는다. "
    rule = rule + f"외부 반출 자료는 보안 등급 {grade}에 따라 승인권자를 확인한다."
    RULE_LINES.append(rule)
RULES = "\n".join(RULE_LINES)   # 줄바꿈으로 이어 붙임
SYSTEM = "너는 사내 규정 도우미다. 아래 규정을 근거로 짧게 답한다.\n" + RULES
QUESTIONS = ["보고서 문체는?", "보안 등급 2 자료 반출 절차는?", "수치를 적을 때 같이 적을 것은?",
             "규정 7조 요약해줘", "승인권자 확인은 언제 필요해?", "규정 12조와 13조 차이는?",
             "외부 발표 자료는 어떻게 해?", "규정 개수는?"]


def ask(base, q, cache, path):
    """공통 시스템 프롬프트 + 질문 1건을 보내 TTFT와 프리필, 캐시 토큰 수를 잼.

    입력
      base: 서버 주소(예: http://127.0.0.1:9520)
      q: 질문
      cache: 캐시 켬(True) / 끔(False)
      path: 서버 종류("llama", "sglang", "openai")
    반환: 결과 dict (서버가 알려 주지 않는 값은 None)
      ttft(초)
      prompt_n(새로 프리필한 토큰 수)
      cache_n(캐시에서 다시 쓴 토큰 수)
      usage_prompt(프롬프트 전체 토큰 수)
    """
    # 1) 보낼 내용: 모든 질문이 똑같은 긴 SYSTEM(접두부)으로 시작하고 뒤의 질문만 다름
    #    max_tokens 1: 토큰 1개만 받으면 "응답 시간 ≈ 프리필 + 첫 토큰 = TTFT"가 됨
    body = {
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": q}],
        "max_tokens": 1,
        "temperature": 0,
    }
    # 2) llama-server 전용 옵션은 llama일 때만 넣음(다른 서버는 모르는 키라 넣지 않음)
    if path == "llama":
        body["cache_prompt"] = cache                            # 프롬프트 캐시 켬/끔
        body["chat_template_kwargs"] = {"enable_thinking": False}

    # 3) 시계 켜기 → 요청 → 응답 받은 시각까지 = TTFT
    start_time = time.perf_counter()
    response = requests.post(base + "/v1/chat/completions", json=body, timeout=120)
    answer = response.json()
    ttft = time.perf_counter() - start_time

    # 4) 서버가 알려 주는 토큰 수 꺼내기 (서버마다 없는 값이 있어서 기본값은 None)
    prompt_n = None       # 이번에 새로 프리필한 토큰 수
    cache_n = None        # 캐시에서 다시 쓴 토큰 수
    usage_prompt = None   # 프롬프트 전체 토큰 수
    if "timings" in answer:              # llama-server가 붙여 주는 측정값
        timings = answer["timings"]
        if "prompt_n" in timings:
            prompt_n = timings["prompt_n"]
        if "cache_n" in timings:
            cache_n = timings["cache_n"]
    if "usage" in answer:                # OpenAI 형식 서버라면 대부분 있음
        usage = answer["usage"]
        if "prompt_tokens" in usage:
            usage_prompt = usage["prompt_tokens"]

    # 기대: 캐시 off → prompt_n ≈ 2,600(전체를 매번 다시 읽음)
    #       캐시 on  → prompt_n ≈ 20(질문 부분만), cache_n ≈ 2,600(접두부는 재사용)
    return {"ttft": ttft, "prompt_n": prompt_n, "cache_n": cache_n, "usage_prompt": usage_prompt}


def run(base, path):
    """캐시 off로 질문 8개 → 캐시 on으로 같은 질문 8개를 차례로 측정.

    입력
      base: 서버 주소
      path: 서버 종류
    반환: 행 리스트(행 = ask 결과 + cache, i)
    """
    rows = []
    for cache in [False, True]:
        ask(base, "워밍업", cache, path)   # 워밍업: 캐시 on 구간에서는 공통 접두부가 여기서 캐시에 올라감
        for i in range(len(QUESTIONS)):
            row = ask(base, QUESTIONS[i], cache, path)
            row["cache"] = cache
            row["i"] = i
            rows.append(row)
            cache_text = str(cache)
            ttft_ms = row["ttft"] * 1000
            # f-string 서식
            #   {cache_text:5}: 5칸에 맞춤
            #   {ttft_ms:7.1f}: 7칸, 소수 1자리
            line = f"cache={cache_text:5} #{i} TTFT {ttft_ms:7.1f} ms"
            line = line + f"  prefill {row['prompt_n']}  cached {row['cache_n']}"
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
    args = setup_args()
    path = setup_path(args)
    if path == "llama":
        rows = run_with_llama_server()
    else:
        base = serving_utils.server_root(args.base_url)   # 주소 끝의 /, /v1은 떼고 씀
        rows = run(base, path)
    summary = run_summarize(rows)
    print(json.dumps(summary, ensure_ascii=False))
    save_results(summary, rows)
    debug_check_results(summary, path)


def setup_args():
    """실행 인자 읽기: --base-url(이미 떠 있는 서버 주소), --sglang(그 서버가 SGLang일 때)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url")
    parser.add_argument("--sglang", action="store_true")
    return parser.parse_args()


def setup_path(args):
    """서버 종류를 정함.

    --base-url이 없으면 "llama"(직접 켬)
    있으면 "sglang" 또는 "openai"
    """
    if args.base_url is None:
        return "llama"
    if args.sglang:
        return "sglang"
    return "openai"


def run_with_llama_server():
    """llama-server를 켜서(슬롯 1개, 컨텍스트 8,192) 측정하고 끔.

    입력: 없음
    반환: 행 리스트
    """
    model_path = serving_utils.find_gguf(GGUF_REPO, GGUF_FILE)
    extra_args = ["-np", "1", "-c", "8192", "--no-webui"]
    server = serving_utils.start_llama_server(model_path, PORT, extra_args, "ex06_prefix.log")
    rows = run(server["base_url"], "llama")
    serving_utils.stop_server(server)
    return rows


def run_summarize(rows):
    """캐시 off, on의 평균 TTFT(ms)와 배속을 계산.

    입력: rows: 행 리스트
    반환: 요약 dict
      ttft_ms_cache_off_mean
      ttft_ms_cache_on_mean
      prompt_tokens
      speedup
    """
    off_list = []
    on_list = []
    for row in rows:   # 캐시 off / on TTFT를 나눠 담음
        if row["cache"]:
            on_list.append(row["ttft"])
        else:
            off_list.append(row["ttft"])
    summary = {"ttft_ms_cache_off_mean": 1000 * sum(off_list) / len(off_list),
               "ttft_ms_cache_on_mean": 1000 * sum(on_list) / len(on_list),
               "prompt_tokens": rows[0]["usage_prompt"]}
    # 배속 = off 평균 ÷ on 평균
    summary["speedup"] = summary["ttft_ms_cache_off_mean"] / summary["ttft_ms_cache_on_mean"]
    return summary


def save_results(summary, rows):
    """요약과 요청별 행을 results/ex06_prefix_cache.json으로 저장."""
    out = {"summary": summary, "rows": rows}
    path = serving_utils.result_path("ex06_prefix_cache.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


def debug_check_results(summary, path):
    """서버 경로에 따라 결과를 확인.

    llama-server 경로: 캐시 on이 뚜렷이 빠른지 확인 → [PASS] 출력
    그 밖의 서버: 판정 없이 안내만
    """
    if path == "llama":
        # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
        assert summary["speedup"] > 1.5, "캐시 on이 뚜렷이 빨라야 함"
        print("[PASS] ex06")
    else:
        # 이 경로는 요청으로 캐시를 끌 수 없어 off, on 두 구간이 같은 조건 → 배속이 1 근처로 나옴
        print("[안내] 판정 생략: 서버를 캐시 켠 것, 끈 것으로 각각 띄워 두 번 재고 TTFT 평균을 비교")
        print("       (SGLang: bash start_sglang_server.sh 모델이름 --disable-radix-cache)")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
