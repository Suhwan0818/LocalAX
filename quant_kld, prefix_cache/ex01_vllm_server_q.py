"""ex01 vLLM 서버 구동 (M5 실습1)

학습 목표
- vllm serve 핵심 노브(gpu-memory-utilization, max-model-len, max-num-seqs)를 걸어 기동 명령을 만듦
- 기동 로그에서 KV 캐시 토큰 수, 최대 동시성을 읽어 손계산한 KV 예산과 대조
- --dry-run: GPU 없이 명령, KV 예산 계산, 로그 읽기만 확인
  - 환경 변수 VRAM_GB로 기준 GPU 메모리를 바꿈 (기본 24)
- 실제 실행: :9500에 vLLM 서버가 떠 있으면 그 서버에 묻고, 없으면 직접 켜서 묻고 끔

구현한 함수 3개 (서버 켜기, 요청, 출력, 저장, 검증은 원래 제공)
- (1) build_cmd: vllm serve 명령 리스트 만들기(KNOBS 반영)
- (2) kv_budget: 토큰 1개의 KV 바이트 = 2 × 층 × KV 헤드 × 헤드 차원 × 값 1개의 바이트
- (3) parse_startup_log: 기동 로그에서 KV 캐시 토큰 수, 최대 동시성, 가중치 크기 꺼내기

- 기호
  KV: 이전 토큰의 키(K)와 값(V) 캐시
  노브: 기동 옵션
  VRAM: GPU 메모리
  GB: 10^9바이트
  GiB: 2^30바이트
  KiB: 2^10바이트
  bf16: 16비트 부동소수(값 1개 = 2바이트)
  층: 트랜스포머 블록 수
  KV 헤드: K와 V를 가진 헤드 수
  헤드 차원(head_dim): 헤드 하나의 벡터 길이
  최대 동시성: KV 캐시에 최대 길이 요청이 몇 건 들어가는지
  CUDA graph: 반복 연산을 미리 기록해 두는 GPU 실행 방식
  @8192: 요청 1건을 8,192토큰으로 볼 때
실행: pyc ex01_vllm_server_q.py --dry-run   (GPU 없이 계산만)
      pyc ex01_vllm_server_q.py             (vLLM 설치 뒤, 설치: bash setup_vllm.sh)
산출: results/ex01_vllm_dry-run.json, results/ex01_vllm_live.json
"""

import argparse
import json
import time

import requests

import serving_utils

MODEL = "Qwen/Qwen3-4B-Instruct-2507"   # bf16 가중치 약 8GB
PORT = 9500                             # vLLM 서버 포트 (vLLM 기본값 8000은 Pod 템플릿의 HTTP 서비스 포트라 피함, 실습 포트는 9500~9600 범위)
# KV 예산 손계산의 기준 GPU 메모리(GB), 기본 24
# 다른 GPU면 환경 변수 VRAM_GB로 바꿈
VRAM_GB = float(serving_utils.env_or_default("VRAM_GB", "24"))
KNOBS = {
    "--gpu-memory-utilization": "0.85",   # GPU 메모리 중 vLLM이 예약할 비율(24GB면 약 20.4GB)
    "--max-model-len": "8192",            # 요청 1건의 최대 길이(토큰)
    "--max-num-seqs": "64",               # 동시에 처리할 요청 수 상한
    "--served-model-name": "local-llm",   # 클라이언트가 부르는 모델 별칭
}


def build_cmd(model=MODEL, port=PORT, knobs=KNOBS):
    """vllm serve 기동 명령을 리스트로 만듦.

    입력
      model: 모델 이름
      port: 포트 번호
      knobs: 옵션 dict(옵션 이름 → 값)
    반환: 명령 리스트 (예: ["vllm", "serve", 모델, "--port", "9500", 옵션 이름, 값, ...])
    """
    # 1) 앞부분 5칸: 터미널에서 "vllm serve 모델 --port 9500" 이라고 치는 것과 같음
    #    명령 리스트에는 글자만 들어가야 하므로 숫자 port는 str()로 글자로 바꿈
    command = ["vllm", "serve", model, "--port", str(port)]
    # 2) 옵션 붙이기: dict를 for로 돌면 키(옵션 이름)가 하나씩 나옴
    #    "옵션 이름" 다음 칸에 "그 값"을 붙여야 "--max-model-len 8192"처럼 한 쌍이 됨
    for option in knobs:
        command.append(option)          # 예: "--max-model-len"
        command.append(knobs[option])   # 예: "8192"
    # 결과 예: vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 9500 --gpu-memory-utilization 0.85 ...
    return command


def kv_budget(n_layers, n_kv_heads, head_dim, dtype_bytes=2):
    """토큰 1개가 차지하는 KV 캐시 크기(바이트).

    입력
      n_layers: 층 수
      n_kv_heads: KV 헤드 수
      head_dim: 헤드 차원
      dtype_bytes: 값 1개의 바이트(bf16 = 2)
    반환: 바이트 수(정수) = 2(K와 V) × 층 × KV 헤드 × 헤드 차원 × 값 1개의 바이트
    """
    # 왜 2를 곱하나: 토큰 1개마다, 층마다, KV 헤드마다 K 벡터 1개 + V 벡터 1개를 따로 저장하기 때문
    # 벡터 1개 = 숫자 head_dim개, 숫자 1개 = dtype_bytes바이트
    # 예) Qwen3-4B: 2 × 36층 × 8헤드 × 128차원 × 2바이트 = 147,456바이트(144 KiB)
    bytes_per_token = 2 * n_layers * n_kv_heads * head_dim * dtype_bytes
    return bytes_per_token


def parse_startup_log(text):
    """vLLM 기동 로그에서 KV 캐시 토큰 수, 최대 동시성, 가중치 크기를 꺼냄.

    입력: text: 기동 로그 전체 글자
    반환: 결과 dict — 로그에서 찾은 값만 담음
          kv_tokens(정수)
          max_concurrency(실수)
          weights_gib(실수, GiB)
    """
    # 도구: serving_utils.number_after(글, 표시 글자)
    #   → 표시 글자 바로 뒤의 숫자를 "글자"로 돌려줌(쉼표는 빼 줌, 못 찾으면 "")
    # 로그 줄 예: … GPU KV cache size: 42,368 tokens
    #            … Maximum concurrency for 8,192 tokens per request: 5.17x
    #            … Model loading took 7.5 GiB …
    info = {}   # 찾은 값만 담을 빈 dict

    # 1) KV 캐시에 들어가는 토큰 수 (토큰 수는 정수 → int)
    kv_text = serving_utils.number_after(text, "GPU KV cache size:")
    if kv_text != "":
        info["kv_tokens"] = int(kv_text)

    # 2) 최대 동시성 "5.17x" (소수가 있으므로 float)
    #    "Maximum concurrency for 8,192 tokens per request: 5.17x"에서
    #    "tokens per request:" 바로 뒤가 우리가 원하는 숫자
    concurrency_text = serving_utils.number_after(text, "tokens per request:")
    if concurrency_text != "":
        info["max_concurrency"] = float(concurrency_text)

    # 3) 가중치 크기: vLLM 버전마다 문구가 달라서 후보 네 개를 차례로 찾아봄
    markers = ["Model loading took", "model loading took",
               "Model weights took", "model weights took"]
    for marker in markers:
        weights_text = serving_utils.number_after(text, marker)
        if weights_text != "":
            info["weights_gib"] = float(weights_text)
            break   # 하나 찾았으면 나머지 후보는 볼 필요 없음
    return info


def run_live():
    """vLLM 서버에 모델 목록과 채팅 1건을 요청하고, 기동 로그를 읽음.

    입력: 없음
    반환: 결과 dict
          startup_sec(준비까지 걸린 초)
          model_ids(모델 이름 리스트)
          reply(답변)
          latency_sec(채팅 1건 지연)
          로그에서 읽은 kv_tokens, max_concurrency, weights_gib
    """
    command = build_cmd()
    # :9500에 서버가 이미 있으면 그대로 쓰고, 없으면 command로 켜서 준비될 때까지 기다림(첫 기동은 수 분)
    server = serving_utils.start_vllm_server(command, PORT)
    base_url = server["base_url"]
    response = requests.get(base_url + "/v1/models", timeout=10)   # 서버가 가진 모델 목록
    models = response.json()
    body = {
        "model": "local-llm",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "vLLM을 한 문장으로 소개해줘."}],
    }
    start_time = time.perf_counter()
    response = requests.post(base_url + "/v1/chat/completions", json=body, timeout=60)
    answer = response.json()
    latency = time.perf_counter() - start_time
    serving_utils.stop_server(server)   # 이 파일이 켠 서버만 끔(start_vllm_server.sh로 켠 서버는 그대로 둠)
    with open(server["log_path"], encoding="utf-8", errors="replace") as f:
        log_text = f.read()
    info = parse_startup_log(log_text)
    model_ids = []
    for model in models["data"]:   # /v1/models 응답의 모델 이름들
        model_ids.append(model["id"])
    choices = answer["choices"]
    message = choices[0]["message"]
    result = {"startup_sec": server["startup_sec"], "model_ids": model_ids,
              "reply": message["content"], "latency_sec": latency}
    for key in info:   # 로그에서 읽은 kv_tokens, max_concurrency, weights_gib를 뒤에 붙임
        result[key] = info[key]
    return result


def run_dry():
    """GPU 없이 기동 명령, KV 예산 손계산, 견본 로그 읽기 결과를 만듦.

    입력: 없음
    반환: 결과 dict — cmd, kv_bytes_per_token, est_weights_gb, est_kv_gb, est_kv_tokens,
          est_max_concurrency@8192, parsed_sample_log
    """
    command = build_cmd()
    # Qwen3-4B: 36층, KV 헤드 8개, 헤드 차원 128 → 토큰 1개에 147,456바이트(144 KiB)
    per_token = kv_budget(36, 8, 128)
    parameter_count = 4020000000                       # 파라미터 수(40.2억)
    weights_gb = parameter_count * 2 / 10 ** 9         # bf16은 값 1개가 2바이트 → 가중치 8.04GB
    kv_gb = VRAM_GB * 0.85 - weights_gb - 1.0          # 예약분(85%) − 가중치 − 활성값 등 여유 1GB(가정)
    kv_tokens = int(kv_gb * 10 ** 9 / per_token)       # KV 예산에 들어가는 토큰 수
    sample_log = "INFO ... GPU KV cache size: 42,368 tokens\n"
    sample_log = sample_log + "INFO ... Maximum concurrency for 8,192 tokens per request: 5.17x\n"
    parsed = parse_startup_log(sample_log)
    return {"cmd": " ".join(command), "kv_bytes_per_token": per_token,
            "est_weights_gb": round(weights_gb, 2), "est_kv_gb": round(kv_gb, 2),
            "est_kv_tokens": kv_tokens, "est_max_concurrency@8192": round(kv_tokens / 8192, 2),
            "parsed_sample_log": parsed}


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
    use_server = setup_mode(args)
    if use_server:
        result = run_live()
        result["mode"] = "live"
    else:
        result = run_dry() 
        result["mode"] = "dry-run"
    log_report(result)
    save_results(result)
    debug_check_results(result)


def setup_args():
    """실행 인자 읽기: --dry-run(GPU 없이 계산만)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def setup_mode(args):
    """실제 서버에 물을지(True) 계산만 할지(False) 정함.

    입력: args: 실행 인자
    반환: True(vLLM 실행 파일이 있거나 :9500에 서버가 떠 있음) / False(--dry-run 또는 vLLM 없음)
    """
    if args.dry_run:
        return False
    base_url = f"http://127.0.0.1:{PORT}"
    if serving_utils.find_vllm() != "":   # 설치된 vLLM이 있음 → 직접 켤 수 있음
        return True
    if serving_utils.is_ready(base_url):   # 이미 떠 있는 서버가 있음
        return True
    print("[안내] vLLM이 없어 계산만 함(--dry-run과 같음), 설치: bash setup_vllm.sh")
    return False


def log_report(result):
    """결과 dict를 json 형식으로 화면에 출력."""
    print(json.dumps(result, ensure_ascii=False, indent=2))


def save_results(result):
    """결과를 results/ex01_vllm_<mode>.json으로 저장(mode = live 또는 dry-run)."""
    mode = result["mode"]
    path = serving_utils.result_path(f"ex01_vllm_{mode}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


def debug_check_results(result):
    """결과를 확인하고 [PASS] 출력.

    live: 모델 별칭이 보이는지 확인
    dry-run: 견본 로그와 토큰당 KV 바이트가 맞는지 확인
    """
    mode = result["mode"]
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    if mode == "live":
        assert "local-llm" in result["model_ids"], "서버 모델 목록에 local-llm이 있어야 함"
    else:
        expected = {"kv_tokens": 42368, "max_concurrency": 5.17}
        assert result["parsed_sample_log"] == expected, "견본 로그에서 42368, 5.17을 읽어야 함"
        assert result["kv_bytes_per_token"] == 147456, "Qwen3-4B의 토큰당 KV는 147,456바이트"
    print(f"[PASS] ex01 ({mode})")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
