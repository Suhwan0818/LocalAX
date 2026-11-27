"""ex02 FastAPI 스트리밍 게이트웨이: 타임아웃, 폴백, 동시성 상한, 로그, 지표 (M6 실습 2)

학습 목표
- 엔진(llama-server, vLLM) 앞에 서비스 계층(게이트웨이)을 두고 스트리밍 응답을 그대로 중계
  - 첫 토큰이 정한 시간 안에 오지 않으면 다음 업스트림으로 폴백
  - 세마포어로 동시 요청 수에 상한을 두고, 자리가 없으면 429로 거절
  - 요청마다 JSON 한 줄 로그, /metrics로 지표 확인
- 자가 점검(가짜 업스트림, GPU 없음)으로 폴백, 429, 자리 반납, 503을 확인
- 실제 엔진 앞에 두고 직접 요청과 게이트웨이 경유 요청의 TTFT를 비교해 게이트웨이 오버헤드를 잼

TODO (q에서 비우는 함수 3개, 앱 등록, 요청 처리 흐름, 가짜 업스트림, 측정, 저장, 판정은 제공)
- TODO(1) take_slot: 세마포어 자리를 정한 시간 안에 얻으면 True, 못 얻으면 거절 수를 세고 False
- TODO(2) open_with_fallback: 업스트림을 차례로 열어 첫 토큰이 온 첫 업스트림을 고름(폴백)
- TODO(3) finish_request: 응답을 다 보낸 뒤 스트림 닫기, 자리 반납, 지표와 로그 남기기

- 기호
  게이트웨이: 클라이언트와 엔진 사이에서 요청을 받아 넘기는 서비스 계층
  업스트림: 게이트웨이가 요청을 넘기는 뒤쪽 서버(엔진), 주소는 …/v1까지
  폴백: 앞 업스트림이 실패하면 다음 업스트림으로 넘어가는 것
  세마포어: 동시에 들어갈 수 있는 자리 수를 세는 장치(얻기 acquire, 반납 release)
  스트리밍: 답을 조각조각 흘려 보내는 응답 방식
  SSE: 스트리밍 응답 형식(text/event-stream, 줄마다 data: …)
  TTFT: 첫 글자 조각이 올 때까지의 시간
  429: 지금 바빠 받을 수 없음(잠시 뒤 다시 보내라는 HTTP 상태 코드)
  503: 넘길 업스트림이 모두 실패함
  Retry-After: 몇 초 뒤 다시 보내라는 응답 헤더
  BackgroundTask: 응답을 다 보낸 뒤 부르는 함수
  rid: 요청 번호(로그에서 한 요청을 찾을 때 씀)
  ms: 밀리초(1/1000초)
  오버헤드: 게이트웨이를 거쳐서 늘어난 시간 = 경유 TTFT − 직접 TTFT
실행: pyc ex02_fastapi_stream_q.py   (자가 점검, 가짜 업스트림, GPU 불필요, 약 15초)
      pyc ex02_fastapi_stream_q.py --real
          (llama-server를 켜고 직접, 경유를 5번씩 재고 끔, 포트 9560, 9570)
      pyc ex02_fastapi_stream_q.py --serve
          (게이트웨이만 켜 두기, 포트 9570, 업스트림은 환경 변수 UPSTREAMS, Ctrl+C로 끔)
      환경 변수(선택)
        UPSTREAMS: 쉼표로 나눈 업스트림 목록(폴백 순서, 기본 http://127.0.0.1:9560/v1)
        MAX_CONCURRENCY: 동시 요청 상한(기본 32)
        QUEUE_WAIT_SEC: 자리를 기다리는 최대 시간(기본 0.5초)
        TIMEOUT_SEC: 첫 토큰을 기다리는 최대 시간(기본 10초)
산출: results/ex02_selftest.json, results/ex02_real.json
"""

import argparse
import json
import threading
import time
import uuid

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

import axlab_common as ax
import gateway_utils
import serving_utils


def split_upstreams(text):
    """쉼표로 나눈 업스트림 목록 글을 리스트로 바꿈.

    입력: text: 예 "http://127.0.0.1:9571/v1,http://127.0.0.1:9572/v1"
    반환: 주소 리스트(빈 칸은 뺌)
    """
    upstreams = []
    for part in text.split(","):
        address = part.strip()
        if address != "":   # 끝에 쉼표가 붙은 경우 등 빈 칸 제외
            upstreams.append(address)
    return upstreams


# 설정: 환경 변수로 바꿀 수 있음(컨테이너는 deploy/compose.yaml의 environment로 넘김)
DEFAULT_UPSTREAM = f"http://127.0.0.1:{serving_utils.LLM_PORT}/v1"
CONFIG = {
    "upstreams": split_upstreams(ax.env_or_default("UPSTREAMS", DEFAULT_UPSTREAM)),
    "max_concurrency": int(ax.env_or_default("MAX_CONCURRENCY", "32")),
    "queue_wait": float(ax.env_or_default("QUEUE_WAIT_SEC", "0.5")),
    "first_token_timeout": float(ax.env_or_default("TIMEOUT_SEC", "10")),
}
# 세마포어: 자리 수 = 동시 요청 상한
# Bounded: 얻은 것보다 많이 반납하면 오류로 알려 줌(반납 실수를 잡음)
SLOTS = {"semaphore": threading.BoundedSemaphore(CONFIG["max_concurrency"])}
# 지표: /metrics가 돌려줌
METRICS = {"requests": 0, "ok": 0, "rejected_429": 0, "fallbacks": 0, "errors": 0,
           "ttft_sum": 0.0}
MOCK_STALL = 30.0   # 멈춘 업스트림: 첫 조각까지 30초(타임아웃 1초보다 훨씬 김)
REAL_REPEAT = 30    # --real에서 직접, 경유를 각각 몇 번 잴지 (번갈아 보냄)
QUESTION = "FastAPI 스트리밍의 장점을 두 문장으로."


def take_slot(request_id):
    """세마포어 자리를 얻음(동시 요청 수 상한).

    입력: request_id: 요청 번호(로그용)
    반환: True(자리를 얻음) / False(정한 시간 안에 자리가 나지 않음 → 429로 거절할 것)
    - 대기열을 무한히 두지 않음: 잠깐 기다려도 자리가 없으면 거절하고 클라이언트가 다시 보냄
    """
    # TODO(1): queue_wait초 동안 자리를 기다리고, 못 얻으면 거절 수를 세고 로그를 남김
    #   힌트: 쓰는 값과 도구 (파일 위쪽에 정의)
    #         SLOTS["semaphore"] = 동시 요청 자리를 세는 세마포어
    #         CONFIG["queue_wait"] = 자리를 기다릴 최대 시간(초)
    #         METRICS["rejected_429"] = 거절한 요청 수
    #         log_event(dict) = 로그를 JSON으로 출력
    #   힌트: ① semaphore에 SLOTS["semaphore"]를 넣음
    #         ② got에 semaphore.acquire(timeout=CONFIG["queue_wait"])의 결과를 넣음
    #            ← 시간 안에 자리를 얻으면 True, 못 얻으면 False
    #         ③ got이 False이면
    #            METRICS["rejected_429"]에 1을 더함
    #            log_event로 {"rid": request_id, "event": "reject", "reason": "concurrency"}를 남김
    #            False를 return
    #         ④ 자리를 얻었으면 True를 return
    #   힌트: 여기서 얻은 자리는 응답을 다 보낸 뒤 TODO(3)에서 반납함
    #   힌트: 자가 점검 2)에서 상한 2에 동시 6건 → [200, 200, 429, 429, 429, 429]
    semaphore = SLOTS["semaphore"]
    got = semaphore.acquire(timeout=CONFIG["queue_wait"])   # 시간 안에 자리를 얻으면 True
    if not got:
        METRICS["rejected_429"] = METRICS["rejected_429"] + 1
        log_event({"rid": request_id, "event": "reject", "reason": "concurrency"})
        return False
    return True


def open_with_fallback(body, request_id):
    """업스트림을 목록 순서대로 열어 보고 첫 토큰이 시간 안에 온 첫 업스트림을 고름.

    입력
      body: 요청 본문 dict
      request_id: 요청 번호(로그용)
    반환: dict
      upstream: 고른 업스트림 주소(모두 실패하면 "")
      stream: 그 업스트림의 스트림 dict(gateway_utils.open_stream의 반환값)
    """
    # TODO(2): 업스트림마다 open_stream → ok면 그 업스트림을 쓰고 멈춤, 실패면 로그 남기고 다음
    #   힌트: 쓰는 값과 도구
    #         CONFIG["upstreams"] = 업스트림 주소 리스트 (폴백 순서, 주소는 …/v1까지)
    #         CONFIG["first_token_timeout"] = 첫 토큰을 기다릴 최대 시간(초)
    #         gateway_utils.open_stream(요청 주소, body, 기다릴 시간) = 스트림 dict
    #           stream["ok"] = 첫 조각까지 받았으면 True
    #           stream["error"] = 실패 이유
    #   힌트: ① upstreams에 CONFIG["upstreams"]를 넣음
    #         ② 루프 틀: for i in range(len(upstreams)):              ← i = 업스트림 번호 0, 1, …
    #         ③ 루프 안: url에 upstreams[i] + "/chat/completions"를 넣음   ← 요청 주소
    #                    stream에 gateway_utils.open_stream(url, body, 기다릴 시간)의 결과를 넣음
    #                    stream["ok"]가 True이면
    #                      i가 0보다 크면 METRICS["fallbacks"]에 1을 더함   ← 첫 업스트림이 아니면 폴백
    #                      {"upstream": upstreams[i], "stream": stream}을 return
    #                    False이면 log_event로 실패 로그를 남김 (return하지 않으니 다음 업스트림으로 넘어감)
    #                      키는 rid, event, upstream, err
    #                      event는 "upstream_fail", err는 stream["error"]
    #         ④ 루프가 끝날 때까지 return하지 못했다면 {"upstream": "", "stream": None}을 return
    #   힌트: 실패 = 접속 실패, 200이 아닌 응답, 첫 토큰 시간 초과
    #         open_stream이 세 경우 모두 ok를 False로 돌려줌
    #   힌트: 자가 점검 1)에서 업스트림 9572, TTFT 1초 넘음 (첫 업스트림에서 1초 기다림)
    upstreams = CONFIG["upstreams"]
    for i in range(len(upstreams)):
        url = upstreams[i] + "/chat/completions"
        stream = gateway_utils.open_stream(url, body, CONFIG["first_token_timeout"])
        if stream["ok"]:
            if i > 0:   # 첫 업스트림이 아니면 폴백한 것
                METRICS["fallbacks"] = METRICS["fallbacks"] + 1
            return {"upstream": upstreams[i], "stream": stream}
        log_event({"rid": request_id, "event": "upstream_fail",
                   "upstream": upstreams[i], "err": stream["error"]})
    return {"upstream": "", "stream": None}   # 모두 실패


def finish_request(stream, info):
    """응답을 다 보낸 뒤 정리(BackgroundTask가 부름).

    입력
      stream: 다 보낸 스트림 dict
      info: 요청 정보 dict(rid, upstream, start, ttft)
    반환: 없음
    - 정리 순서: 업스트림 응답 닫기 → 세마포어 자리 반납 → 지표 → 로그
    - 클라이언트가 중간에 끊으면 이 함수가 불리지 않을 수 있음(이 실습에서는 다루지 않음)
    """
    # TODO(3): 스트림 닫기, 자리 반납, 성공 수와 TTFT 합 더하기, done 로그
    #   힌트: info = 요청 정보 dict
    #         info["rid"] = 요청 번호
    #         info["upstream"] = 쓴 업스트림 주소
    #         info["start"] = 요청을 받은 시각 (time.perf_counter 값)
    #         info["ttft"] = 첫 조각까지 걸린 시간(초)
    #   힌트: ① gateway_utils.close_stream(stream)으로 업스트림 응답을 닫음
    #         ② SLOTS["semaphore"].release()로 자리를 반납
    #         ③ METRICS["ok"]에 1을 더하고, METRICS["ttft_sum"]에 info["ttft"]를 더함
    #         ④ total에 time.perf_counter() - info["start"]를 넣음       ← 전체 걸린 시간(초)
    #         ⑤ log_event로 키가 rid, event, upstream, ttft_ms, total_ms인 dict를 남김
    #            event는 "done"
    #            ttft_ms는 round(info["ttft"] * 1000, 1)                 ← 초 → 밀리초, 소수 1자리
    #            total_ms도 total로 같은 방법
    #   힌트: 반납을 빠뜨리면 자리가 줄어 결국 모든 요청이 429
    #   힌트: 자가 점검 4)에서 다시 동시 2건 → [200, 200]
    #         자가 점검 3)에서 /metrics의 ok가 3
    gateway_utils.close_stream(stream)
    SLOTS["semaphore"].release()   # 반납을 빠뜨리면 자리가 계속 줄어듦
    METRICS["ok"] = METRICS["ok"] + 1
    METRICS["ttft_sum"] = METRICS["ttft_sum"] + info["ttft"]
    total = time.perf_counter() - info["start"]
    log_event({"rid": info["rid"], "event": "done", "upstream": info["upstream"],
               "ttft_ms": round(info["ttft"] * 1000, 1), "total_ms": round(total * 1000, 1)})


def log_event(record):
    """요청 로그를 JSON 한 줄로 출력(로그 수집기가 줄 단위로 읽기 쉬움).

    입력: record: 로그 dict
    반환: 없음
    """
    print(json.dumps(record, ensure_ascii=False), flush=True)


def chat(body: dict):
    """게이트웨이의 /v1/chat/completions: 자리 얻기 → 업스트림 고르기 → 스트림 중계.

    입력: body: 클라이언트가 보낸 요청 본문
      (body: dict 표시가 있어야 FastAPI가 JSON 본문을 dict로 바꿔 넘겨 줌)
    반환: 스트리밍 응답(200), 또는 429, 503 응답
    """
    random_id = uuid.uuid4()             # 겹치지 않는 무작위 번호
    request_id = random_id.hex[:8]       # 16진수 글자의 앞 8개([:8]은 앞 8개)
    METRICS["requests"] = METRICS["requests"] + 1
    if not take_slot(request_id):   # TODO(1)
        return JSONResponse({"error": "busy"}, status_code=429, headers={"Retry-After": "1"})
    start = time.perf_counter()
    chosen = open_with_fallback(body, request_id)   # TODO(2)
    if chosen["upstream"] == "":   # 모든 업스트림 실패 → 자리를 바로 반납하고 503
        SLOTS["semaphore"].release()
        METRICS["errors"] = METRICS["errors"] + 1
        return JSONResponse({"error": "all upstreams failed"}, status_code=503)
    stream = chosen["stream"]
    ttft = time.perf_counter() - start   # 폴백에 쓴 시간까지 포함한 첫 토큰 시간
    info = {"rid": request_id, "upstream": chosen["upstream"], "start": start, "ttft": ttft}
    task = BackgroundTask(finish_request, stream, info)   # 응답을 다 보낸 뒤 부름  # TODO(3)
    headers = {"X-Upstream": chosen["upstream"], "X-Request-Id": request_id}
    return StreamingResponse(gateway_utils.stream_iterator(stream),
                             media_type="text/event-stream", headers=headers, background=task)


def health():
    """게이트웨이의 /health (입력: 없음 / 반환: 상태와 업스트림 목록)."""
    return {"ok": True, "upstreams": CONFIG["upstreams"]}


def metrics():
    """게이트웨이의 /metrics.

    입력: 없음
    반환: 지표 dict + ttft_avg(평균 TTFT = TTFT 합 ÷ 성공 수, 성공이 없으면 None)
    """
    result = dict(METRICS)   # 사본을 만들어 돌려줌
    result["ttft_avg"] = None
    if METRICS["ok"] > 0:
        result["ttft_avg"] = METRICS["ttft_sum"] / METRICS["ok"]
    return result


def configure(upstreams, max_concurrency, timeout):
    """업스트림 목록, 동시 요청 상한, 첫 토큰 타임아웃을 바꿈(시험과 측정에서 씀).

    입력
      upstreams: 업스트림 주소 리스트
      max_concurrency: 동시 요청 상한
      timeout: 첫 토큰을 기다리는 최대 시간(초)
    반환: 없음
    """
    CONFIG["upstreams"] = upstreams
    CONFIG["first_token_timeout"] = timeout
    if CONFIG["max_concurrency"] != max_concurrency:
        # 상한이 바뀔 때만 세마포어를 새로 만듦
        # (처리 중인 요청이 옛 세마포어 자리를 새 세마포어에 반납하는 일을 막음)
        CONFIG["max_concurrency"] = max_concurrency
        SLOTS["semaphore"] = threading.BoundedSemaphore(max_concurrency)


# 앱 만들기와 주소 등록: 주소, 처리 함수, HTTP 방식
# 컨테이너도 이 app을 씀 (deploy/gateway/Dockerfile이 이 파일을 gateway_app.py로 복사해 uvicorn gateway_app:app)
app = FastAPI(title="AXLab serving gateway")
app.add_api_route("/v1/chat/completions", chat, methods=["POST"])
app.add_api_route("/health", health, methods=["GET"])
app.add_api_route("/metrics", metrics, methods=["GET"])


def send_one(url):
    """게이트웨이나 엔진에 스트리밍 요청 1건을 보냄(스레드로 여러 건을 동시에 보낼 때도 씀).

    입력: url: 요청 주소 전체(…/v1/chat/completions)
    반환: serving_utils.stream_request의 결과 dict(status, ttft, total, chunks, headers 등)
    """
    body = {"model": "local", "max_tokens": 64, "temperature": 0,
            "chat_template_kwargs": serving_utils.NO_THINK,
            "messages": [{"role": "user", "content": QUESTION}]}
    return serving_utils.stream_request(url, body)


def repeat_url(url, count):
    """같은 주소를 count번 담은 리스트(동시 요청 목록).

    입력
      url: 주소
      count: 개수
    반환: 주소 리스트
    """
    urls = []
    for number in range(count):
        urls.append(url)
    return urls


def status_codes(results):
    """결과 리스트에서 상태 코드만 모아 작은 수부터 정렬.

    입력: results: send_one 결과 dict의 리스트
    반환: 상태 코드 리스트(예: [200, 200, 429, 429])
    """
    codes = []
    for result in results:
        codes.append(result["status"])
    return sorted(codes)


def median(results, key):
    """결과 리스트에서 값 하나의 중앙값(작은 순으로 줄 세웠을 때 가운데 값).

    입력
      results: send_one 결과 dict의 리스트
      key: 중앙값을 낼 키("ttft", "total")
    반환: 중앙값 (개수가 짝수면 가운데 두 값의 평균)
    - 평균 대신 쓰는 까닭: 가끔 튀는 느린 요청 하나가 평균을 크게 흔듦
    """
    values = []
    for result in results:
        values.append(result[key])
    values = sorted(values)
    half = len(values) // 2
    if len(values) % 2 == 1:
        return values[half]
    return (values[half - 1] + values[half]) / 2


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
    """실행 인자에 따라 자가 점검, 실제 엔진 측정, 게이트웨이만 켜기 중 하나를 실행.

    입력: 없음(실행 인자)
    반환: 없음
    """
    args = setup_args()
    if args.serve:
        run_serve()
        return
    if args.real:
        report = run_real()   # TODO(1), TODO(2), TODO(3)
        save_report(report, "ex02_real.json")
        debug_check_real(report)
    else:
        report = run_selftest()   # TODO(1), TODO(2), TODO(3)
        save_report(report, "ex02_selftest.json")
        debug_check_selftest(report)
    print("[PASS] ex02")


def setup_args():
    """실행 인자 읽기.

    입력: 없음
    반환: 인자(args.real: 실제 엔진 측정, args.serve: 게이트웨이만 켜기)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--serve", action="store_true")
    return parser.parse_args()


def run_serve():
    """게이트웨이만 켜 두고 요청을 기다림(Ctrl+C로 끔).

    입력: 없음(업스트림은 환경 변수 UPSTREAMS)
    반환: 없음
    """
    print("게이트웨이:", f"http://127.0.0.1:{gateway_utils.GATEWAY_PORT}", "업스트림:",
          CONFIG["upstreams"])
    uvicorn.run(app, host="127.0.0.1", port=gateway_utils.GATEWAY_PORT, log_level="warning")


def run_selftest():
    """가짜 업스트림 3개로 폴백, 429, 자리 반납, 503을 차례로 시험.

    입력: 없음
    반환: 시험 결과 dict
    """
    ports = gateway_utils.MOCK_PORTS
    stalled = gateway_utils.start_app_server(gateway_utils.make_mock_upstream(MOCK_STALL), ports[0])
    healthy = gateway_utils.start_app_server(gateway_utils.make_mock_upstream(0.05), ports[1])
    # 조각 20개를 0.1초 간격 → 응답 하나가 약 2초 걸림(동시 요청이 자리를 오래 잡게 함)
    slow = gateway_utils.start_app_server(gateway_utils.make_mock_upstream(0.05, 20, 0.1), ports[2])
    gateway = gateway_utils.start_app_server(app, gateway_utils.GATEWAY_PORT)
    url = gateway["base_url"] + "/v1/chat/completions"

    # 1) 첫 업스트림이 멈춤 → 1초 뒤 두 번째로 폴백
    configure([stalled["base_url"] + "/v1", healthy["base_url"] + "/v1"], 2, 1.0)
    first = send_one(url)
    debug_status(first, 200)
    print("1) 폴백:", first["status"], "조각", first["chunks"], "업스트림",
          first["headers"]["x-upstream"], "TTFT", round(first["ttft"], 2), "초")

    # 2) 상한 2에 동시 6건 → 2건만 200, 나머지 429
    configure([slow["base_url"] + "/v1"], 2, 1.0)
    burst = serving_utils.run_in_threads(send_one, repeat_url(url, 6), 6)
    burst_codes = status_codes(burst)
    print("2) 상한 2에 동시 6건:", burst_codes)
    time.sleep(0.5)   # 응답을 다 보낸 뒤 BackgroundTask가 정리할 시간
    metrics_now = metrics()
    print("3) /metrics:", metrics_now)

    # 4) 자리가 모두 반납됐는지: 다시 2건 동시 → 둘 다 200
    again = serving_utils.run_in_threads(send_one, repeat_url(url, 2), 2)
    again_codes = status_codes(again)
    print("4) 다시 동시 2건:", again_codes)

    # 5) 업스트림이 모두 실패(아무도 없는 포트) → 503
    configure(["http://127.0.0.1:9599/v1"], 2, 1.0)
    failed = send_one(url)
    print("5) 업스트림 모두 실패:", failed["status"])

    for server in [gateway, stalled, healthy, slow]:
        gateway_utils.stop_app_server(server)
    return {"fallback": {"status": first["status"], "chunks": first["chunks"],
                         "upstream": first["headers"]["x-upstream"], "ttft": first["ttft"]},
            "concurrency_codes": burst_codes, "metrics": metrics_now,
            "again_codes": again_codes, "all_fail_status": failed["status"],
            "stalled_upstream": stalled["base_url"] + "/v1",
            "healthy_upstream": healthy["base_url"] + "/v1"}


def run_real():
    """llama-server를 켜고 직접 요청과 게이트웨이 경유 요청을 REAL_REPEAT번씩 번갈아 잼.

    입력: 없음
    반환: TTFT, 전체 시간의 중앙값(ms)과 오버헤드 dict
    """
    server = serving_utils.start_llm_server("ex02_llm.log")
    configure([server["base_url"] + "/v1"], 4, 30.0)
    gateway = gateway_utils.start_app_server(app, gateway_utils.GATEWAY_PORT)
    direct_url = server["base_url"] + "/v1/chat/completions"
    gateway_url = gateway["base_url"] + "/v1/chat/completions"
    send_one(direct_url)   # 워밍업: 첫 요청의 준비 시간을 측정에서 뺌
    direct = []
    via = []
    for number in range(REAL_REPEAT):   # ① 직접, ② 경유를 번갈아 (한쪽만 먼저 몰아 재면 순서 효과가 섞임)
        direct.append(send_one(direct_url))
        via.append(send_one(gateway_url))
    gateway_utils.stop_app_server(gateway)
    serving_utils.stop_server(server)
    report = {"direct_ttft_ms": 1000 * median(direct, "ttft"),
              "gateway_ttft_ms": 1000 * median(via, "ttft"),
              "direct_total_ms": 1000 * median(direct, "total"),
              "gateway_total_ms": 1000 * median(via, "total"),
              "direct_codes": status_codes(direct), "gateway_codes": status_codes(via),
              "gateway_chunks": via[0]["chunks"], "direct_chunks": direct[0]["chunks"]}
    # 게이트웨이 오버헤드 = 경유 − 직접
    report["overhead_ttft_ms"] = report["gateway_ttft_ms"] - report["direct_ttft_ms"]
    log_real(report)
    return report


def log_real(report):
    """직접, 경유 측정값을 표로 출력.

    입력: report: run_real의 반환값
    반환: 없음
    """
    rows = [{"경로": "직접", "TTFT_ms": report["direct_ttft_ms"],
             "전체_ms": report["direct_total_ms"]},
            {"경로": "경유", "TTFT_ms": report["gateway_ttft_ms"],
             "전체_ms": report["gateway_total_ms"]}]
    print(ax.table_text(rows, ["경로", "TTFT_ms", "전체_ms"]))
    print("오버헤드(TTFT):", round(report["overhead_ttft_ms"], 1), "ms")


def save_report(report, file_name):
    """results 폴더에 JSON으로 저장.

    입력
      report: 결과 dict
      file_name: 파일 이름
    반환: 없음
    """
    path = ax.save_json(report, ax.result_path(file_name))
    print("저장:", path)


def debug_status(result, expected):
    """응답 상태 코드 확인(게이트웨이 안에서 오류가 나면 500이 옴).

    입력
      result: send_one의 반환값
      expected: 기대하는 상태 코드
    반환: 없음(다르면 AssertionError)
    """
    if result["status"] == 500:
        print("[안내] 게이트웨이 안에서 오류가 남 → 위 Traceback의 마지막 줄(TODO 번호)을 확인")
    assert result["status"] == expected, f"상태 코드 {expected}이어야 함, 받은 값 {result['status']}"


def debug_check_selftest(report):
    """자가 점검 판정.

    입력: report: run_selftest의 반환값
    반환: 없음(어기면 AssertionError)
    """
    fallback = report["fallback"]
    codes = report["concurrency_codes"]
    numbers = report["metrics"]
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert fallback["status"] == 200, "폴백 요청은 200"
    assert fallback["chunks"] == 20, "가짜 업스트림의 조각 20개가 모두 와야 함"
    assert fallback["upstream"] == report["healthy_upstream"], "두 번째 업스트림으로 폴백"
    assert fallback["ttft"] > 1.0, "첫 업스트림에서 타임아웃 1초를 기다린 뒤 폴백"
    assert codes.count(200) == 2, "상한 2 → 200은 2건"
    assert codes.count(429) == 4, "상한 2 → 나머지 4건은 429"
    assert numbers["fallbacks"] == 1, "폴백 수 1"
    assert numbers["rejected_429"] == 4, "거절 수는 429 건수와 같음"
    assert numbers["ok"] == 3, "성공 수 = 폴백 1건 + 동시 요청 200 2건"
    assert report["again_codes"] == [200, 200], "자리가 모두 반납돼야 다시 2건이 200"
    assert report["all_fail_status"] == 503, "업스트림이 모두 실패하면 503"


def debug_check_real(report):
    """실제 엔진 측정 판정.

    입력: report: run_real의 반환값
    반환: 없음(어기면 AssertionError)
    """
    assert report["direct_codes"].count(200) == REAL_REPEAT, "직접 요청이 모두 200"
    assert report["gateway_codes"].count(200) == REAL_REPEAT, "경유 요청이 모두 200"
    assert report["gateway_chunks"] > 0, "경유 응답에 글자 조각이 와야 함"
    assert report["overhead_ttft_ms"] < 100, "게이트웨이 오버헤드(TTFT)는 100 ms 미만"


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
