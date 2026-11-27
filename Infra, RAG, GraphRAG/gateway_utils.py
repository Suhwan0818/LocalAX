"""수업 5 M6 게이트웨이 실습 도우미: 업스트림 스트림 열기, 웹 앱을 백그라운드로 켜기와 끄기, 시험용 가짜 업스트림

- 실습 파일은 이 모듈을 통째로 불러 씀: import gateway_utils → gateway_utils.함수이름(...)
- 하는 일
  - 업스트림(엔진)에 스트리밍 요청을 열고 첫 조각을 정한 시간 안에 받는지 확인
  - 받은 조각을 클라이언트에 그대로 넘길 반복자 만들기
  - FastAPI 앱을 같은 프로그램 안에서 백그라운드로 켜기와 끄기
  - GPU 없이 시험할 가짜 업스트림(정한 시간 뒤에 조각을 흘려 보내는 서버) 만들기
- 포트
    9570              게이트웨이
    9571, 9572, 9573  시험용 가짜 업스트림
- 약속
  - 값을 여러 개 돌려줄 때는 dict 하나
  - 서버는 start_app_server / stop_app_server 한 쌍
- 이 모듈은 fastapi, uvicorn, requests만 씀(게이트웨이 컨테이너에 함께 넣는 파일)

기호
  게이트웨이: 클라이언트와 엔진 사이에서 요청을 받아 넘기는 서비스 계층
  업스트림: 게이트웨이가 요청을 넘기는 뒤쪽 서버(엔진)
  스트리밍: 답을 조각조각 흘려 보내는 응답 방식
  조각(chunk): 스트리밍으로 한 번에 오는 바이트 묶음
  반복자: for 문이나 next()로 값을 하나씩 꺼낼 수 있는 것
  포트: 서버가 요청을 받는 번호
"""

import functools
import itertools
import json
import socket
import threading
import time

import requests
import urllib3
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

GATEWAY_PORT = 9570                  # 게이트웨이 포트
MOCK_PORTS = [9571, 9572, 9573]      # 시험용 가짜 업스트림 포트
CONNECT_TIMEOUT = 3                  # 업스트림에 접속을 기다릴 최대 시간(초)
STOP_WAIT = 2                        # 서버를 끌 때 스레드가 끝나기를 기다릴 최대 시간(초)


# ---------- 업스트림 스트림 ----------
def open_stream(url, body, first_token_timeout):
    """업스트림에 스트리밍 요청을 열고 첫 조각을 받음.

    입력
      url: 업스트림 주소 전체(예: "http://127.0.0.1:9560/v1/chat/completions")
      body: 요청 본문 dict("stream": True는 이 함수가 넣음)
      first_token_timeout: 첫 조각을 기다릴 최대 시간(초)
    반환: 스트림 dict
      ok: True(첫 조각까지 받음) / False(접속 실패, 200이 아닌 응답, 시간 초과)
      status: HTTP 상태 코드(접속하지 못했으면 None)
      error: 실패 이유(성공이면 "")
        "TimeoutError": 접속이나 첫 조각이 정한 시간 안에 오지 않음
        "ConnectionError": 접속하지 못함(서버가 꺼져 있음 등)
        "HTTP 503" 같은 글: 200이 아닌 응답
      first: 첫 조각(바이트)
      first_sec: 첫 조각까지 걸린 시간(초)
      response: 열어 둔 응답(다 쓰면 close_stream으로 닫음)
      rest: 나머지 조각을 하나씩 주는 반복자
    - 조각 사이 간격도 first_token_timeout초를 넘으면 중간에 끊김
    """
    payload = dict(body)       # 받은 dict를 바꾸지 않게 사본을 만듦
    payload["stream"] = True
    stream = {"ok": False, "status": None, "error": "", "first": b"", "first_sec": None,
              "response": None, "rest": None}
    start = time.perf_counter()
    try:
        # timeout=(접속 대기, 읽기 대기): 읽기 대기는 조각 하나를 기다리는 시간
        response = requests.post(url, json=payload, stream=True,
                                 timeout=(CONNECT_TIMEOUT, first_token_timeout))
    except requests.RequestException as error:   # 접속 실패, 응답 머리말 시간 초과
        stream["error"] = error_name(error)
        return stream
    stream["status"] = response.status_code
    stream["response"] = response
    if response.status_code != 200:
        stream["error"] = f"HTTP {response.status_code}"
        response.close()
        return stream
    rest = response.iter_content(chunk_size=None)   # 서버가 보낸 조각을 오는 대로 주는 반복자
    try:
        first = next(rest)   # 첫 조각 하나를 꺼냄(읽기 대기 시간을 넘기면 오류)
    except (requests.RequestException, StopIteration) as error:   # 시간 초과, 조각 없이 끝남
        stream["error"] = error_name(error)
        response.close()
        return stream
    stream["ok"] = True
    stream["first"] = first
    stream["first_sec"] = time.perf_counter() - start
    stream["rest"] = rest
    return stream


def error_name(error):
    """예외를 로그에 적을 이름으로 바꿈(시간 초과는 모두 "TimeoutError").

    입력: error: open_stream 안에서 잡은 예외
    반환: 이름 문자열("TimeoutError", "ConnectionError", "StopIteration" 등)
    - requests는 조각을 기다리다 시간이 넘으면 ConnectionError 안에 ReadTimeoutError를 담아 올림
      → 겉 이름만 보면 접속 실패와 구분되지 않아 안에 담긴 예외까지 확인
    """
    if isinstance(error, requests.Timeout):   # 접속 시간 초과, 응답 머리말 시간 초과
        return "TimeoutError"
    for inner in error.args:                  # 조각을 기다리다 시간 초과(안에 담긴 예외)
        if isinstance(inner, urllib3.exceptions.TimeoutError):
            return "TimeoutError"
    return type(error).__name__


def stream_iterator(stream):
    """open_stream이 연 스트림의 조각을 처음부터 끝까지 하나씩 주는 반복자를 만듦.

    입력: stream: open_stream의 반환값(ok가 True인 것)
    반환: 반복자(첫 조각 → 나머지 조각 순)
    예: StreamingResponse(gateway_utils.stream_iterator(stream), media_type="text/event-stream")
    """
    return itertools.chain([stream["first"]], stream["rest"])   # 첫 조각 뒤에 나머지를 이어 붙임


def close_stream(stream):
    """open_stream이 연 응답을 닫음(이미 닫혔거나 열지 못했으면 아무 일도 하지 않음).

    입력: stream: open_stream의 반환값
    반환: 없음
    """
    response = stream["response"]
    if response is not None:
        response.close()


# ---------- 웹 앱을 백그라운드로 켜기와 끄기 ----------
def port_in_use(port):
    """포트를 이미 다른 프로그램이 쓰고 있는지 확인.

    입력: port: 포트 번호
    반환: True(사용 중) / False(비어 있음)
    """
    connection = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    connection.settimeout(0.5)
    code = connection.connect_ex(("127.0.0.1", port))   # 0이면 접속 성공 = 누군가 쓰는 중
    connection.close()
    return code == 0


def start_app_server(app, port):
    """FastAPI 앱을 이 프로그램 안에서 백그라운드로 켬(스레드 하나가 서버를 돌림).

    입력
      app: FastAPI 앱
      port: 포트 번호
    반환: 서버 정보 dict
      base_url: 요청 주소(예: http://127.0.0.1:9570)
      port
      server: uvicorn 서버
      thread: 서버를 돌리는 스레드
    - 포트가 사용 중이면 RuntimeError
    - 다 쓰면 stop_app_server(반환값)로 끔, 프로그램이 끝나면 함께 꺼짐
    """
    if port_in_use(port):
        raise RuntimeError(f"포트 {port}를 이미 다른 프로그램이 쓰는 중 "
                           f"(확인: ss -ltnp | grep :{port})")
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)   # daemon: 프로그램이 끝나면 함께 끝남
    thread.start()
    start = time.time()
    while not server.started:   # 서버가 요청을 받을 준비가 될 때까지 기다림
        if time.time() - start > 30:
            raise TimeoutError(f"웹 앱(:{port})이 30초 안에 준비되지 않음")
        time.sleep(0.05)
    return {"base_url": f"http://127.0.0.1:{port}", "port": port,
            "server": server, "thread": thread}


def stop_app_server(app_server):
    """start_app_server로 켠 서버를 끔.

    입력: app_server: start_app_server의 반환값
    반환: 없음
    - 새 요청은 바로 받지 않음, 스레드가 끝나기를 STOP_WAIT초까지만 기다림
    - 응답을 보내는 중인 서버(멈춘 가짜 업스트림 등)는 그 응답이 끝나거나 프로그램이 끝날 때 함께 끝남
    """
    app_server["server"].should_exit = True        # 서버에 '끝내라'고 알림
    app_server["thread"].join(timeout=STOP_WAIT)   # 스레드가 끝날 때까지 잠깐 기다림


# ---------- 시험용 가짜 업스트림 ----------
def mock_next_chunk(state):
    """가짜 업스트림이 다음에 보낼 조각 하나를 만듦(부를 때마다 다음 조각).

    입력: state: {"index": 지금까지 보낸 조각 수, "config": 가짜 업스트림 설정}
    반환: 조각(바이트), 더 보낼 것이 없으면 b""
    - 첫 조각 전에는 delay_first초, 그 뒤 조각 사이에는 token_gap초를 기다림
    """
    config = state["config"]
    index = state["index"]
    state["index"] = index + 1
    if index > config["token_count"]:   # 끝 표시까지 보냄 → 빈 바이트로 끝을 알림
        return b""
    if index == 0:
        time.sleep(config["delay_first"])
    else:
        time.sleep(config["token_gap"])
    if index == config["token_count"]:   # 토큰을 다 보낸 뒤 끝 표시
        return b"data: [DONE]\n\n"
    chunk = {"choices": [{"delta": {"content": f"t{index} "}, "index": 0}]}
    line = "data: " + json.dumps(chunk) + "\n\n"
    return line.encode("utf-8")


def mock_chat(config):
    """가짜 업스트림의 /v1/chat/completions: 설정대로 조각을 흘려 보냄.

    입력: config: make_mock_upstream이 만든 설정 dict
    반환: 스트리밍 응답
    """
    state = {"index": 0, "config": config}
    next_chunk = functools.partial(mock_next_chunk, state)   # state를 미리 넣어 둔 함수
    chunks = iter(next_chunk, b"")   # next_chunk()를 되풀이해 부르다 b""가 나오면 끝나는 반복자
    return StreamingResponse(chunks, media_type="text/event-stream")


def mock_health():
    """가짜 업스트림의 /health (입력: 없음 / 반환: {"status": "ok"})."""
    return {"status": "ok"}


def make_mock_upstream(delay_first, token_count=20, token_gap=0.01):
    """시험용 가짜 업스트림 앱을 만듦(GPU 없이 게이트웨이를 시험할 때 엔진 대신 씀).

    입력
      delay_first: 첫 조각을 보내기 전에 기다리는 시간(초) — 크게 주면 '멈춘 엔진'
      token_count: 보낼 토큰 조각 수
      token_gap: 조각 사이 간격(초)
    반환: FastAPI 앱 — start_app_server(앱, 포트)로 켬
    - 응답 조각: data: {"choices": [{"delta": {"content": "t0 "}}]} 꼴 token_count개 + data: [DONE]
    """
    config = {"delay_first": delay_first, "token_count": token_count, "token_gap": token_gap}
    app = FastAPI()
    endpoint = functools.partial(mock_chat, config)   # config를 미리 넣어 둔 함수
    app.add_api_route("/v1/chat/completions", endpoint, methods=["POST"], name="mock_chat")
    app.add_api_route("/health", mock_health, methods=["GET"])
    return app
