"""수업 6 실습 MCP 도우미: 서버에 도구 등록, 서버 실행, 클라이언트 연결, 도구 목록 받기, 도구 호출

- 실습 파일은 이 모듈을 통째로 불러 씀: import mcp_utils → mcp_utils.함수이름(...)
- MCP 라이브러리(fastmcp)는 데코레이터와 비동기 문법(async, await)으로 쓰게 돼 있음
  → 그 부분을 이 파일 안에 모아 두고, 실습 파일은 평범한 함수 호출만 함
- 서버 쪽(ex06_mcp_server_q.py, ex06_mcp_server_sol.py)
    server = mcp_utils.make_server("week6-rag")
    mcp_utils.add_tool(server, search_docs, "도구 설명", 인자_스키마)
    mcp_utils.run_server(server)
- 클라이언트 쪽(ex06_mcp_client, ex07_agent_vs_vlm)
    session = mcp_utils.open_session(mcp_utils.pair_file("ex06_mcp_server", __file__))
    tools = mcp_utils.list_tools(session)
    text = mcp_utils.call_tool(session, "search_docs", {"query": "warranty", "k": 3})
    mcp_utils.close_session(session)
- 전송 방식
  - stdio(기본): 클라이언트가 서버 파일을 하위 프로세스로 띄우고 표준 입출력으로 주고받음
  - HTTP(선택): 서버를 --http 로 따로 띄우고 주소(http://127.0.0.1:9590/mcp)로 연결
- stdio 서버의 표준 출력은 MCP 전용 → 서버 파일에서 print()를 쓰면 통신이 깨짐, 로그는 mcp_utils.log()
- 환경 변수(선택)
    AX_MCP_PORT   HTTP로 띄울 때의 포트(기본 9590)
- 약속
  - 값을 여러 개 돌려줄 때는 dict 하나
  - 세션은 open_session / close_session 한 쌍
  - 닫기를 빠뜨려도 프로그램이 끝날 때 자동으로 닫음(atexit)

기호
  MCP: 모델이 쓸 도구를 서버가 알려 주고 불러 주는 통신 규약(Model Context Protocol)
  stdio: 표준 입출력(프로그램끼리 글을 주고받는 통로)
  세션: 클라이언트와 서버가 연결돼 있는 동안
  inputSchema: 도구가 받는 인자의 이름과 자료형을 적은 JSON 스키마
  async, await: 기다리는 동안 다른 일을 하게 하는 비동기 문법
  이벤트 루프: 비동기 함수를 차례로 실행해 주는 엔진
  스레드: 한 프로그램 안에서 동시에 도는 실행 줄기
자가 점검: pyc mcp_utils.py   (시험용 서버를 띄워 목록 받기 → 호출 → 닫기, GPU 불필요)
"""

import asyncio
import atexit
import json
import os
import subprocess
import sys
import threading

import axlab_common as ax

from fastmcp import Client
from fastmcp import FastMCP
from fastmcp.client.transports import StdioTransport
from fastmcp.tools import Tool

MCP_PORT = int(ax.env_or_default("AX_MCP_PORT", "9590"))   # HTTP로 띄울 때의 포트
OPEN_SESSIONS = []                                         # 열려 있는 세션 → 프로그램이 끝날 때 닫음


# ---------- 서버 쪽 ----------
def log(text):
    """서버 로그 한 줄을 표준 오류(stderr)로 냄(표준 출력은 MCP 통신 전용).

    입력: text: 로그 글
    반환: 없음
    """
    print(text, file=sys.stderr, flush=True)


def make_server(name):
    """MCP 서버 객체를 만듦.

    입력: name: 서버 이름(예: "week6-rag")
    반환: FastMCP 서버 객체(add_tool, run_server에 넘김)
    """
    return FastMCP(name)


def add_tool(server, function, description, parameters):
    """평범한 파이썬 함수 하나를 MCP 도구로 등록(데코레이터 @mcp.tool이 하는 일과 같음).

    입력
      server: make_server가 돌려준 서버 객체
      function: 도구로 내놓을 함수(괄호 없이 함수 자체를 넘김), 도구 이름 = 함수 이름
      description: 도구 설명(모델이 언제 쓸지 판단하는 글)
      parameters: 인자 스키마 dict(JSON 스키마, tools/list의 inputSchema로 나감)
    반환: 없음
    - 라이브러리는 함수의 타입 표시에서 스키마를 만들지만, 여기서는 스키마를 직접 적어 넘김
    - 스키마는 모델에 보여 주는 안내이고 값 검사는 함수 안에서 해야 함(사전조건은 코드가 검사)
    """
    tool = Tool.from_function(function, name=function.__name__, description=description)
    tool.parameters = parameters   # 함수 모양에서 만든 스키마를 직접 적은 스키마로 바꿈
    server.add_tool(tool)


def run_server(server):
    """MCP 서버를 실행(끝날 때까지 돌아오지 않음).

    입력: server: 도구를 등록한 서버 객체
    반환: 없음
    - 기본은 stdio: 클라이언트가 이 파일을 하위 프로세스로 띄워 표준 입출력으로 통신
    - 실행 인자에 --http 가 있으면 HTTP: http://127.0.0.1:9590/mcp 에서 요청을 받음
    """
    if "--http" in sys.argv:
        server.run(transport="http", host="127.0.0.1", port=MCP_PORT)
    else:
        server.run(transport="stdio", show_banner=False)   # show_banner=False: 시작 그림을 찍지 않음


# ---------- 클라이언트 쪽: 비동기 부분 ----------
async def session_main(session):
    """세션 스레드가 실행하는 비동기 함수: 서버에 연결하고 닫으라는 신호가 올 때까지 유지.

    입력: session: open_session이 만든 세션 dict
    반환: 없음
    - async def: 비동기 함수(이벤트 루프가 실행)
    - async with: 연결을 열고, 블록을 나갈 때 자동으로 닫음(하위 프로세스도 함께 끝냄)
    - await: 그 일이 끝날 때까지 기다림(기다리는 동안 이벤트 루프는 다른 요청을 처리)
    """
    session["stop"] = asyncio.Event()   # 닫으라는 신호(close_session이 켬)
    try:
        async with Client(session["transport"]) as client:
            session["client"] = client
            session["ready"].set()          # 연결 완료를 open_session에 알림
            await session["stop"].wait()    # 닫으라는 신호를 기다림
    except BaseException as error:          # 연결 실패 등 → 오류를 적어 두고 알림
        session["error"] = error
        session["ready"].set()


def session_thread(session):
    """세션 스레드가 하는 일: 이벤트 루프를 돌려 session_main을 끝까지 실행.

    입력: session: 세션 dict
    반환: 없음
    """
    asyncio.set_event_loop(session["loop"])
    session["loop"].run_until_complete(session_main(session))
    session["loop"].close()


def wait_result(session, coroutine, timeout):
    """비동기 호출 하나를 세션의 이벤트 루프에 맡기고 결과가 올 때까지 기다림.

    입력
      session: 세션 dict
      coroutine: 실행할 비동기 호출(예: client.list_tools())
      timeout: 기다릴 최대 시간(초)
    반환: 그 호출의 결과
    """
    future = asyncio.run_coroutine_threadsafe(coroutine, session["loop"])
    return future.result(timeout=timeout)


# ---------- 클라이언트 쪽: 실습 파일이 부르는 함수 ----------
def pair_file(base, this_file):
    """실습 파일 짝에 맞는 서버 파일 이름: q 파일이면 base_q.py, sol 파일이면 base_sol.py.

    입력
      base: 서버 파일 이름의 앞부분(예: "ex06_mcp_server")
      this_file: 부르는 실습 파일의 경로(__file__)
    반환: 서버 파일 이름(예: "ex06_mcp_server_q.py")
    """
    if os.path.basename(this_file).endswith("_q.py"):
        return base + "_q.py"
    return base + "_sol.py"


def explain_server_failure(target, server_args=None):
    """서버 파일이 시작하다 멈췄을 때 그 이유를 찾아 화면에 알림(연결 실패 직후 부름).

    입력
      target: 서버 파일 이름 또는 경로
      server_args: 서버 파일에 넘긴 실행 인자 리스트(없으면 None)
    반환: 이유 글(서버 파일이 오류로 끝났으면 마지막 오류 줄과 할 일, 아니면 "")
    - 서버 파일을 입력 없이 한 번 더 실행해 표준 오류의 마지막 줄을 봄
    - 하위 프로세스의 오류는 클라이언트 화면에서 묻히기 쉬워 따로 찍음
    """
    script = target
    if not os.path.isabs(script):
        script = os.path.join(ax.HERE, script)
    command = [sys.executable, script]
    if server_args:
        for arg in server_args:
            command.append(str(arg))
    try:
        done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", cwd=ax.HERE,
                              timeout=120)
    except subprocess.TimeoutExpired:
        return ""
    lines = []
    for line in done.stderr.splitlines():
        if line.strip() != "":
            lines.append(line)
    if done.returncode == 0 or len(lines) == 0:
        return ""
    name = os.path.basename(script)
    reason = f"서버 파일 {name}이(가) 시작하다 멈춤 ({lines[-1]})"
    if "NotImplementedError" in lines[-1]:
        reason = reason + f" → {name}의 TODO를 먼저 채운 뒤 다시 실행"
    print("", file=sys.stderr)
    print(f"[MCP] {reason}", file=sys.stderr)
    print("", file=sys.stderr, flush=True)
    return reason


def open_session(target, extra_env=None, server_args=None):
    """MCP 서버에 연결해 세션을 엶.

    입력
      target: 서버 파일 이름(예: "ex06_mcp_server_sol.py") 또는 HTTP 주소("http://…/mcp")
              파일 이름이면 그 파일을 하위 프로세스로 띄움(stdio)
      extra_env: 서버 프로세스에 더 넘길 환경 변수 dict(없으면 None)
      server_args: 서버 파일에 넘길 실행 인자 리스트(없으면 None)
    반환: 세션 dict
      target: 연결한 대상
      loop, thread, client, transport, ready, stop, error, closed: 내부에서 쓰는 값
    - 서버 프로세스는 지금 환경 변수를 그대로 물려받음(HF_HOME 등)
    - 연결에 실패하면 RuntimeError (서버 파일이 시작하다 멈췄으면 그 오류 줄과 할 일을 담음)
    - 다 쓰면 close_session(반환값)으로 닫음
    """
    transport = target   # HTTP 주소는 그대로 넘김
    if not target.startswith("http"):
        script = target
        if not os.path.isabs(script):   # 파일 이름만 주면 이 폴더의 파일
            script = os.path.join(ax.HERE, script)
        env = dict(os.environ)
        if "FASTMCP_LOG_LEVEL" not in env:
            env["FASTMCP_LOG_LEVEL"] = "WARNING"   # 서버의 시작 안내 줄을 줄임
        if extra_env:
            for key in extra_env:
                env[key] = str(extra_env[key])
        command_args = [script]
        if server_args:
            for arg in server_args:
                command_args.append(str(arg))
        # 같은 파이썬(sys.executable)으로 서버 파일을 실행
        # keep_alive=False: 세션을 닫으면 서버 프로세스도 끝냄
        transport = StdioTransport(sys.executable, command_args, env=env, cwd=ax.HERE,
                                   keep_alive=False)
    session = {"target": target, "transport": transport, "loop": asyncio.new_event_loop(),
               "thread": None, "client": None, "ready": threading.Event(), "stop": None,
               "error": None, "closed": False}
    thread = threading.Thread(target=session_thread, args=(session,), daemon=True)
    session["thread"] = thread
    thread.start()
    session["ready"].wait(timeout=60)   # 연결될 때까지(최대 60초) 기다림
    if session["client"] is None:
        session["closed"] = True
        reason = str(session["error"])
        if not target.startswith("http"):
            found = explain_server_failure(target, server_args)   # 서버 파일이 멈춘 이유
            if found != "":
                reason = found
        raise RuntimeError(f"MCP 서버 연결 실패: {target}, {reason}")
    OPEN_SESSIONS.append(session)
    return session


def list_tools(session):
    """서버가 내놓은 도구 목록을 받음(MCP의 tools/list).

    입력: session: open_session이 돌려준 세션 dict
    반환: 도구 dict의 리스트
      name: 도구 이름
      description: 도구 설명
      inputSchema: 인자 스키마(dict)
    """
    listed = wait_result(session, session["client"].list_tools(), 60)
    tools = []
    for tool in listed:
        description = tool.description
        if description is None:
            description = ""
        tools.append({"name": tool.name, "description": description,
                      "inputSchema": tool.input_schema})
    return tools


def call_tool(session, name, arguments, timeout=180):
    """서버의 도구 하나를 부르고 결과 글을 받음(MCP의 tools/call).

    입력
      session: 세션 dict
      name: 도구 이름
      arguments: 인자 dict
      timeout: 기다릴 최대 시간(초)
    반환: 결과 글(문자열, 결과 블록이 여러 개면 줄바꿈으로 이음)
    - 도구가 오류를 내도 멈추지 않고 서버가 준 오류 글을 그대로 돌려줌
    """
    call = session["client"].call_tool(name, arguments, raise_on_error=False)
    result = wait_result(session, call, timeout)
    texts = []
    blocks = result.content
    if not blocks:
        blocks = []
    for block in blocks:
        texts.append(getattr(block, "text", ""))   # 글이 아닌 블록은 빈 문자열
    return "\n".join(texts)


def close_session(session):
    """세션을 닫음(stdio면 서버 프로세스도 끝남).

    입력: session: 세션 dict
    반환: 없음
    - 이미 닫았으면 아무 일도 하지 않음
    """
    if session["closed"]:
        return
    session["closed"] = True
    session["loop"].call_soon_threadsafe(session["stop"].set)   # 닫으라는 신호를 켬
    session["thread"].join(timeout=20)
    remaining = []
    for other in OPEN_SESSIONS:
        if other is not session:
            remaining.append(other)
    OPEN_SESSIONS.clear()
    for other in remaining:
        OPEN_SESSIONS.append(other)


def close_all_sessions():
    """아직 열려 있는 세션을 모두 닫음(프로그램이 끝날 때 자동 실행).

    입력: 없음
    반환: 없음
    """
    while len(OPEN_SESSIONS) > 0:
        close_session(OPEN_SESSIONS[0])


def to_openai_tools(tools, allow=None):
    """MCP 도구 목록을 채팅 요청의 tools 형식(OpenAI 형식)으로 바꿈.

    입력
      tools: list_tools가 돌려준 도구 dict의 리스트
      allow: 허용할 도구 이름 리스트(None이면 모두)
    반환: 도구 스키마 리스트
      [{"type": "function", "function": {"name", "description", "parameters"}}]
    """
    converted = []
    for tool in tools:
        if allow is not None and tool["name"] not in allow:
            continue
        function = {"name": tool["name"], "description": tool["description"],
                    "parameters": tool["inputSchema"]}
        converted.append({"type": "function", "function": function})
    return converted


# ---------- 자가 점검 ----------
def self_check_echo(text, times=1):
    """자가 점검용 도구: 받은 글을 times번 이어 붙여 돌려줌.

    입력
      text: 글
      times: 반복 횟수(1~3)
    반환: JSON 글
    """
    if not isinstance(times, int) or times < 1 or times > 3:
        return json.dumps({"ok": False, "error": "times는 1~3"}, ensure_ascii=False)
    return json.dumps({"ok": True, "result": text * times}, ensure_ascii=False)


def self_check_server():
    """자가 점검용 서버를 실행(이 파일을 --serve 로 실행했을 때).

    입력: 없음
    반환: 없음
    """
    server = make_server("self-check")
    properties = {"text": {"type": "string"},
                  "times": {"type": "integer", "minimum": 1, "maximum": 3}}
    parameters = {"type": "object", "properties": properties, "required": ["text"]}
    add_tool(server, self_check_echo, "Repeat the text. times is 1-3.", parameters)
    run_server(server)


def self_check():
    """시험용 서버를 띄워 목록 받기 → 호출 → 사전조건 위반 호출 → 닫기를 해 봄.

    입력: 없음
    반환: 없음
    """
    session = open_session(os.path.realpath(__file__), None, ["--serve"])
    tools = list_tools(session)
    print("도구 목록:", tools)
    good = call_tool(session, "self_check_echo", {"text": "ab", "times": 2})
    bad = call_tool(session, "self_check_echo", {"text": "ab", "times": 9})
    print("호출:", good)
    print("사전조건 위반:", bad)
    print("tools 형식:", to_openai_tools(tools, ["self_check_echo"]))
    close_session(session)
    assert tools[0]["name"] == "self_check_echo", "도구 이름이 다름"
    assert tools[0]["inputSchema"]["properties"]["times"]["maximum"] == 3, "스키마가 다름"
    assert json.loads(good)["result"] == "abab", "호출 결과가 다름"
    assert json.loads(bad)["ok"] is False, "사전조건 위반을 막지 못함"
    print("[PASS] mcp_utils")


atexit.register(close_all_sessions)   # 프로그램이 끝날 때 남은 세션을 닫음

# 이 파일을 직접 실행했을 때만 자가 점검을 함 (다른 파일에서 import하면 실행하지 않음)
if __name__ == "__main__":
    if "--serve" in sys.argv:
        self_check_server()
    else:
        self_check()
