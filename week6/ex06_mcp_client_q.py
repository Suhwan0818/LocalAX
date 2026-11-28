"""ex06 MCP 클라이언트: 보고서 검색을 MCP 도구로 연결, 루프 코드는 그대로 (M10 실습 3)

학습 목표
- ex06_mcp_server_q.py(서버 이름 week6-rag, stdio)를 하위 프로세스로 띄우고
  도구 목록(tools/list)으로 도구를 발견
  - 서버 파일의 TODO(1)(search_docs 등록)을 먼저 채우고 이 파일을 실행
- 발견한 도구를 tools 형식으로 바꿔 에이전트 루프(agent.run_agent)의 도구 자리에 넣음
  - 모델이 도구를 부르면 서버에 호출(tools/call) → 루프 코드는 그대로, 바뀌는 것은 도구의 출처뿐
- 허용 목록(ALLOW = search_docs, calculate)에 있는 도구만 루프에 연결 (이름 충돌과 신뢰 경계 대비)
- 경로 비교: retrieval 문항(data/golden.json, 20문항)을 (A) 직접 등록한 도구, (B) MCP를 거친 도구로 돌려
  정답률, 문항당 시간, 문항당 도구 호출 수를 비교
- 세션 수명 실험: 같은 세션에서 note_add → note_list, 세션을 닫고 새로 연 뒤 note_list
- 덱 상세본의 장: '클라이언트 발견 · 호출 코드', 'MCP 운영의 주의 두 가지',
  'MCP 메시지 흐름: 발견 후 호출', '신뢰 경계(Trust Boundary)의 안과 밖'

TODO (q에서 비우는 함수 2개, 루프, 경로 비교, 세션 수명 실험, 저장, 판정은 제공)
- 먼저 서버 파일 ex06_mcp_server_q.py의 TODO(1) register_search_docs
- TODO(1) discover_tools: 도구 목록을 받아 허용 목록에 있는 도구만 tools 형식으로 바꿈
- TODO(2) execute_mcp: 허용 목록 밖이면 NOT_ALLOWED 오류 봉투, 안이면 MCP 서버의 도구를 호출
- --no-llm은 서버 TODO, TODO(1), (2)와 도구 결과가 직접 호출과 같은지만 확인 (GPU 불필요)

- 기호
  MCP: 모델이 쓸 도구를 서버가 알려 주고 불러 주는 통신 규약 (Model Context Protocol)
  stdio: 표준 입출력 (클라이언트가 서버 파일을 하위 프로세스로 띄워 주고받음)
  세션: 클라이언트와 서버가 연결돼 있는 동안 (stdio에서는 서버 프로세스 하나의 수명)
  tools/list: 서버에 도구 목록을 묻는 MCP 메시지
  tools/call: 서버의 도구를 부르는 MCP 메시지
  inputSchema: 도구가 받는 인자의 이름, 자료형, 범위를 적은 JSON 스키마
  tools 형식: 채팅 요청에 싣는 도구 명세 {"type": "function", "function": {name, description,
              parameters}}
  ALLOW: 루프에 연결할 도구 이름의 허용 목록
  NOT_ALLOWED: 허용 목록 밖의 도구를 부름 (이 실습에서 정한 오류 코드)
  오류 봉투: 실패를 {"ok": false, "error": {code, message, retryable, hint}} 글로 돌려줌
  사전조건: 실행 전에 참이어야 하는 조건 (search_docs의 k는 1~5 정수)
  retrieval: data/golden.json의 검색 문항 (질문 q, 정답 a, 20문항)
  accuracy: 답 안에 정답 문자열이 든 문항의 비율
  latency_per_q_s: 문항당 걸린 시간 (초)
  calls_per_q: 문항당 도구 호출 수
실행: pyc ex06_mcp_client_q.py --no-llm   (서버 발견, 허용 목록, 세션 수명만, GPU 불필요)
      pyc ex06_mcp_client_q.py            (llama-server를 켜고 경로 비교, 포트 9580)
산출: results/ex06_mcp_compare.json
"""

import argparse
import json
import time

import axlab_common as ax
import agent_common as agent
import mcp_utils
import mm_common as mm
import serving_utils

SERVER_FILE = mcp_utils.pair_file("ex06_mcp_server", __file__)   # 짝 서버 파일 (q면 _q.py)
ALLOW = ["search_docs", "calculate"]    # 경로 비교는 실습 1과 같은 도구 2개만 → 허용 목록
STATE = {"session": None}               # 지금 열려 있는 MCP 세션 (execute_mcp가 씀)


def discover_tools(session):
    """서버의 도구 목록을 받아 허용 목록에 있는 도구만 tools 형식으로 바꿈.

    입력: session: mcp_utils.open_session이 돌려준 세션 dict
    반환: {"names": 발견한 도구 이름 리스트,
           "discovered": [{"name", "description", "inputSchema"}, …] (모든 도구),
           "mcp_tools": 허용 목록에 있는 도구의 tools 형식 리스트}
    """
    # TODO(1): 도구 목록(tools/list) → 도구마다 이름을 모으고, 허용 목록이면 tools 형식으로
    #   힌트: 쓰는 도구와 값
    #         mcp_utils.list_tools(session) = 서버가 내놓은 도구 dict의 리스트 (MCP의 tools/list)
    #           tool["name"] = 도구 이름
    #           tool["description"] = 도구 설명
    #           tool["inputSchema"] = 인자 스키마
    #         ALLOW = 루프에 연결할 도구 이름의 허용 목록
    #   힌트: tools 형식 = 채팅 요청에 싣는 도구 명세
    #         {"type": "function", "function": {"name": …, "description": …, "parameters": …}}
    #         MCP 도구의 inputSchema가 parameters 자리에 들어감
    #   힌트: ① mcp_utils.list_tools로 서버의 도구 목록을 받음
    #         ② 도구 이름을 모을 빈 리스트와 tools 형식 명세를 모을 빈 리스트를 만듦
    #         ③ 받은 도구 목록을 하나씩 돌며 아래를 함
    #         ④ 그 도구의 이름을 이름 리스트에 덧붙임                       ← 발견한 도구는 모두 이름을 모음
    #            이름이 ALLOW에 있을 때만                                    ← 허용 목록에 있는 도구만 루프에 연결
    #              키가 name, description, parameters인 dict를 만듦
    #                name, description은 도구의 같은 키 값
    #                parameters는 도구의 inputSchema
    #              그 dict를 위 tools 형식으로 감싸 명세 리스트에 덧붙임
    #         ⑤ 다 돌면 키가 names, discovered, mcp_tools인 dict를 return (키 이름은 글자 그대로)
    #            names는 이름 리스트, discovered는 받은 도구 목록 그대로, mcp_tools는 명세 리스트
    #   힌트: 허용 목록은 이름 충돌과 신뢰 경계에 대비하는 장치
    #   힌트: --no-llm에서 발견한 도구 5개, 루프에 연결 2개가 나옴
    #         덱 상세본에서 제목이 '클라이언트 발견'으로 시작하는 장과 견줘 봄
    #         그 장의 '허용 목록에 있으면 tools 스키마로 바꿔 추가'가 ④에 해당
    tools = mcp_utils.list_tools(session)   # tools/list
    names = []
    mcp_tools = []
    for tool in tools:
        names.append(tool["name"])   # 발견한 도구는 모두 이름을 모음
        if tool["name"] in ALLOW:    # 허용 목록에 있는 도구만 루프에 연결
            function = {"name": tool["name"], "description": tool["description"],
                        "parameters": tool["inputSchema"]}
            mcp_tools.append({"type": "function", "function": function})
    return {"names": names, "discovered": tools, "mcp_tools": mcp_tools}


def execute_mcp(name, arguments):
    """루프가 부르는 도구 실행 함수: MCP 서버의 도구를 호출 (agent.execute_tool 자리에 넣음).

    입력
      name: 도구 이름 (모델이 고른 것)
      arguments: 인자 dict
    반환: 결과 글 (봉투 JSON 글)
    """
    # TODO(2): 허용 목록 밖이면 NOT_ALLOWED 오류 봉투, 안이면 지금 세션으로 도구 호출(tools/call)
    #   힌트: 쓰는 도구와 값
    #         agent.error_envelope(code, message, retryable, hint) = 오류 봉투(JSON 글)
    #         mcp_utils.call_tool(세션, 도구 이름, 인자 dict) = 서버의 도구를 부른 결과 글 (MCP의 tools/call)
    #         STATE["session"] = 지금 열려 있는 MCP 세션
    #         ALLOW = 허용 목록
    #   힌트: ① name이 ALLOW에 없으면 agent.error_envelope로 만든 봉투를 return
    #            code는 "NOT_ALLOWED" (글자 그대로)
    #            message는 f"허용 목록 밖: {name}" (글자 그대로)
    #            retryable은 False
    #            hint는 f"사용 가능: {ALLOW}" (글자 그대로)
    #         ② 허용 목록 안이면 mcp_utils.call_tool에 지금 세션, 도구 이름, 인자를 넘겨 받은 결과 글을 return
    #   힌트: k 범위 같은 사전조건은 여기서 검사하지 않음 → 서버의 도구가 검사해 오류 봉투로 돌려줌
    #   힌트: --no-llm에서 note_add는 NOT_ALLOWED 오류 봉투로 막힘
    #         search_docs 결과가 직접 호출과 같은 문항 = 전체 문항 수 (20 / 20)
    #         20 / 20보다 적으면 서버 TODO(1)에 넘긴 함수부터 확인 (서버 파일의 search_docs인지)
    if name not in ALLOW:
        return agent.error_envelope("NOT_ALLOWED", f"허용 목록 밖: {name}", False,
                                    f"사용 가능: {ALLOW}")
    return mcp_utils.call_tool(STATE["session"], name, arguments)   # tools/call


def session_lifetime():
    """세션 수명 실험: 같은 세션의 메모와 새로 연 세션의 메모를 비교.

    입력: 없음
    반환: {"session_kept": 같은 세션에서 본 메모 리스트,
           "new_process_each_call": 세션을 닫고 새로 연 뒤 본 메모 리스트}
    """
    note = {"text": "remember: Atlas-L 19.8GB"}
    session = mcp_utils.open_session(SERVER_FILE)               # (1) 세션 유지
    mcp_utils.call_tool(session, "note_add", note)
    kept = json.loads(mcp_utils.call_tool(session, "note_list", {}))
    mcp_utils.close_session(session)
    session = mcp_utils.open_session(SERVER_FILE)               # (2) 호출마다 새 프로세스
    mcp_utils.call_tool(session, "note_add", note)
    mcp_utils.close_session(session)                            # 닫으면 서버 프로세스도 끝남
    session = mcp_utils.open_session(SERVER_FILE)
    fresh = json.loads(mcp_utils.call_tool(session, "note_list", {}))
    mcp_utils.close_session(session)
    return {"session_kept": kept["result"], "new_process_each_call": fresh["result"]}


def run_path(base_url, questions, tools, execute, tag):
    """문항마다 에이전트 루프를 돌려 정답률, 문항당 시간, 문항당 도구 호출 수를 냄.

    입력
      base_url: LLM 서버 주소
      questions: 문항 리스트 [{"q", "a"}, …]
      tools: 도구 스키마 리스트
      execute: 도구 실행 함수
      tag: 경로 이름 ("direct" 또는 "mcp")
    반환: {"accuracy", "latency_per_q_s", "calls_per_q"}
    """
    rows = []
    for item in questions:
        start = time.perf_counter()             # perf_counter: 짧은 시간을 재는 시계
        record = agent.run_agent(base_url, item["q"], tools, execute, agent.make_budget(), True,
                                 30, agent.N_CTX, None, agent.SYSTEM_PROMPT, False, tag)
        row = {"hit": mm.hit(record["answer"], item["a"]), "n_calls": len(record["tools"]),
               "latency_s": round(time.perf_counter() - start, 2)}
        rows.append(row)
        mark = "X"
        if row["hit"]:
            mark = "O"
        # {:5.1f} = 5칸 소수 첫째 자리, {:50s} = 50칸 글자
        print(f"  [{tag}] [{mark}] calls={row['n_calls']} {row['latency_s']:5.1f}s "
              f"{item['q'][:50]:50s} -> {record['answer'][:30]!r}")
    n_hit = 0
    latency = 0.0
    n_calls = 0
    for row in rows:                            # 문항당 평균의 분자: 정답 수, 시간, 호출 수
        if row["hit"]:
            n_hit = n_hit + 1
        latency = latency + row["latency_s"]
        n_calls = n_calls + row["n_calls"]
    n = len(rows)
    return {"accuracy": round(n_hit / n, 2), "latency_per_q_s": round(latency / n, 2),
            "calls_per_q": round(n_calls / n, 2)}


# ---------- wrapper 이름표 ----------
# 실제 동작
#   setup_: 준비
#   run_: 실행
#   save_: 저장
# 디버깅, 로그
#   debug_: 검증
#   log_: 화면 출력
def main():
    """서버 발견과 허용 목록 확인 → (LLM이 있으면) 경로 비교 → 세션 수명 실험 → 저장, 판정.

    입력: 없음 (실행 인자는 setup_args가 읽음)
    반환: 없음
    """
    args = setup_args()
    questions = ax.load_json(ax.data_path("golden.json"))["retrieval"]
    setup_search_index()
    out = run_discover()                        # TODO(1), (2)
    out["same_result"] = run_same_result(questions)
    if not args.no_llm:
        server = serving_utils.start_llm_server("ex06_llm.log")
        print("[2] 경로 비교: (A) 직접 등록")
        out["direct"] = run_path(server["base_url"], questions, agent.TOOLS, agent.execute_tool,
                                 "direct")
        print("[2] 경로 비교: (B) MCP 경유 (루프 코드 같음)")
        out["mcp"] = run_path(server["base_url"], questions, out["mcp_tools"], execute_mcp, "mcp")
        serving_utils.stop_server(server)
    mcp_utils.close_session(STATE["session"])
    print("[3] 세션 수명 실험")
    out["session_lifetime"] = session_lifetime()
    print("   ", out["session_lifetime"])
    ax.save_json(out, ax.result_path("ex06_mcp_compare.json"))
    log_summary(out)
    debug_check(out, args.no_llm)


def setup_args():
    """실행 인자 읽기: --no-llm (모델 없이 서버만 점검).

    입력: 없음
    반환: 실행 인자 (args.no_llm)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-llm", action="store_true")
    return parser.parse_args()


def setup_search_index():
    """직접 등록 경로(agent.search_docs)의 색인을 서버와 같은 방법(글자층 + OCR)으로 만들어 둠.

    입력: 없음
    반환: 없음
    - M9 실습 결과 파일(results/ex02_page_texts.json, ex03_page_index.json)이 있어도 쓰지 않음
      → 두 경로의 검색 결과가 같고, M9를 하지 않았어도 누구나 같은 결과
    """
    agent.build_search_index(False)             # False: 앞 실습 결과 파일을 쓰지 않음


def run_discover():
    """세션을 열고 도구 발견, 허용 목록 밖 호출을 해 봄 (세션은 열어 둠).

    입력: 없음
    반환: 결과 dict (discovered, mcp_tools, not_allowed_probe)
    """
    STATE["session"] = mcp_utils.open_session(SERVER_FILE)
    found = discover_tools(STATE["session"])    # TODO(1)
    print("[1] 발견한 도구:", found["names"])
    print("    루프에 연결:", len(found["mcp_tools"]), "개 (허용 목록", ALLOW, ")")
    blocked = execute_mcp("note_add", {"text": "x"})                          # TODO(2)
    print("    허용 목록 밖(note_add) →", blocked[:120])
    return {"discovered": found["discovered"], "mcp_tools": found["mcp_tools"],
            "not_allowed_probe": json.loads(blocked)}


def run_same_result(questions):
    """문항마다 search_docs를 직접 부른 결과와 MCP로 부른 결과가 같은지 셈.

    입력: questions: 문항 리스트
    반환: {"n": 문항 수, "same": 결과 글이 같은 문항 수}
    """
    same = 0
    for item in questions:
        arguments = {"query": item["q"], "k": 3}
        direct = agent.execute_tool("search_docs", arguments)
        through = execute_mcp("search_docs", arguments)   # TODO(2)
        if direct == through:
            same = same + 1
    print(f"    search_docs 결과가 직접 호출과 같은 문항: {same} / {len(questions)}")
    return {"n": len(questions), "same": same}


def log_summary(out):
    """경로 비교 결과(정답률, 문항당 시간, 문항당 도구 호출 수)를 출력.

    입력: out: 결과 dict
    반환: 없음
    """
    if "mcp" in out:                            # --no-llm이면 경로 비교 결과가 없음
        print("\n" + "=" * 72)
        for tag in ["direct", "mcp"]:
            value = out[tag]
            print(f"  {tag:7s} acc={value['accuracy']:.2f}  "
                  f"latency/q={value['latency_per_q_s']:.2f}s  calls/q={value['calls_per_q']:.2f}")
        print("=" * 72)


def debug_check(out, no_llm):
    """결과 확인 → [PASS] 출력.

    입력
      out: 결과 dict
      no_llm: True면 LLM 경로 비교 없이 서버 쪽만 확인
    반환: 없음 (기준에 맞지 않으면 assert에서 멈춤)
    """
    names = []
    for tool in out["discovered"]:
        names.append(tool["name"])
    mcp_names = []
    for tool in out["mcp_tools"]:
        mcp_names.append(tool["function"]["name"])
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert "search_docs" in names, "서버의 도구 발견 (search_docs가 있어야 함)"
    assert "calculate" in names, "서버의 도구 발견 (calculate가 있어야 함)"
    assert "read_page" in names, "서버의 도구 5개 발견 (read_page가 있어야 함)"
    assert "note_add" in names, "서버의 도구 5개 발견 (note_add가 있어야 함)"
    assert sorted(mcp_names) == sorted(ALLOW), "허용 목록의 도구만 루프에 연결"
    assert out["not_allowed_probe"]["error"]["code"] == "NOT_ALLOWED", "허용 목록 밖은 막음"
    # 결과가 다르면 서버 TODO(1)에 넘긴 함수부터 봄 (메시지가 길어 먼저 변수에 담아 둠)
    same_message = "도구 출처만 바뀌고 결과는 같아야 함 → 서버 TODO(1)에 넘긴 함수를 확인"
    same_message = same_message + " (agent.search_docs가 아닌 서버 파일의 search_docs여야 함)"
    same_message = same_message + ", ALLOW에 search_docs가 있는지도 확인"
    assert out["same_result"]["same"] == out["same_result"]["n"], same_message
    assert len(out["session_lifetime"]["session_kept"]) == 1, "같은 세션은 메모가 남음"
    assert out["session_lifetime"]["new_process_each_call"] == [], "새 세션은 빈 목록"
    if not no_llm:
        assert out["direct"]["accuracy"] >= 0.5, "직접 경로 정답률 0.5 이상"
        assert out["mcp"]["accuracy"] >= 0.5, "MCP 경로 정답률 0.5 이상"
        gap = abs(out["direct"]["accuracy"] - out["mcp"]["accuracy"])
        assert gap <= 0.2, "같은 도구라 두 경로의 정답률 차이는 0.2 이하"
    print(f"산출: {ax.result_path('ex06_mcp_compare.json')}")
    print("[PASS] ex06")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
