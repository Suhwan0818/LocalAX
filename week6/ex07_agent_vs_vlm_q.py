"""ex07 문서 분석 에이전트와 전부-VLM 비교: VLM 판독을 부를지 루프가 정함 (M10 선택 실습)

학습 목표
- MCP 서버(ex06_mcp_server_q.py)의 search_docs, read_page(VLM 판독), calculate를
  에이전트 루프에 연결
  - 실습 3에서 채운 서버 파일을 그대로 씀 (서버 TODO가 비어 있으면 서버가 멈췄다는 안내가 나옴)
  - 예산은 실습 1과 같고 시간만 60초 → 90초 (read_page의 VLM 판독 시간 몫)
- read_page 설명의 '언제 쓰지 말아야 하는지' 문장이 호출 수를 좌우하는지 관찰
- 기준선 '전부-VLM': 문항마다 검색 1위 쪽 그림을 무조건 VLM으로 판독
- doc_qa 20문항(text_table, scan_table, chart)에서 VLM 호출 수, 토큰, 정답률을 비교
- 덱 상세본의 장: 'MCP 운영의 주의 두 가지', '클라이언트 발견 · 호출 코드'

TODO (q에서 비우는 함수 2개, 서버 파일, 루프, 기준선, 저장, 판정은 제공)
- TODO(1) execute_doc_tool: 허용 목록 밖이면 NOT_ALLOWED, 안이면 MCP 호출, read_page의 VLM 토큰을 모음
- TODO(2) summarize: 문항 행들로 kind별 정답률과 VLM 호출 수, 전체 정답률, 토큰, 문항당 시간을 냄
- --self-test는 TODO(1), (2)를 작은 예로 확인 (VLM을 부르지 않음, GPU 불필요)

- 기호
  VLM: 이미지를 읽는 언어 모델 (이 실습은 LLM 서버 하나가 글과 그림을 모두 처리)
  전부-VLM(all-VLM): 문항마다 쪽 그림을 VLM으로 판독하는 기준선
  에이전트(agent): 검색 결과를 보고 read_page를 부를지 스스로 정하는 루프
  MCP: 모델이 쓸 도구를 서버가 알려 주고 불러 주는 통신 규약 (Model Context Protocol)
  read_page: 한 쪽을 자세히 읽는 도구, 질문을 주면 VLM 판독 (비싼 도구)
  ALLOW: 루프에 연결할 도구 이름의 허용 목록
  NOT_ALLOWED: 허용 목록 밖의 도구를 부름
  doc_qa: data/golden.json의 문서 판독 문항 (질문 q, 정답 a, 종류 kind, 20문항)
  N_PAGES: 보고서 쪽 수 (data/report.pdf에서 셈, 20)
  text_table: 글자층에 표가 있는 쪽
  scan_table: 스캔한 표 (글자층 없음)
  chart: 차트 그림
  vlm_calls: VLM 판독 횟수 (에이전트는 read_page를 부른 횟수)
  vlm_prompt_tokens: read_page의 VLM 판독 한 번에 들어간 입력 토큰
  tokens: 루프 토큰 + VLM 판독 입력 토큰
  acc: 정답률 (답 안에 정답 문자열이 든 문항의 비율)
  latency_per_q_s: 문항당 걸린 시간 (초)
실행: pyc ex07_agent_vs_vlm_q.py --self-test   (GPU 불필요)
      pyc ex07_agent_vs_vlm_q.py               (llama-server를 켜고 기준선과 에이전트, 포트 9580)
산출: results/ex07_agent_vs_vlm.json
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
N_PAGES = mm.n_pages()                  # 보고서 쪽 수
ALLOW = ["search_docs", "read_page", "calculate"]
SYSTEM = (f"You are a document analyst for a {N_PAGES}-page report. "
          "Tools: search_docs finds pages; "
          "read_page reads a page image closely (expensive - use only when the search text "
          "does not show the value, e.g. scanned tables or charts); calculate does arithmetic. "
          "Answer with the value in one short sentence.")
# 지금 세션, 이번 문항의 read_page VLM 입력 토큰 합, 쪽 검색 색인
STATE = {"session": None, "vlm_tokens": 0, "index": None}
KINDS = ["chart", "scan_table", "text_table"]


def execute_doc_tool(name, arguments):
    """루프가 부르는 도구 실행 함수: MCP 서버의 도구를 호출하고 read_page의 VLM 토큰을 모음.

    입력
      name: 도구 이름 (모델이 고른 것)
      arguments: 인자 dict
    반환: 결과 글 (봉투 JSON 글)
    - read_page가 VLM으로 판독했으면 결과의 vlm_prompt_tokens를 STATE["vlm_tokens"]에 더함
    """
    # TODO(1): 허용 목록 검사 → MCP 호출 → read_page 결과에 vlm_prompt_tokens가 있으면 더함
    #   힌트: 쓰는 도구와 값
    #         agent.error_envelope(code, message, retryable, hint) = 오류 봉투(JSON 글)
    #         mcp_utils.call_tool(세션, 도구 이름, 인자 dict) = 서버의 도구를 부른 결과 글
    #         STATE["session"] = 지금 열려 있는 MCP 세션
    #         STATE["vlm_tokens"] = read_page의 VLM 판독에 들어간 입력 토큰의 합
    #   힌트: read_page가 VLM으로 판독했을 때의 결과 봉투
    #         {"ok": true, "result": {"page": …, "via": "vlm", "text": …, "vlm_prompt_tokens": …}}
    #         글자층으로 읽은 결과("via": "text_layer")에는 vlm_prompt_tokens 키가 없음
    #   힌트: ① 허용 목록 검사 — 도구 이름(name)이 ALLOW에 없으면 agent.error_envelope로 만든 봉투를 return
    #            code는 "NOT_ALLOWED" (글자 그대로)
    #            message는 f"허용 목록 밖: {name}" (글자 그대로)
    #            retryable은 False
    #            hint는 f"사용 가능: {ALLOW}" (글자 그대로)
    #   힌트: ② MCP 호출 — mcp_utils.call_tool에 지금 세션, 도구 이름, 인자를 넘겨 결과 글을 받음
    #   힌트: ③ VLM 토큰 모으기 — 도구가 read_page이고 결과 글이 "{"로 시작할 때만 아래를 함
    #            결과 글을 json.loads로 dict(봉투)로 바꿈
    #            봉투의 ok가 참이고 result 안에 vlm_prompt_tokens 키가 있으면 그 값을 STATE["vlm_tokens"]에 더함
    #   힌트: ④ 결과 글을 고치지 않고 그대로 return
    #   힌트: "{"로 시작하는 글만 봉투(JSON 글) → 그때만 json.loads로 읽음
    #         오류 봉투에는 result 키가 없음 → ok가 참인지 먼저 확인
    #   힌트: --self-test에서 note_add는 NOT_ALLOWED, 5쪽은 text_layer, VLM 토큰 0이 나옴
    if name not in ALLOW:
        return agent.error_envelope("NOT_ALLOWED", f"허용 목록 밖: {name}", False,
                                    f"사용 가능: {ALLOW}")
    result = mcp_utils.call_tool(STATE["session"], name, arguments)
    if name == "read_page" and result.startswith("{"):   # JSON 봉투일 때만 읽음
        envelope = json.loads(result)
        # 오류 봉투에는 result가 없으니 ok부터 확인
        if envelope["ok"] and "vlm_prompt_tokens" in envelope["result"]:
            STATE["vlm_tokens"] = STATE["vlm_tokens"] + envelope["result"]["vlm_prompt_tokens"]
    return result


def summarize(rows):
    """문항 행들을 kind별, 전체로 요약.

    입력: rows: 문항 행 리스트 (kind, hit, vlm_calls, tokens, latency_s 키)
    반환: {"accuracy", "vlm_calls", "tokens", "latency_per_q_s", "by_kind", "rows"}
      by_kind: {kind: {"n": 문항 수, "acc": 정답률, "vlm_calls": VLM 호출 수}}
    """
    # TODO(2): kind마다 문항 수, 정답 수, VLM 호출 수를 세고, 전체 합계와 평균을 냄
    #   힌트: rows = 문항 행 dict의 리스트
    #         예) {"kind": "chart", "hit": True, "vlm_calls": 1, "tokens": 900, "latency_s": 2.0}
    #         row["hit"] = 맞혔는지 (True, False)
    #         row["vlm_calls"] = 그 문항의 VLM 판독 횟수
    #         row["tokens"] = 그 문항에 쓴 토큰
    #         row["latency_s"] = 그 문항에 걸린 시간 (초)
    #         KINDS = kind 이름 리스트 (chart, scan_table, text_table)
    #   힌트: ① kind별 집계 — kind → 집계 dict를 담을 빈 dict를 만듦
    #            바깥은 KINDS의 kind를 하나씩, 안쪽은 rows의 행을 하나씩 돎
    #            kind마다 문항 수, 정답 수, VLM 호출 수를 0에서 셈
    #            rows의 행 가운데 그 kind의 행일 때만 아래를 함
    #              문항 수에 1을 더함
    #              맞힌 행이면 정답 수에 1을 더함
    #              VLM 호출 수에 그 행의 vlm_calls를 더함
    #            rows를 다 돈 뒤 문항 수가 0보다 크면 그 kind 자리에 아래 키의 dict를 넣음 (키는 글자 그대로)
    #              "n"은 문항 수
    #              "acc"는 정답 수 ÷ 문항 수 (소수 둘째 자리까지)
    #              "vlm_calls"는 VLM 호출 수
    #   힌트: ② 전체 합계 — rows의 행을 하나씩 돌며 정답 수, VLM 호출 수, 토큰, 시간(0.0에서 시작)을 모두 더함
    #   힌트: ③ 평균과 반환 — 문항 수는 rows의 길이, 키가 아래와 같은 dict를 return (키는 글자 그대로)
    #            "accuracy"는 정답 수 ÷ 문항 수 (소수 둘째 자리까지)
    #            "vlm_calls"는 VLM 호출 수 합
    #            "tokens"는 토큰 합
    #            "latency_per_q_s"는 시간 합 ÷ 문항 수 (소수 둘째 자리까지)
    #            "by_kind"는 ①에서 만든 dict
    #            "rows"는 rows
    #   힌트: 그 kind의 문항이 없으면 0으로 나누게 되므로 by_kind에 넣지 않음
    #   힌트: --self-test에서 정답률 0.75, VLM 3회, 토큰 3,600, 문항당 1.75초가 나옴
    #         by_kind의 chart는 n 2, acc 0.5 (정답 1 ÷ 2), vlm_calls 1로 나옴
    # ① kind별 집계
    by_kind = {}
    for kind in KINDS:
        n = 0
        hits = 0
        vlm_calls = 0
        for row in rows:
            if row["kind"] == kind:
                n = n + 1
                if row["hit"]:
                    hits = hits + 1
                vlm_calls = vlm_calls + row["vlm_calls"]
        if n > 0:   # 문항이 없는 kind는 0으로 나누게 되므로 뺌
            by_kind[kind] = {"n": n, "acc": round(hits / n, 2), "vlm_calls": vlm_calls}

    # ② 전체 합계
    hits = 0
    vlm_calls = 0
    tokens = 0
    latency = 0.0
    for row in rows:
        if row["hit"]:
            hits = hits + 1
        vlm_calls = vlm_calls + row["vlm_calls"]
        tokens = tokens + row["tokens"]
        latency = latency + row["latency_s"]

    # ③ 평균
    n = len(rows)
    return {"accuracy": round(hits / n, 2), "vlm_calls": vlm_calls, "tokens": tokens,
            "latency_per_q_s": round(latency / n, 2), "by_kind": by_kind, "rows": rows}


def run_all_vlm(base_url, questions):
    """기준선 전부-VLM: 문항마다 검색 1위 쪽 그림을 VLM으로 판독.

    입력
      base_url: LLM 서버 주소
      questions: doc_qa 문항 리스트
    반환: summarize의 반환값
    """
    rows = []
    for item in questions:
        start = time.perf_counter()             # perf_counter: 짧은 시간을 재는 시계
        top = mm.search_pages(STATE["index"], item["q"], 1)[0]   # 검색 1위 쪽
        image = mm.render_page(top["page"], 1024)
        messages = mm.image_message(image, item["q"] + " Answer briefly.")
        reply = serving_utils.chat(base_url, messages, 24)
        row = {"q": item["q"], "kind": item["kind"], "answer": reply["text"],
               "hit": mm.hit(reply["text"], item["a"]), "vlm_calls": 1,
               "tokens": reply["prompt_tokens"] + reply["completion_tokens"],
               "latency_s": round(time.perf_counter() - start, 2)}
        rows.append(row)
        log_row("all-VLM", row, f"p{top['page']}")
    return summarize(rows)                      # TODO(2)


def run_agent_path(base_url, questions, tools):
    """에이전트: 문항마다 루프를 돌려 read_page를 부를지 모델이 정함.

    입력
      base_url: LLM 서버 주소
      questions: doc_qa 문항 리스트
      tools: 허용 목록의 도구 스키마 리스트
    반환: summarize의 반환값
    """
    rows = []
    for item in questions:
        STATE["vlm_tokens"] = 0                 # 문항마다 VLM 토큰을 새로 셈
        start = time.perf_counter()
        budget = agent.make_budget(6, 8000, 0.01, 90)   # 시간만 60초 → 90초
        record = agent.run_agent(base_url, item["q"], tools, execute_doc_tool, budget, True, 30,
                                 agent.N_CTX, None, SYSTEM, False, "agent")
        vlm_calls = 0
        for name in record["tools"]:
            if name == "read_page":
                vlm_calls = vlm_calls + 1
        row = {"q": item["q"], "kind": item["kind"], "answer": record["answer"],
               "hit": mm.hit(record["answer"], item["a"]), "vlm_calls": vlm_calls,
               "tokens": record["tokens"] + STATE["vlm_tokens"],
               "latency_s": round(time.perf_counter() - start, 2)}
        rows.append(row)
        log_row("agent", row, f"tools={record['tools']}")
    return summarize(rows)                      # TODO(2)


def log_row(tag, row, note):
    """문항 한 줄 출력: 맞으면 O, 틀리면 X.

    입력
      tag: 경로 이름
      row: 문항 행
      note: 덧붙일 글
    반환: 없음
    """
    mark = "X"
    if row["hit"]:
        mark = "O"
    # {:44s} = 44칸 글자, !r = 따옴표를 붙여 그대로 표시
    print(f"  [{tag}] [{mark}] {row['q'][:44]:44s} -> {row['answer'][:24]!r} {note}")


# ---------- --self-test: 작은 예와 대조 (GPU 없이) ----------
def self_test():
    """TODO(1)은 MCP 서버와 VLM 없이 되는 호출로, TODO(2)는 작은 행 4개로 확인.

    입력: 없음
    반환: 없음 (값이 다르면 assert에서 멈춤)
    """
    STATE["session"] = mcp_utils.open_session(SERVER_FILE)
    STATE["vlm_tokens"] = 0
    blocked = json.loads(execute_doc_tool("note_add", {"text": "x"}))            # TODO(1)
    text_page_output = execute_doc_tool("read_page", {"page": 5})                # 글자층, VLM 없음
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    # 함수가 return 없이 끝나면 None을 돌려줌 → None은 json.loads로 읽을 수 없어 먼저 확인
    assert text_page_output is not None, "TODO(1)이 결과 글을 return하지 않음 (④의 return 확인)"
    text_page = json.loads(text_page_output)
    bad_page = json.loads(execute_doc_tool("read_page", {"page": N_PAGES + 1}))
    found = json.loads(execute_doc_tool("search_docs", {"query": "battery warranty", "k": 1}))
    mcp_utils.close_session(STATE["session"])
    # 봉투의 키부터 확인 (키가 없으면 아래 print가 KeyError로 멈춰 까닭이 보이지 않음)
    assert "error" in blocked, "note_add는 허용 목록 밖 → NOT_ALLOWED 오류 봉투를 return해야 함 (TODO(1) ①)"
    message = "read_page 5쪽은 성공 봉투여야 함 → ①이 허용 목록 안의 도구까지 막는지, ALLOW에 read_page가 있는지 확인"
    assert "result" in text_page, message
    print("[self-test] TODO(1)", blocked["error"]["code"], text_page["result"]["via"],
          bad_page["error"]["code"], found["result"][0][:40], STATE["vlm_tokens"])
    assert blocked["error"]["code"] == "NOT_ALLOWED", "허용 목록 밖은 막음"
    assert text_page["result"]["via"] == "text_layer", "글자층이 있는 5쪽은 글로 읽음"
    assert bad_page["error"]["code"] == "INVALID_ARGUMENT", "page는 1~N_PAGES"
    assert found["result"][0].startswith("p5:"), "배터리 보증은 5쪽"
    assert STATE["vlm_tokens"] == 0, "VLM을 부르지 않았으면 0"
    rows = [{"kind": "chart", "hit": True, "vlm_calls": 1, "tokens": 900, "latency_s": 2.0},
            {"kind": "chart", "hit": False, "vlm_calls": 0, "tokens": 500, "latency_s": 1.0},
            {"kind": "text_table", "hit": True, "vlm_calls": 0, "tokens": 400, "latency_s": 0.5},
            {"kind": "scan_table", "hit": True, "vlm_calls": 2, "tokens": 1800, "latency_s": 3.5}]
    summary = summarize(rows)                   # TODO(2)
    print("[self-test] TODO(2)", summary["accuracy"], summary["vlm_calls"], summary["tokens"],
          summary["latency_per_q_s"], summary["by_kind"])
    assert summary["accuracy"] == 0.75, "정답 3 ÷ 4"
    assert summary["vlm_calls"] == 3, "VLM 3회, 토큰 합 3,600 (VLM 호출이 3회여야 함)"
    assert summary["tokens"] == 3600, "VLM 3회, 토큰 합 3,600 (토큰 합이 3,600이어야 함)"
    assert summary["latency_per_q_s"] == 1.75, "시간 (2 + 1 + 0.5 + 3.5) ÷ 4"
    assert summary["by_kind"]["chart"] == {"n": 2, "acc": 0.5, "vlm_calls": 1}, "chart 2문항"
    print("[PASS] ex07 self-test")


# ---------- wrapper 이름표 ----------
# 실제 동작
#   setup_: 준비
#   run_: 실행
#   save_: 저장
# 디버깅, 로그
#   debug_: 검증
#   log_: 화면 출력
def main():
    """실행 인자에 따라 self-test 또는 기준선과 에이전트 비교.

    입력: 없음 (실행 인자는 setup_args가 읽음)
    반환: 없음
    """
    args = setup_args()
    STATE["index"] = agent.build_search_index(False)   # 서버와 같은 색인 (글자층 + OCR)
    self_test()                                 # 서버를 켜기 전에 TODO(1), (2)부터 확인
    if args.self_test:
        return
    questions = ax.load_json(ax.data_path("golden.json"))["doc_qa"]
    server = serving_utils.start_llm_server("ex07_llm.log")
    print("[1] 기준선: 전부-VLM")
    base = run_all_vlm(server["base_url"], questions)
    print("[2] 에이전트: search_docs, read_page, calculate (MCP 경유, 실습 1의 예산)")
    tools = setup_tools()
    result = run_agent_path(server["base_url"], questions, tools)
    mcp_utils.close_session(STATE["session"])
    serving_utils.stop_server(server)
    ax.save_json({"all_vlm": base, "agent": result}, ax.result_path("ex07_agent_vs_vlm.json"))
    log_summary(base, result)
    debug_check(base, result, len(questions))


def setup_args():
    """실행 인자 읽기: --self-test (VLM 없이 TODO 확인).

    입력: 없음
    반환: 실행 인자 (args.self_test)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def setup_tools():
    """MCP 세션을 열고 허용 목록의 도구만 tools 형식으로 받음 (세션은 열어 둠).

    입력: 없음
    반환: 도구 스키마 리스트
    """
    STATE["session"] = mcp_utils.open_session(SERVER_FILE)
    listed = mcp_utils.list_tools(STATE["session"])
    return mcp_utils.to_openai_tools(listed, ALLOW)


def log_summary(base, result):
    """두 경로의 정답률, VLM 호출 수, 토큰, 문항당 시간, kind별 '정답률/VLM 호출'을 출력.

    입력
      base: 전부-VLM 요약
      result: 에이전트 요약
    반환: 없음
    """
    print("\n" + "=" * 72)
    summaries = [{"name": "all-VLM", "value": base}, {"name": "agent", "value": result}]
    for item in summaries:
        value = item["value"]
        parts = []
        # by_kind의 키(kind)를 하나씩 꺼냄, value["by_kind"][kind] = 그 kind의 집계 dict
        for kind in value["by_kind"]:           # kind:정답률/VLM 호출 수
            one = value["by_kind"][kind]
            parts.append(f"{kind}:{one['acc']:.2f}/{one['vlm_calls']}")
        print(f"  {item['name']:8s} acc={value['accuracy']:.2f}  "
              f"VLM calls={value['vlm_calls']:2d}  tokens={value['tokens']:6d}  "
              f"latency/q={value['latency_per_q_s']:.1f}s  " + " ".join(parts))
    print("=" * 72)


def debug_check(base, result, n):
    """결과 확인 → [PASS] 출력.

    입력
      base: 전부-VLM 요약
      result: 에이전트 요약
      n: 문항 수
    반환: 없음 (기준에 맞지 않으면 assert에서 멈춤)
    """
    assert base["vlm_calls"] == n, "기준선은 문항마다 VLM 1회"
    assert len(result["rows"]) == n, "에이전트도 모든 문항을 실행"
    assert result["vlm_calls"] < base["vlm_calls"], "에이전트는 VLM을 기준선보다 덜 부름"
    assert result["by_kind"]["text_table"]["acc"] >= 0.6, "text_table은 검색 글로 대부분 맞힘"
    print(f"산출: {ax.result_path('ex07_agent_vs_vlm.json')}")
    print("[PASS] ex07")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
