"""ex06 MCP 서버: 보고서 검색 도구를 MCP(stdio) 도구로 내놓음 (M10 실습 3)

학습 목표
- 실습 1과 같은 검색 도구 search_docs를 이 파일의 search_docs 함수로 MCP 도구에 등록 (함수, 설명, 인자 스키마)
- 등록한 도구가 tools/list로 클라이언트에 보이고, tools/call로 불리는 것을 클라이언트 실행으로 확인
- 덱 상세본의 장: 'FastMCP 서버 코드: 데코레이터로 발표', '전송 방식의 함정 · 설정 예'
  - FastMCP의 @mcp.tool(데코레이터) 대신 mcp_utils.add_tool(서버, 함수, 설명, 인자 스키마)로 등록

TODO (q에서 비우는 함수 1개, 나머지 도구 4개와 서버 실행은 제공)
- TODO(1) register_search_docs: search_docs를 MCP 도구로 등록
- 이 파일은 따로 띄우지 않음, 클라이언트(ex06_mcp_client, ex07_agent_vs_vlm)가 하위 프로세스로 띄움
  - ex06_mcp_client_q.py는 이 파일(ex06_mcp_server_q.py)을 띄움
  - TODO가 비어 있으면 서버가 도구 목록을 내놓기 전에 멈추고, 클라이언트가 그 오류 줄을 찍음

- 서버 이름: week6-rag
- 도구 5개
  search_docs(query, k=3)      보고서 쪽 검색, 쪽마다 글 300자까지 (실습 1과 같은 도구, TODO(1))
  calculate(expression)        사칙연산 (실습 1과 같은 도구)
  read_page(page, question="") 한 쪽을 자세히 읽음
                               글자층이 충분하고 질문이 없으면 글, 아니면 VLM 판독 (ex07용)
  note_add(text)               메모 하나 저장 (세션 수명 실험용)
  note_list()                  저장한 메모 목록 (세션 수명 실험용)
- stdio 서버의 표준 출력은 MCP 통신 전용 → 이 파일에서 print()를 쓰면 통신이 깨짐, 로그는 mcp_utils.log()
- read_page의 VLM 판독은 서버에서 모델을 올리지 않고, 클라이언트가 켜 둔 LLM 서버(포트 9580)에 요청

- 기호
  MCP: 모델이 쓸 도구를 서버가 알려 주고 불러 주는 통신 규약 (Model Context Protocol)
  stdio: 표준 입출력 (프로그램끼리 글을 주고받는 통로)
  stdout, stderr: 표준 출력, 표준 오류 출력
  세션: 클라이언트와 서버가 연결돼 있는 동안 (stdio에서는 서버 프로세스 하나의 수명)
  tools/list, tools/call: 도구 목록을 묻는 MCP 메시지, 도구를 부르는 MCP 메시지
  인자 스키마(inputSchema): 도구가 받는 인자의 이름, 자료형, 범위를 적은 JSON 스키마
  N_PAGES: 보고서 쪽 수 (data/report.pdf에서 셈)
  VLM: 이미지를 읽는 언어 모델
  글자층: PDF 안에 글자로 들어 있는 글 (스캔한 쪽이나 그림에는 없음)
실행: 클라이언트가 띄움 (pyc ex06_mcp_client_q.py --no-llm)
      pyc ex06_mcp_server_q.py           (혼자 띄우면 입력을 기다림, Ctrl+C로 끔)
산출: 없음
"""

import agent_common as agent
import mcp_utils
import mm_common as mm
import serving_utils

NOTES = []              # 메모: 서버 프로세스(= 세션)가 살아 있는 동안만 남음
STATE = {"index_ready": False}   # 검색 색인을 만들었는지 (처음 한 번만 만듦)
N_PAGES = mm.n_pages()           # 보고서 쪽 수 (read_page의 page 범위)
READ_PAGE_DESCRIPTION = (f"Read one page (1-{N_PAGES}) of the report closely. "
                         "Use it only when search_docs text does not contain the needed value "
                         "(scanned tables, charts). "
                         "Do not use it when the search result already shows the answer. "
                         "Returns the page text, "
                         "or a vision-model reading of the page image for the question.")
READ_PAGE_SCHEMA = {"type": "object",
                    "properties": {"page": {"type": "integer", "minimum": 1,
                                            "maximum": N_PAGES},
                                   "question": {"type": "string"}},
                    "required": ["page"]}
NOTE_ADD_SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}},
                   "required": ["text"]}
NOTE_LIST_SCHEMA = {"type": "object", "properties": {}}


def register_search_docs(server):
    """이 파일의 search_docs 함수를 MCP 도구로 등록.

    입력: server: mcp_utils.make_server가 돌려준 서버 객체
    반환: 없음
    - 도구 이름 = 함수 이름 (search_docs)
    - 설명과 인자 스키마는 실습 1의 도구와 같은 것 (agent.SEARCH_DOCS_DESCRIPTION, agent.TOOLS[0])
    """
    # TODO(1): 함수, 설명, 인자 스키마를 mcp_utils.add_tool에 넘겨 search_docs를 등록
    #   힌트: 쓰는 도구와 값
    #         mcp_utils.add_tool(서버, 함수, 설명, 인자 스키마) = 함수 하나를 MCP 도구로 등록
    #         agent.SEARCH_DOCS_DESCRIPTION = 실습 1의 search_docs 설명
    #         agent.TOOLS[0] = 실습 1의 search_docs 도구 명세
    #         agent.TOOLS[0]["function"]["parameters"] = 그 명세 안의 인자 스키마
    #   힌트: ① 실습 1의 search_docs 명세에서 인자 스키마를 꺼내 둠
    #         ② mcp_utils.add_tool에 서버, 이 파일의 search_docs 함수, 설명, 그 인자 스키마를 차례로 넘겨 부름
    #            설명 자리는 agent.SEARCH_DOCS_DESCRIPTION
    #            다 채운 뒤 아래 raise 줄을 지움 (return이 없어 남기면 다 채워도 TODO(1) 오류로 멈춤)
    #   힌트: 이 서버 파일 아래쪽에 정의한 search_docs를 넘김 (agent.search_docs가 아님)
    #         이 파일의 search_docs는 색인을 글자층 + OCR로 먼저 만든 뒤 agent.search_docs를 부름
    #         agent.search_docs를 바로 넘기면 서버가 M9 결과 파일(results/ex03_page_index.json)의 색인을 써서
    #         클라이언트의 '직접 호출과 같은 문항'이 20 / 20보다 적게 나올 수 있음
    #         아래 calculate 줄에서는 함수를 괄호 없이 넘기는 꼴만 따름 (search_docs()가 아닌 search_docs)
    #         이 파일에서 print()는 쓰지 않음 → stdio 서버의 표준 출력은 MCP 통신 전용
    #   힌트: pyc ex06_mcp_client_q.py --no-llm에서 발견한 도구 5개, 루프에 연결 2개가 나옴
    #         비어 있으면 클라이언트가 '서버 파일이 시작하다 멈춤'과 이 TODO의 오류 줄을 찍음
    schema = agent.TOOLS[0]["function"]["parameters"]
    # 이 파일의 search_docs를 괄호 없이 넘김 (agent.search_docs 아님)
    mcp_utils.add_tool(server, search_docs, agent.SEARCH_DOCS_DESCRIPTION, schema)


def search_docs(query, k=3):
    """도구: 보고서에서 질문과 관련 있는 쪽을 찾음 (색인을 먼저 만든 뒤 agent.search_docs를 부름, 클라이언트 직접 경로와 같은 결과).

    입력
      query: 검색어 (2자 이상 문자열)
      k: 돌려줄 쪽 수 (1~5 정수)
    반환: 봉투(JSON 글), 실패하면 INVALID_ARGUMENT 또는 NOT_FOUND
    - 처음 부를 때 색인을 글자층 + OCR로 만듦
      (M9 실습 결과 파일이 있어도 쓰지 않음 → 누구나 같은 검색 결과)
    """
    if not STATE["index_ready"]:
        agent.build_search_index(False)         # False: 앞 실습 결과 파일을 쓰지 않음
        STATE["index_ready"] = True
        mcp_utils.log("[server] 검색 색인을 만듦")
    return agent.search_docs(query, k)


def read_page(page, question=""):
    """도구: 보고서 한 쪽을 자세히 읽음.

    입력
      page: 쪽 번호 (1~N_PAGES 정수)
      question: 그 쪽에서 알고 싶은 것 (없으면 "")
    반환: 봉투(JSON 글)
      글자층이 20단어 이상이고 질문이 없으면 result = {"page", "via": "text_layer", "text"}
      아니면 VLM 판독 result = {"page", "via": "vlm", "text", "vlm_prompt_tokens"}
      page가 1~N_PAGES 정수가 아니면 INVALID_ARGUMENT
    """
    if not isinstance(page, int) or page < 1 or page > N_PAGES:   # 사전조건은 코드가 검사
        return agent.error_envelope("INVALID_ARGUMENT", f"page는 1~{N_PAGES} (받은 값: {page})")
    text = mm.text_layer(page)
    if len(text.split()) >= 20 and question == "":
        return agent.ok_envelope({"page": page, "via": "text_layer", "text": text[:1200]})
    if question == "":
        question = "Transcribe the key numbers and labels on this page."
    image = mm.render_page(page, 1024)          # 긴 변 1024 픽셀 그림
    messages = mm.image_message(image, question + " Answer briefly.")
    reply = serving_utils.chat(serving_utils.default_base_url(), messages, 48)
    return agent.ok_envelope({"page": page, "via": "vlm", "text": reply["text"],
                              "vlm_prompt_tokens": reply["prompt_tokens"]})


def note_add(text):
    """도구: 메모 하나를 저장.

    입력: text: 메모 글
    반환: 봉투(JSON 글), result = 저장한 메모 수
    """
    NOTES.append(text)
    return agent.ok_envelope(len(NOTES))


def note_list():
    """도구: 이 세션에 저장한 메모 목록.

    입력: 없음
    반환: 봉투(JSON 글), result = 메모 리스트
    """
    notes = []
    for note in NOTES:
        notes.append(note)
    return agent.ok_envelope(notes)


# 서버를 만들고 도구 5개를 등록 (도구 이름 = 함수 이름)
server = mcp_utils.make_server("week6-rag")
register_search_docs(server)                    # TODO(1)
mcp_utils.add_tool(server, agent.calculate, agent.CALCULATE_DESCRIPTION,
                   agent.TOOLS[1]["function"]["parameters"])
mcp_utils.add_tool(server, read_page, READ_PAGE_DESCRIPTION, READ_PAGE_SCHEMA)
mcp_utils.add_tool(server, note_add, "Save a short note in this session. "
                   "Notes live only as long as the server process (session).", NOTE_ADD_SCHEMA)
mcp_utils.add_tool(server, note_list, "List notes saved in this session.", NOTE_LIST_SCHEMA)

if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 서버를 돌림
    mcp_utils.run_server(server)
