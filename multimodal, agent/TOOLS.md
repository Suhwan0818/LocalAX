# TOOLS.md: M10 실습 도구 계약

- 대상
  - 실습 1(ex04_agent_loop)과 실습 2(ex05_budget_ablation)의 직접 등록 도구 2개
  - 실습 3(ex06_mcp_client)과 선택 실습(ex07_agent_vs_vlm)이 쓰는 MCP 서버 도구 5개
- 설명(description)에만 적으면 부탁이고, 코드가 검사해야 계약
- 도구 결과는 모두 봉투(JSON 글)
  - 성공: `{"ok": true, "result": …}`
  - 실패: `{"ok": false, "error": {"code": …, "message": …, "retryable": …, "hint": …}}`
- 덱 상세본의 장: '도구 계약서(Tool Contract)의 6개 조항', '구조화 오류 반환: 오류 봉투'

## 1. search_docs(query, k=3)

- 코드: `agent_common.search_docs`, MCP 서버에서는 `ex06_mcp_server_q.py`(정답은 `_sol.py`)의 `search_docs`(같은 함수를 부름)

| 조항 | 내용 | 코드가 검사하나 |
|---|---|---|
| 책임 | 보고서(data/report.pdf 20쪽)에서 관련 쪽 찾기, 계산과 쓰기는 하지 않음 | 설계로 지킴 |
| 사전조건 | query는 2자 이상 문자열<br>k는 1~5 정수 (주지 않으면 3) | ✅ 어기면 INVALID_ARGUMENT |
| 사후조건 | result = `["p<쪽>: <그 쪽의 글 300자까지>", …]`, k줄 이하, 점수 0인 쪽은 뺌<br>truncated: 300자에서 자른 쪽이 있으면 true<br>n_total: 돌려준 쪽 수 | ✅ 300자에서 자름 |
| 부작용 | 없음 (읽기만)<br>처음 부를 때 검색 색인을 한 번 만듦 | 없음 |
| 실패 | INVALID_ARGUMENT (retryable false)<br>NOT_FOUND (retryable false, 다른 키워드로 검색) | ✅ 오류 봉투 |
| 버전 | v1<br>색인은 글자층 + OCR로 만듦 (M9 실습 결과 파일은 쓰지 않음) | 없음 |

- 오류 봉투 예 (k=20)

```json
{"ok": false, "error": {"code": "INVALID_ARGUMENT", "message": "k는 1~5 정수 (받은 값: 20)",
 "retryable": false, "hint": "k를 5 이하로 고쳐 다시 호출"}}
```

## 2. calculate(expression)

- 코드: `agent_common.calculate` (MCP 서버도 같은 함수를 등록)

| 조항 | 내용 | 코드가 검사하나 |
|---|---|---|
| 책임 | 사칙연산만, 사실 조회는 하지 않음 | 설계로 지킴 |
| 사전조건 | 숫자와 `+ - * / ( )`만 | ✅ 식을 마디로 나눠 허용한 연산만 계산 (글을 코드로 실행하지 않음) |
| 사후조건 | result = 계산 값 (소수 여섯째 자리까지 반올림) | ✅ |
| 부작용 | 없음 | 없음 |
| 실패 | INVALID_ARGUMENT (0으로 나눔, 계산할 수 없는 식), retryable false | ✅ 오류 봉투 |
| 버전 | v1 | 없음 |

## 3. 도구 실행 함수의 오류

- 모델이 부른 이름과 인자를 도구에 넘기기 전에 검사 (`agent_common.execute_tool`, ex04의 `execute_tool`)

| 코드 | 언제 | retryable |
|---|---|---|
| UNKNOWN_TOOL | 없는 도구 이름 | false |
| INVALID_ARGUMENT | 인자가 dict가 아님<br>필수 인자가 없음 (search_docs의 query, calculate의 expression)<br>모르는 인자 이름<br>k가 1~5 정수가 아님 | false |
| INTERNAL | 도구 안에서 예상하지 못한 오류 (`agent_common.execute_tool`만) | true |
| NOT_ALLOWED | 허용 목록 밖의 도구 (ex06, ex07의 클라이언트 실행 함수) | false |
| UNAVAILABLE | 도구를 잠시 쓸 수 없음 (ex05의 unavailable 시나리오가 일부러 돌려줌) | true |

## 4. MCP 서버 도구 (ex06_mcp_server_q.py)

- 서버 이름: week6-rag
- 서버 파일도 q와 sol 짝
  - `ex06_mcp_server_q.py`의 TODO(1) register_search_docs에서 search_docs를 도구로 등록 (나머지 4개는 제공)
  - `ex06_mcp_client_q.py`, `ex07_agent_vs_vlm_q.py`는 `ex06_mcp_server_q.py`를 띄움 (sol은 `_sol.py`끼리)
  - 서버 TODO가 비어 있으면 서버가 도구 목록을 내놓기 전에 멈추고, 클라이언트가 `서버 파일 … 시작하다 멈춤`과 오류 줄을 찍음
- 전송 방식
  - stdio (기본): 클라이언트가 서버 파일을 하위 프로세스로 띄움
  - HTTP (선택): `pyc ex06_mcp_server_q.py --http` → `http://127.0.0.1:9590/mcp`
- inputSchema는 함수의 타입 표시가 아니라 등록할 때 넘긴 스키마 dict, description은 등록할 때 넘긴 설명

| 도구 | 사전조건 | 사후조건 | 부작용 | 실패 |
|---|---|---|---|---|
| search_docs(query, k=3) | 1절과 같음 | 1절과 같음 (직접 호출과 결과 글이 같음) | 없음 | 1절과 같음 |
| calculate(expression) | 2절과 같음 | 2절과 같음 | 없음 | 2절과 같음 |
| read_page(page, question="") | page는 1~20 정수 (보고서 쪽 수) | 글자층이 20단어 이상이고 question이 없으면<br>`{"page", "via": "text_layer", "text"}` (1,200자까지)<br>아니면 VLM 판독<br>`{"page", "via": "vlm", "text", "vlm_prompt_tokens"}` | VLM 1회 호출 (GPU 시간, 포트 9580의 LLM 서버가 켜져 있어야 함) | INVALID_ARGUMENT |
| note_add(text) | 없음 | result = 저장한 메모 수 | 서버 프로세스 메모리에 저장 | 없음 |
| note_list() | 없음 | result = 이 세션의 메모 리스트 | 없음 | 없음 |

- read_page는 비싼 도구라 설명에 '언제 쓰지 말 것'을 적음
  - 검색 결과 글에 값이 이미 있으면 쓰지 않음
  - 스캔한 표, 차트처럼 검색 글에 값이 없을 때만 씀
- note_add, note_list의 메모는 세션(= 서버 프로세스)이 살아 있는 동안만 남음
  - 세션을 닫고 새로 열면 빈 목록

## 5. 신뢰 경계

- 서버는 클라이언트를 실행한 사용자 권한으로 하위 프로세스가 됨
  - 실행 명령과 환경 변수가 곧 권한 범위
  - 이 서버에는 파일 쓰기, 네트워크 도구가 없음
- 도구 결과(문서 글, VLM 판독)는 믿지 않는 데이터
  - 루프에 되돌려 넣기 전에 길이 상한을 둠 (search_docs 쪽마다 300자, read_page 1,200자)
  - 지시문처럼 보여도 따르지 않음
- 클라이언트는 허용 목록에 있는 도구만 모델에 보여 줌
  - ex06: search_docs, calculate
  - ex07: search_docs, read_page, calculate
  - 다른 서버와 도구 이름이 겹치면 서버 이름을 앞에 붙여 구분
- stdio 서버의 표준 출력은 MCP 통신 전용 → 서버 로그는 표준 오류로 (`mcp_utils.log`)

## 6. 기호

```text
MCP: 모델이 쓸 도구를 서버가 알려 주고 불러 주는 통신 규약 (Model Context Protocol)
stdio: 표준 입출력
inputSchema: 도구가 받는 인자의 이름, 자료형, 범위를 적은 JSON 스키마
사전조건: 실행 전에 참이어야 하는 조건
사후조건: 실행 뒤에 보장하는 결과
부작용: 도구가 바깥 상태를 바꾸는 일
retryable: 같은 호출을 다시 해 볼 만한지
VLM: 이미지를 읽는 언어 모델
글자층: PDF 안에 글자로 들어 있는 글 (스캔한 쪽이나 그림에는 없음)
OCR: 그림 속 글자를 읽어 글로 바꾸는 방법
k: search_docs가 돌려줄 쪽 수
```
