"""수업 6 실습 에이전트 도우미: 오류 봉투, 도구 2개(search_docs, calculate), 도구 실행, 예산, 맴돌기 서명, 에이전트 루프

- 실습 파일은 이 모듈을 agent라는 이름으로 불러 씀: import agent_common as agent
- 에이전트 루프 한 바퀴: 모델 호출 → 답을 메시지에 넣기 → 도구 호출이 없으면 끝 → 도구 실행 → 결과를 메시지에 넣기
- 도구는 실패해도 오류로 멈추지 않고 오류 봉투(JSON 글)를 돌려줌 → 모델이 읽고 고쳐 부를 수 있음
    성공: {"ok": true, "result": …}
    실패: {"ok": false, "error": {"code", "message", "retryable", "hint"}}
- 예산(budget)은 dict 하나: 반복 수, 토큰, 비용, 시간 네 축의 한도와 쓴 양
- 약속
  - 값을 여러 개 돌려줄 때는 dict 하나
  - 도구 실행 함수는 execute(name, arguments) 꼴: 도구 이름과 인자 dict를 받아 결과 글을 돌려줌

기호
  LLM: 대규모 언어 모델
  도구(tool): 모델이 부를 수 있게 이름, 설명, 인자 스키마를 알려 준 함수
  오류 봉투: 실패를 예외 대신 정해진 꼴의 JSON 글로 돌려주는 방식
  예산: 한 번의 실행이 쓸 수 있는 한도(반복 수, 토큰, 비용, 시간)
  맴돌기: 같은 도구를 같은 인자로 되풀이해 부르는 상태
  서명: 호출 하나를 가려내는 글(도구 이름 + 인자)
  n_ctx: 모델이 한 번에 읽을 수 있는 토큰 수(컨텍스트 창)
  P_IN, P_OUT: 입력 토큰, 출력 토큰 하나의 가격(USD)
  USD: 미국 달러
  BM25: 질문 단어가 문서에 얼마나 나오는지로 점수를 매기는 검색 방식
자가 점검: pyc agent_common.py   (도구, 오류 봉투, 예산, 서명 확인, GPU 불필요)
"""

import ast
import json
import operator
import re
import time

import mm_common as mm
import serving_utils

P_IN = 0.5 / 10 ** 6            # 입력 토큰 하나의 가격(USD, 예시 단가)
P_OUT = 1.5 / 10 ** 6           # 출력 토큰 하나의 가격(USD, 예시 단가)
GPU_USD_PER_HOUR = 0.69         # GPU 한 시간 가격(USD, 예시값)
N_CTX = 16384                   # 컨텍스트 창(토큰), 서버의 AX_LLM_CTX 기본값과 같음
SYSTEM_PROMPT = (f"You are a document assistant for a {mm.n_pages()}-page company report. "
                 "Use tools only when needed: "
                 "search_docs to look up facts in the report, calculate for arithmetic. "
                 "Do not compute numbers in your head: call calculate for every arithmetic step. "
                 "If the question needs no facts or math, answer directly without tools. "
                 "When you have enough information, answer in one short sentence.")
SEARCH_DOCS_DESCRIPTION = ("Find pages of the company report related to the query. "
                           "Use it to check facts. Do not use it for arithmetic. k is 1-5. "
                           "Returns lines 'p<page>: <text up to 300 chars>'.")
CALCULATE_DESCRIPTION = ("Evaluate an arithmetic expression with + - * / and parentheses, "
                         "e.g. '24 - 19.8'. "
                         "Use it only for math, never for looking up facts.")
# 도구 스키마(OpenAI tools 형식): 모델에 보여 주는 이름, 설명, 인자
TOOLS = [
    {"type": "function", "function": {
        "name": "search_docs",
        "description": SEARCH_DOCS_DESCRIPTION,
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string"},
                                      "k": {"type": "integer", "minimum": 1, "maximum": 5}},
                       "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "calculate",
        "description": CALCULATE_DESCRIPTION,
        "parameters": {"type": "object",
                       "properties": {"expression": {"type": "string"}},
                       "required": ["expression"]}}},
]
# 계산식에서 허용하는 연산 → 그 연산을 하는 함수
OPERATIONS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.Div: operator.truediv, ast.USub: operator.neg, ast.UAdd: operator.pos}
STATE = {"index": None}         # 한 번 만든 쪽 검색 색인을 담아 두고 다시 씀


# ---------- 오류 봉투 ----------
def error_envelope(code, message, retryable=False, hint=""):
    """실패를 알리는 오류 봉투를 만듦.

    입력
      code: 오류 종류(예: "INVALID_ARGUMENT", "NOT_FOUND", "UNKNOWN_TOOL", "UNAVAILABLE")
      message: 무엇이 잘못됐는지
      retryable: 같은 호출을 다시 해 볼 만하면 True
      hint: 어떻게 고쳐 부를지
    반환: JSON 글 {"ok": false, "error": {"code", "message", "retryable", "hint"}}
    """
    error = {"code": code, "message": message, "retryable": retryable, "hint": hint}
    return json.dumps({"ok": False, "error": error}, ensure_ascii=False)


def ok_envelope(result, extra=None):
    """성공 결과를 담은 봉투를 만듦.

    입력
      result: 결과 값
      extra: 함께 적을 값 dict(예: {"truncated": True}, 없으면 None)
    반환: JSON 글 {"ok": true, "result": …, (extra의 키들)}
    """
    envelope = {"ok": True, "result": result}
    if extra:
        for key in extra:
            envelope[key] = extra[key]
    return json.dumps(envelope, ensure_ascii=False)


# ---------- 도구 2개 ----------
def build_search_index(use_cache=True):
    """search_docs가 쓸 쪽 검색 색인을 만들어 담아 둠.

    입력: use_cache: True면 앞 실습이 저장한 쪽 글 파일을 먼저 찾음, False면 글자층 + OCR로 지금 계산
    반환: 색인 dict(mm.search_pages에 넘길 수 있음)
    - 부르지 않으면 search_docs가 처음 불릴 때 use_cache=True로 한 번 만듦
    - 이미 만든 색인이 있어도 새로 만들어 바꿈
    """
    STATE["index"] = mm.build_page_index(mm.page_texts(use_cache))
    return STATE["index"]


def search_docs(query, k=3):
    """도구: 보고서(report.pdf)에서 질문과 관련 있는 쪽을 찾음.

    입력
      query: 검색어(2자 이상 문자열)
      k: 돌려줄 쪽 수(1~5 정수)
    반환: 봉투(JSON 글)
      성공: result = ["p<쪽>: <그 쪽의 글 300자까지>", …], truncated(잘린 쪽이 있으면 true), n_total
      실패: INVALID_ARGUMENT(인자가 조건에 안 맞음), NOT_FOUND(점수가 0보다 큰 쪽이 없음)
    - 인자 조건은 도구 설명에 적는 것으로 끝내지 않고 코드가 검사
    - 색인은 처음 부를 때 한 번 만듦(build_search_index, 미리 만들어 두었으면 그것을 씀)
    """
    if not isinstance(query, str) or len(query.strip()) < 2:
        return error_envelope("INVALID_ARGUMENT", "query는 2자 이상 문자열", False,
                              "찾을 사실을 짧은 영어 키워드로")
    if not isinstance(k, int) or k < 1 or k > 5:
        return error_envelope("INVALID_ARGUMENT", f"k는 1~5 정수 (받은 값: {k})", False,
                              "k를 5 이하로 고쳐 다시 호출")
    if STATE["index"] is None:
        build_search_index()
    hits = []
    for found in mm.search_pages(STATE["index"], query, k):
        if found["score"] > 0:          # 점수 0인 쪽은 버림
            hits.append(found)
    if len(hits) == 0:
        return error_envelope("NOT_FOUND", "관련 쪽 없음", False, "다른 키워드로 검색")
    lines = []
    truncated = False
    for found in hits:
        text = found["text"]
        lines.append(f"p{found['page']}: " + text[:300].replace("\n", " "))
        if len(text) > 300:             # 하나라도 잘렸으면 표시
            truncated = True
    return ok_envelope(lines, {"truncated": truncated, "n_total": len(hits)})


def evaluate_node(node):
    """계산식을 나눈 나무의 마디 하나를 계산(calculate가 부름, 허용한 연산만).

    입력: node: ast로 읽은 식의 마디(숫자, 두 값의 연산, 부호)
    반환: 계산한 값(숫자), 허용하지 않은 식이면 ValueError
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATIONS:
        function = OPERATIONS[type(node.op)]
        return function(evaluate_node(node.left), evaluate_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATIONS:
        function = OPERATIONS[type(node.op)]
        return function(evaluate_node(node.operand))
    raise ValueError("허용되지 않은 식")


def calculate(expression):
    """도구: 사칙연산 식을 계산.

    입력: expression: 계산식 문자열(숫자와 + - * / ( ) 만, 예: "24 - 19.8")
    반환: 봉투(JSON 글)
      성공: result = 계산 값(소수 여섯째 자리까지)
      실패: INVALID_ARGUMENT(0으로 나눔, 계산할 수 없는 식)
    - 글을 코드로 실행하지 않고, 식을 마디로 나눠 허용한 연산만 계산
    """
    try:
        tree = ast.parse(str(expression), mode="eval")
        value = evaluate_node(tree.body)
        return ok_envelope(round(value, 6))
    except ZeroDivisionError:
        return error_envelope("INVALID_ARGUMENT", "0으로 나눔", False, "식을 확인")
    except Exception:   # 어떤 실패든 봉투로 바꿈
        return error_envelope("INVALID_ARGUMENT", f"계산할 수 없는 식: {expression!r}", False,
                              "숫자와 + - * / ( ) 만 사용, 단위 제거")


def execute_tool(name, arguments):
    """도구 이름과 인자를 받아 그 도구를 실행(직접 등록한 도구 2개).

    입력
      name: 도구 이름("search_docs" 또는 "calculate")
      arguments: 인자 dict
    반환: 봉투(JSON 글) — 실패해도 오류로 멈추지 않음
      UNKNOWN_TOOL: 없는 도구
      INVALID_ARGUMENT: 인자가 dict가 아님, 필수 인자가 없음, 모르는 인자가 있음
      INTERNAL: 도구 안에서 예상하지 못한 오류(다시 해 볼 만함)
    """
    names = ["search_docs", "calculate"]
    if name not in names:
        return error_envelope("UNKNOWN_TOOL", f"없는 도구: {name}", False, f"사용 가능: {names}")
    if not isinstance(arguments, dict):
        return error_envelope("INVALID_ARGUMENT", "arguments는 객체여야 함")
    allowed = ["expression"]
    required = ["expression"]
    if name == "search_docs":
        allowed = ["query", "k"]
        required = ["query"]
    for key in required:
        if key not in arguments:
            return error_envelope("INVALID_ARGUMENT", f"{name}: 필수 인자 {key} 없음", False,
                                  "스키마의 필수 인자·이름 확인")
    for key in arguments:
        if key not in allowed:
            return error_envelope("INVALID_ARGUMENT", f"{name}: 모르는 인자 {key}", False,
                                  "스키마의 필수 인자·이름 확인")
    try:
        if name == "search_docs":
            if "k" in arguments:
                return search_docs(arguments["query"], arguments["k"])
            return search_docs(arguments["query"])
        return calculate(arguments["expression"])
    except Exception as error:   # 도구 안의 예상하지 못한 오류도 봉투로
        detail = type(error).__name__ + ": " + str(error)[:200]
        return error_envelope("INTERNAL", detail, True)


# ---------- 예산, 맴돌기 ----------
def make_budget(iters=6, tokens=8000, cost=0.01, deadline_s=60):
    """예산 dict를 만듦(만든 순간부터 시간을 잼).

    입력
      iters: 반복 수 한도
      tokens: 토큰 한도(입력 + 출력의 합)
      cost: 비용 한도(USD)
      deadline_s: 시간 한도(초)
    반환: 예산 dict
      limits: {"iters", "tokens", "cost"} 한도
      used: {"iters", "tokens", "cost"} 지금까지 쓴 양
      deadline_s: 시간 한도(초)
      start: 만든 시각(time.monotonic 값)
    """
    return {"limits": {"iters": iters, "tokens": tokens, "cost": cost},
            "used": {"iters": 0, "tokens": 0, "cost": 0.0},
            "deadline_s": deadline_s,
            "start": time.monotonic()}   # monotonic: 시계를 고쳐도 뒤로 가지 않는 시간


def budget_add(budget, reply):
    """모델 호출 한 번의 사용량을 예산에 더함.

    입력
      budget: 예산 dict
      reply: 모델 호출 결과 dict(prompt_tokens, completion_tokens)
    반환: 없음(budget["used"]를 고침)
    """
    used = budget["used"]
    used["iters"] = used["iters"] + 1
    used["tokens"] = used["tokens"] + reply["prompt_tokens"] + reply["completion_tokens"]
    used["cost"] = (used["cost"] + reply["prompt_tokens"] * P_IN
                    + reply["completion_tokens"] * P_OUT)


def budget_exceeded(budget):
    """예산의 네 축 가운데 한도에 닿은 축을 찾음.

    입력: budget: 예산 dict
    반환: 닿은 축 이름("iters", "tokens", "cost", "time"), 없으면 ""
    """
    for axis in ["iters", "tokens", "cost"]:
        if budget["used"][axis] >= budget["limits"][axis]:
            return axis
    if time.monotonic() - budget["start"] >= budget["deadline_s"]:
        return "time"
    return ""


def call_signature(call):
    """도구 호출 하나의 서명을 만듦(같은 호출을 되풀이하는지 가려낼 때 씀).

    입력: call: {"name": 도구 이름, "arguments": 인자 dict}
    반환: "도구 이름|키 순으로 정렬한 인자 JSON" 문자열
    """
    name = call.get("name", "")
    if name is None:
        name = ""
    arguments = json.dumps(call.get("arguments", {}), sort_keys=True, ensure_ascii=False)
    return name + "|" + arguments


# ---------- 모델이 글로 쓴 도구 호출 읽기 ----------
def parse_tool_calls(text):
    """모델의 답 글에 든 도구 호출 표시를 직접 읽음(서버가 읽어 주지 않는 방식일 때).

    입력: text: 모델의 답 글
    반환: 호출 리스트 [{"name": 도구 이름, "arguments": 인자 dict}]
    - 실습의 기본 경로는 서버가 tool_calls로 나눠 주므로 이 함수를 쓰지 않음(두 방식을 견줄 때 씀)
    - 읽는 표시 두 가지
        <function=이름><parameter=인자>값</parameter></function>
        <tool_call>{"name": 이름, "arguments": {…}}</tool_call>
    - JSON으로 읽지 못한 <tool_call>은 {"name": None, "arguments": {}, "raw": 글}로 남김
    """
    calls = []
    # re.S: 줄바꿈도 '아무 글자'에 포함, (.*?) = 가장 짧게 맞는 부분
    for found in re.findall(r"<function=([\w\-\.]+)>(.*?)</function>", text, re.S):
        name = found[0]
        body = found[1]
        arguments = {}
        for pair in re.findall(r"<parameter=([\w\-\.]+)>\s*(.*?)\s*</parameter>", body, re.S):
            try:
                arguments[pair[0]] = json.loads(pair[1])   # 숫자, true 등은 값으로
            except Exception:
                arguments[pair[0]] = pair[1]               # 그 밖에는 글 그대로
        calls.append({"name": name, "arguments": arguments})
    if len(calls) == 0:
        for blob in re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S):
            try:
                value = json.loads(blob)
                calls.append({"name": value.get("name"),
                              "arguments": value.get("arguments", {})})
            except Exception:
                calls.append({"name": None, "arguments": {}, "raw": blob})
    return calls


def strip_tool_calls(text):
    """답 글에서 <tool_call> … </tool_call> 부분을 지움.

    입력: text: 모델의 답 글
    반환: 호출 표시를 뺀 글(앞뒤 공백 제거)
    """
    cleaned = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", text, flags=re.S)
    return cleaned.strip()


# ---------- 에이전트 루프 ----------
def run_agent(base_url, question, tools, execute, budget=None, detect_loop=True, hard_cap=30,
              n_ctx=N_CTX, prefix=None, system=SYSTEM_PROMPT, verbose=True, label=""):
    """에이전트 루프: 모델 호출 → 도구 실행 → 결과 재투입을 끝날 때까지 되풀이.

    입력
      base_url: LLM 서버 주소(예: server["base_url"])
      question: 사용자 질문
      tools: 도구 스키마 리스트(OpenAI tools 형식)
      execute: 도구 실행 함수(괄호 없이 넘김), execute(name, arguments) → 결과 글
      budget: 예산 dict(make_budget), None이면 예산 검사 없음
      detect_loop: True면 맴돌기(같은 호출 3회 연속)를 찾았을 때 멈춤
      hard_cap: 반복 수의 마지막 상한(예산과 무관하게 넘지 않음)
      n_ctx: 컨텍스트 창(토큰), 프롬프트가 이보다 길면 실패로 끝냄
      prefix: 질문 뒤에 미리 넣어 둘 메시지 리스트(오류 주입 실험용, 없으면 None)
      system: 시스템 프롬프트
      verbose: True면 반복마다 한 줄 출력
      label: 실행에 붙일 이름
    반환: 실행 기록 dict
      label, question, model
      outcome: 종료 유형("success" = 답을 냄, "budget" = 한도 도달, "failed" = 실패)
      reason: 끝난 이유
      iters: 반복 수(모델 호출 수)
      tokens, prompt_tokens, completion_tokens: 누적 토큰(합, 입력, 출력)
      cost: 토큰 단가로 계산한 비용(USD)
      gpu_cost: 걸린 시간 × GPU 시간 단가(USD)
      elapsed: 걸린 시간(초)
      tools: 부른 도구 이름 리스트(부른 순서)
      first_repeat_iter: 맴돌기 서명이 처음 나타난 반복(없으면 None)
      answer: 마지막 답
      last_observation: 마지막 도구 결과의 앞 200자
      per_iter: 반복별 기록 리스트
        {"iter", "n_messages", "prompt_tokens", "completion_tokens", "cum_tokens", "tools"}
    """
    start = time.monotonic()
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    if prefix:
        for message in prefix:
            messages.append(message)
    signatures = []
    used_tools = []
    per_iter = []
    cost = 0.0
    prompt_total = 0
    completion_total = 0
    outcome = "budget"
    reason = f"하드 상한 {hard_cap}회 도달"
    final = "(반복 상한 도달: 정중한 실패)"
    last_observation = ""
    first_repeat = None
    for number in range(1, hard_cap + 1):       # 상한 = 마지막 울타리
        max_tokens = 256
        if budget:   # 남은 토큰 예산만큼만 생성을 허용
            left = budget["limits"]["tokens"] - budget["used"]["tokens"]
            max_tokens = int(max(16, min(256, left)))
        reply = serving_utils.chat_tools(base_url, messages, tools, max_tokens)   # ① 호출
        prompt_total = prompt_total + reply["prompt_tokens"]
        completion_total = completion_total + reply["completion_tokens"]
        cost = cost + reply["prompt_tokens"] * P_IN + reply["completion_tokens"] * P_OUT
        if budget:
            budget_add(budget, reply)
        calls = reply["tool_calls"]
        messages.append({"role": "assistant", "content": reply["text"],
                         "tool_calls": calls})   # ② 답을 메시지에 넣음
        names = []
        for call in calls:
            names.append(call.get("name"))
        per_iter.append({"iter": number, "n_messages": len(messages),
                         "prompt_tokens": reply["prompt_tokens"],
                         "completion_tokens": reply["completion_tokens"],
                         "cum_tokens": prompt_total + completion_total, "tools": names})
        if verbose:
            # {number:2d} = 정수를 2칸에 맞춰 표시
            print(f"    iter {number:2d} | messages={len(messages):2d} "
                  f"| prompt_tokens={reply['prompt_tokens']:5d} | tools={names}", flush=True)
        if reply["error"] == "context_overflow" or reply["prompt_tokens"] > n_ctx:
            outcome = "failed"
            reason = f"창(n_ctx={n_ctx}) 초과: prompt {reply['prompt_tokens']}"
            final = ""
            break
        if len(calls) == 0 and reply["parse_errors"] > 0:
            outcome = "failed"
            reason = "도구 호출을 읽지 못함"
            final = ""
            break
        if len(calls) == 0:                     # ③ 종료 판정: 호출이 없으면 답
            outcome = "success"
            reason = "호출 없는 응답"
            final = reply["text"]
            break
        for call in calls:                      # ④ 도구 실행, 결과를 메시지에 넣음
            output = execute(call.get("name"), call.get("arguments", {}))
            messages.append({"role": "tool", "name": call.get("name"), "content": output})
            used_tools.append(call.get("name"))
            last_observation = output[:200]
            signatures.append(call_signature(call))
        # 맴돌기: 최근 호출 3개의 서명이 모두 같으면 처음 나타난 반복을 적어 둠
        if first_repeat is None and len(signatures) >= 3:
            if signatures[-1] == signatures[-2] and signatures[-2] == signatures[-3]:
                first_repeat = number
        if detect_loop and first_repeat is not None:
            outcome = "failed"
            reason = "맴돌기: 같은 호출 3회 연속"
            final = ""
            break
        if budget:                              # 예산이 있을 때만 네 축 검사
            axis = budget_exceeded(budget)
            if axis != "":
                outcome = "budget"
                reason = f"{axis} 한도 도달"
                final = ""
                break
    elapsed = time.monotonic() - start
    return {"label": label, "question": question, "model": serving_utils.LLM_FILE,
            "outcome": outcome, "reason": reason, "iters": len(per_iter),
            "tokens": prompt_total + completion_total, "prompt_tokens": prompt_total,
            "completion_tokens": completion_total, "cost": round(cost, 6),
            "gpu_cost": round(elapsed * GPU_USD_PER_HOUR / 3600, 6),
            "elapsed": round(elapsed, 2), "tools": used_tools,
            "first_repeat_iter": first_repeat, "answer": final,
            "last_observation": last_observation, "per_iter": per_iter}


# ---------- 자가 점검 ----------
def self_check():
    """오류 봉투, 도구 2개, 도구 실행, 예산, 서명을 모델 없이 확인하고 값을 화면에 냄.

    입력: 없음
    반환: 없음
    """
    bad_k = json.loads(search_docs("x y", 20))
    found = json.loads(search_docs("battery warranty", 2))
    value = json.loads(calculate("24 - 19.8"))
    unknown = json.loads(execute_tool("nope", {}))
    missing = json.loads(execute_tool("search_docs", {"k": 2}))
    print("k=20:", bad_k)
    print("검색:", found["result"][0][:80])
    print("계산:", value)
    budget = make_budget(2, 8000, 0.01, 60)
    budget_add(budget, {"prompt_tokens": 500, "completion_tokens": 40})
    first = budget_exceeded(budget)
    budget_add(budget, {"prompt_tokens": 600, "completion_tokens": 30})
    second = budget_exceeded(budget)
    print("예산:", budget["used"], "닿은 축:", [first, second])
    one = call_signature({"name": "calculate", "arguments": {"b": 1, "a": 2}})
    two = call_signature({"name": "calculate", "arguments": {"a": 2, "b": 1}})
    print("서명:", one)
    assert bad_k["error"]["code"] == "INVALID_ARGUMENT", "k=20을 막지 못함"
    assert found["ok"] and found["result"][0].startswith("p5:"), "검색 1위가 5쪽이 아님"
    assert value["result"] == 4.2, "계산 값이 다름"
    assert unknown["error"]["code"] == "UNKNOWN_TOOL", "없는 도구를 가려내지 못함"
    assert missing["error"]["code"] == "INVALID_ARGUMENT", "필수 인자 누락을 막지 못함"
    assert first == "" and second == "iters", "예산 판정이 다름"
    assert one == two, "인자 순서가 달라도 서명은 같아야 함"
    print("[PASS] agent_common")


# 이 파일을 직접 실행했을 때만 자가 점검을 함 (다른 파일에서 import하면 실행하지 않음)
if __name__ == "__main__":
    self_check()
