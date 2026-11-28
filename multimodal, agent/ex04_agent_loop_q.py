"""ex04 에이전트 루프: 프레임워크 없이 호출, 실행, 되돌려 넣기, 종료 판정 (M10 실습 1)

학습 목표
- LLM 서버(llama-server)와 도구 2개(search_docs, calculate)로 에이전트 루프를 직접 작성
  - 루프 한 바퀴: ① 모델 호출 → ② 답을 메시지에 넣기 → ③ 호출이 없으면 끝
    → ④ 도구 실행, 결과를 메시지에 넣기
- 도구는 실행 전에 인자를 검사하고, 실패해도 멈추지 않고 오류 봉투(JSON 글)를 돌려줌
- 예산(반복 6, 토큰 8,000, 비용 0.01 USD, 60초)과 맴돌기 서명(같은 호출 3회 연속)으로 끝을 정함
  - 종료 유형: success(답을 냄), budget(한도 도달), failed(실패)
- 질문 3종(도구 2개 연쇄, 도구 1회, 도구 불필요)이 어떤 경로로 끝나는지 반복마다 출력으로 확인
- 오류 주입: 잘못된 인자(k=20) 호출을 앞 대화에 넣고, 오류 봉투를 받은 모델이 고쳐 부르는지 확인
- 덱 상세본의 장: '루프 본체: 프레임워크 없이 15줄', '구조화 오류 반환: 오류 봉투',
  '예산 계측 코드: Budget', '종료 유형 네 가지', '실행 1건 = JSONL 한 줄'

TODO (q에서 비우는 함수 3개, 도구 본체, 예산 판정, 맴돌기 서명, 기록, 저장, 판정은 제공)
- TODO(1) execute_tool: 실행 전 인자 검사, 어긋나면 오류 봉투, 통과하면 도구 실행
- TODO(2) add_usage: 모델 호출 한 번의 사용량(반복 수, 토큰, 비용)을 누적
  - 비용 = 입력 토큰 × P_IN + 출력 토큰 × P_OUT
- TODO(3) run_turn: 루프 한 바퀴 (① 호출, ② 메시지에 넣기, ③ 종료 판정, ④ 도구 실행)
- --self-test는 가짜 모델 답으로 TODO(1), (2), (3)을 확인 (GPU 불필요, 몇 초)

- 기호
  LLM: 대규모 언어 모델
  도구(tool): 모델이 부를 수 있게 이름, 설명, 인자 스키마를 알려 준 함수
  search_docs: 보고서(data/report.pdf 20쪽)에서 관련 쪽을 찾는 도구
  calculate: 사칙연산 식을 계산하는 도구
  k: search_docs가 돌려줄 쪽 수 (1~5 정수)
  오류 봉투: 실패를 예외 대신 {"ok": false, "error": {code, message, retryable, hint}} 글로 돌려줌
  UNKNOWN_TOOL: 없는 도구를 부름
  INVALID_ARGUMENT: 인자가 조건에 맞지 않음
  NOT_FOUND: 검색 결과 없음
  retryable: 같은 호출을 다시 해 볼 만한지
  메시지: 대화 한 줄 dict (role = system, user, assistant, tool)
  예산(budget): 한 번의 실행이 쓸 수 있는 한도 (반복 수, 토큰, 비용, 시간)
  P_IN: 입력 토큰 하나의 가격 (0.5 ÷ 10^6 USD, 예시 단가)
  P_OUT: 출력 토큰 하나의 가격 (1.5 ÷ 10^6 USD, 예시 단가)
  USD: 미국 달러
  맴돌기: 같은 도구를 같은 인자로 되풀이해 부르는 상태
  서명: 호출 하나를 가려내는 글 (도구 이름 + 키 순으로 정렬한 인자 JSON)
  n_ctx: 모델이 한 번에 읽는 토큰 수 (컨텍스트 창, 16,384)
  iters: 반복 수 (= 모델 호출 수)
  tokens: 누적 토큰 (입력 + 출력)
  cost: 토큰 단가로 계산한 비용 (USD)
  recovered: 오류 봉투를 받은 뒤 다시 검색하고 답까지 냈는지
  correct: 연쇄 질문(chain_2tools)의 답 글에 정답 수(114,108)가 들었는지
  JSONL: 한 줄에 JSON 하나씩 적는 파일 형식
실행: pyc ex04_agent_loop_q.py --self-test   (가짜 모델 답, GPU 불필요)
      pyc ex04_agent_loop_q.py               (llama-server를 켜고 실행 4건, 포트 9580)
산출: results/ex04_runs.jsonl (실행마다 한 줄: outcome, reason, iters, tokens, cost, tools, …)
"""

import argparse
import json

import axlab_common as ax
import agent_common as agent
import serving_utils

TOOL_NAMES = ["search_docs", "calculate"]     # 이 루프가 실행할 수 있는 도구 이름
QUESTIONS = [
    {"label": "chain_2tools",
     "question": "What is the total sales revenue (units times price) summed over "
                 "all five regions? Look up the table, then compute."},
    {"label": "one_tool", "question": "How long are batteries covered by the warranty?"},
    {"label": "no_tool", "question": "Say hello to the user in one short sentence."},
]
CHAIN_ANSWER = 114108                         # 지역 5곳의 판매량 × 단가를 모두 더한 값
INJECT_QUESTION = "How much does express delivery cost?"
INJECT_CALL = {"name": "search_docs", "arguments": {"query": "express delivery cost", "k": 20}}
FAKE = {"replies": [], "position": 0}         # --self-test에서 가짜 모델이 차례로 돌려줄 답


def execute_tool(name, arguments):
    """도구 이름과 인자를 받아 검사한 뒤 실행 (실패해도 멈추지 않고 오류 봉투를 돌려줌).

    입력
      name: 도구 이름 (모델이 고른 것)
      arguments: 인자 dict (모델이 채운 것)
    반환: 봉투(JSON 글)
      성공: {"ok": true, "result": …}
      실패: {"ok": false, "error": {"code", "message", "retryable", "hint"}}
    """
    # TODO(1): 없는 도구, 인자 꼴, 인자 이름, k 범위를 차례로 검사 → 통과하면 도구 실행
    #   힌트: 쓰는 도구
    #         agent.error_envelope(code, message, retryable, hint) = 오류 봉투(JSON 글)
    #           retryable과 hint는 주지 않으면 False와 ""
    #         check_argument_names(name, arguments) = 인자 이름 검사 (제공 함수)
    #           문제가 없으면 "", 있으면 오류 봉투를 돌려줌
    #         agent.calculate(식) = 계산 결과 봉투
    #         agent.search_docs(검색어, k) = 검색 결과 봉투
    #         TOOL_NAMES = 이 루프가 실행할 수 있는 도구 이름 리스트
    #         isinstance(값, 자료형) = 값이 그 자료형이면 True (자료형 이름: dict, int)
    #   힌트: ① 없는 도구 — name이 TOOL_NAMES에 없으면 agent.error_envelope로 만든 봉투를 return
    #            code는 "UNKNOWN_TOOL" (글자 그대로)
    #            message는 f"없는 도구: {name}" (글자 그대로)
    #            retryable은 False
    #            hint는 f"사용 가능: {TOOL_NAMES}" (글자 그대로)
    #   힌트: ② 인자 꼴 — arguments가 dict가 아니면 오류 봉투를 return
    #            code는 "INVALID_ARGUMENT" (글자 그대로)
    #            message는 "arguments는 객체여야 함" (글자 그대로)
    #            retryable과 hint는 주지 않음
    #   힌트: ③ 인자 이름 — check_argument_names로 검사
    #            돌려받은 글이 비어 있지 않으면 그 글(오류 봉투)을 그대로 return   ← 필수 인자가 없거나 모르는 인자가 있음
    #   힌트: ④ 계산 도구 — 도구 이름이 calculate이면 agent.calculate에 식(arguments의 expression)을 넘겨 받은 봉투를 return
    #   힌트: ⑤ k 범위 — arguments에 k가 없으면 기본값 3으로 봄
    #            k가 정수가 아니거나 1~5 밖이면 오류 봉투를 return
    #            정수인지를 범위보다 먼저 봄 ← 글자인 k를 1과 견주면 오류로 멈춤
    #            code는 "INVALID_ARGUMENT" (글자 그대로)
    #            message는 f"k는 1~5 정수 (받은 값: {k})" (글자 그대로)
    #            retryable은 False
    #            hint는 "k를 5 이하로 고쳐 다시 호출" (글자 그대로)
    #   힌트: ⑥ 검색 도구 — 검사를 모두 통과하면 agent.search_docs에 검색어(arguments의 query)와 k를 넘겨 받은 봉투를 return
    #   힌트: 사전조건(k는 1~5 정수)은 도구 설명이 아니라 코드가 검사
    #         실패해도 멈추지 않고 오류 봉투를 돌려줌 → 봉투를 받은 모델이 고쳐 부르는지는 오류 주입 실행에서 확인
    #   힌트: --self-test가 10가지 경우의 봉투를 agent.execute_tool과 글자까지 대조
    #         → message와 hint의 글자, 띄어쓰기를 위와 똑같이 적음
    #         query가 한 글자이고 k가 20이나 2.5이면 ⑤가 먼저 막아 k 오류가 나옴
    #         덱 '구조화 오류 반환: 오류 봉투'의 k=20 봉투와 견줘 봄
    if name not in TOOL_NAMES:
        return agent.error_envelope("UNKNOWN_TOOL", f"없는 도구: {name}", False,
                                    f"사용 가능: {TOOL_NAMES}")
    if not isinstance(arguments, dict):
        return agent.error_envelope("INVALID_ARGUMENT", "arguments는 객체여야 함")
    problem = check_argument_names(name, arguments)
    if problem != "":   # 필수 인자가 없거나 모르는 인자가 있음
        return problem
    if name == "calculate":
        return agent.calculate(arguments["expression"])

    k = 3
    if "k" in arguments:
        k = arguments["k"]
    if not isinstance(k, int) or k < 1 or k > 5:   # 정수인지 먼저 봐야 글자 k에서 안 멈춤
        return agent.error_envelope("INVALID_ARGUMENT", f"k는 1~5 정수 (받은 값: {k})", False,
                                    "k를 5 이하로 고쳐 다시 호출")
    return agent.search_docs(arguments["query"], k)


def add_usage(used, reply):
    """모델 호출 한 번의 사용량을 누적.

    입력
      used: 누적 사용량 dict {"iters", "tokens", "cost"} (예산의 budget["used"]도 이 꼴)
      reply: 모델 답 dict (prompt_tokens = 입력 토큰, completion_tokens = 출력 토큰)
    반환: 없음 (used를 고침)
    """
    # TODO(2): 반복 수 1, 토큰 = 입력 + 출력, 비용 = 입력 × P_IN + 출력 × P_OUT을 더함
    #   힌트: used = 누적 사용량 dict {"iters", "tokens", "cost"}
    #         reply["prompt_tokens"] = 이번 호출의 입력 토큰 수
    #         reply["completion_tokens"] = 이번 호출의 출력 토큰 수
    #         agent.P_IN = 입력 토큰 하나의 가격 (USD, 예시 단가)
    #         agent.P_OUT = 출력 토큰 하나의 가격 (USD, 예시 단가)
    #         예) 입력 500, 출력 40 → 토큰 540, 비용 500 × P_IN + 40 × P_OUT
    #   힌트: ① used의 iters에 1을 더함                                  ← 모델 호출 한 번 = 반복 한 번
    #         ② used의 tokens에 이번 입력 토큰 수와 출력 토큰 수를 함께 더함
    #         ③ 이번 비용 = 입력 토큰 수 × 입력 단가 + 출력 토큰 수 × 출력 단가
    #         ④ used의 cost에 이번 비용을 더함
    #         ⑤ return은 쓰지 않음                                       ← used를 직접 고침
    #            다 채운 뒤 아래 raise 줄을 지움 (return이 없어 남기면 다 채워도 TODO(2) 오류로 멈춤)
    #   힌트: 입력과 출력은 단가가 달라 따로 곱한 뒤 더함
    #   힌트: --self-test에서 (500, 40), (600, 30) 두 번 → iters 2, tokens 1170, cost 0.000655
    #         덱 '예산 계측 코드: Budget'의 누적 부분과 같은 계산
    prompt = reply["prompt_tokens"]
    completion = reply["completion_tokens"]
    used["iters"] = used["iters"] + 1   # 모델 호출 한 번 = 반복 한 번
    used["tokens"] = used["tokens"] + prompt + completion
    used["cost"] = used["cost"] + prompt * agent.P_IN + completion * agent.P_OUT   # 입력, 출력 단가가 다름


def run_turn(base_url, messages, tools, execute, max_tokens):
    """루프 한 바퀴: ① 모델 호출 → ② 답을 메시지에 넣기 → ③ 종료 판정 → ④ 도구 실행.

    입력
      base_url: LLM 서버 주소 ("fake"면 --self-test의 가짜 모델)
      messages: 지금까지의 메시지 리스트 (이 함수가 뒤에 덧붙임)
      tools: 도구 스키마 리스트
      execute: 도구 실행 함수, execute(name, arguments) → 결과 글
      max_tokens: 이번 호출에서 만들 최대 토큰 수
    반환: {"reply": 모델 답 dict, "done": 호출이 없어 끝났으면 True, "outputs": 도구 결과 글 리스트}
    """
    # TODO(3): 모델 호출 → assistant 메시지 → 호출이 없으면 끝 → 호출마다 실행, tool 메시지
    #   힌트: 쓰는 도구와 값
    #         ask_model(base_url, messages, tools, max_tokens) = 모델 답 dict (제공 함수)
    #           reply["text"] = 답 글
    #           reply["tool_calls"] = 도구 호출 리스트 [{"name", "arguments"}, …], 호출이 없으면 빈 리스트
    #         execute(도구 이름, 인자 dict) = 도구 결과 글 (실패도 오류 봉투 글로 옴)
    #         messages = 지금까지의 메시지 dict 리스트 (이 함수가 뒤에 덧붙임)
    #   힌트: ① 모델 호출 — 받은 인자 네 개를 ask_model에 그대로 넘겨 모델 답을 받음
    #            그 답의 도구 호출 리스트(tool_calls)를 꺼내 둠
    #   힌트: ② 답을 메시지에 넣기 — messages 끝에 assistant 메시지를 덧붙임
    #            {"role": "assistant", "content": 답 글, "tool_calls": 도구 호출 리스트}
    #   힌트: ③ 종료 판정 — 도구 결과 글을 모을 빈 리스트를 만듦
    #            도구 호출 리스트가 비었으면                                   ← 호출이 없으면 최종 답
    #            {"reply": 모델 답, "done": True, "outputs": 그 빈 리스트}를 return
    #   힌트: ④ 도구 실행 — 도구 호출을 하나씩 돌며 아래를 함                ← 호출마다 실행
    #            execute에 그 호출의 도구 이름과 인자를 넘겨 결과 글을 받음
    #            messages 끝에 tool 메시지를 덧붙임
    #            {"role": "tool", "name": 그 호출의 도구 이름, "content": 결과 글}
    #            결과 글을 모으는 리스트에도 덧붙임
    #            다 돌면 {"reply": 모델 답, "done": False, "outputs": 모은 리스트}를 return
    #   힌트: messages는 다음 바퀴의 모델 호출에 그대로 들어감 → 답과 도구 결과를 빠짐없이 덧붙여 둠
    #   힌트: --self-test의 chain에서 반복 3회, 메시지 2개 → 7개, 도구 ['search_docs', 'calculate']
    #         덱 '루프 본체: 프레임워크 없이 15줄'의 ①~④와 같은 순서
    # ① 모델 호출
    reply = ask_model(base_url, messages, tools, max_tokens)
    calls = reply["tool_calls"]
    # ② 답을 메시지에 넣기
    messages.append({"role": "assistant", "content": reply["text"], "tool_calls": calls})
    # ③ 호출이 없으면 최종 답
    outputs = []
    if len(calls) == 0:
        return {"reply": reply, "done": True, "outputs": outputs}
    # ④ 호출마다 실행하고 결과를 tool 메시지로
    for call in calls:
        result = execute(call["name"], call["arguments"])
        messages.append({"role": "tool", "name": call["name"], "content": result})
        outputs.append(result)
    return {"reply": reply, "done": False, "outputs": outputs}


def check_argument_names(name, arguments):
    """인자 이름 검사: 필수 인자가 빠졌거나 모르는 인자가 있으면 오류 봉투.

    입력
      name: 도구 이름 ("search_docs" 또는 "calculate")
      arguments: 인자 dict
    반환: 문제가 없으면 "", 있으면 오류 봉투(JSON 글)
    """
    allowed = ["expression"]
    required = ["expression"]
    if name == "search_docs":
        allowed = ["query", "k"]
        required = ["query"]
    for key in required:
        if key not in arguments:
            return agent.error_envelope("INVALID_ARGUMENT", f"{name}: 필수 인자 {key} 없음", False,
                                        "스키마의 필수 인자·이름 확인")
    # arguments(dict)를 for로 돌면 인자 이름(키)이 하나씩 나옴
    for key in arguments:
        if key not in allowed:
            return agent.error_envelope("INVALID_ARGUMENT", f"{name}: 모르는 인자 {key}", False,
                                        "스키마의 필수 인자·이름 확인")
    return ""


def ask_model(base_url, messages, tools, max_tokens):
    """모델에 메시지와 도구 목록을 보내 답을 받음.

    입력
      base_url: LLM 서버 주소, "fake"면 FAKE["replies"]의 답을 차례로 돌려줌
      messages: 메시지 리스트
      tools: 도구 스키마 리스트
      max_tokens: 만들 최대 토큰 수
    반환: 답 dict {"text", "tool_calls", "prompt_tokens", "completion_tokens", "parse_errors", "error"}
    """
    if base_url != "fake":
        return serving_utils.chat_tools(base_url, messages, tools, max_tokens)
    position = FAKE["position"]
    FAKE["position"] = position + 1
    calls = FAKE["replies"][position]           # 이번 차례의 호출 리스트 (빈 리스트면 최종 답)
    text = ""
    if len(calls) == 0:
        text = "(가짜 최종 답)"
    return {"text": text, "tool_calls": calls, "prompt_tokens": 100 * len(messages),
            "completion_tokens": 20, "parse_errors": 0, "error": ""}


def run_agent(base_url, question, tools, execute, budget, hard_cap=30, prefix=None, label=""):
    """에이전트 루프: run_turn을 끝날 때까지 되풀이하고 실행 기록을 만듦.

    입력
      base_url: LLM 서버 주소
      question: 사용자 질문
      tools: 도구 스키마 리스트
      execute: 도구 실행 함수 (괄호 없이 넘김)
      budget: 예산 dict (agent.make_budget)
      hard_cap: 반복 수의 마지막 상한
      prefix: 질문 뒤에 미리 넣어 둘 메시지 리스트 (오류 주입용)
      label: 실행 이름
    반환: 실행 기록 dict
      label, outcome, reason, iters, tokens, cost, tools,
      first_repeat_iter, answer, last_observation, per_iter (반복별 메시지 수)
    - 반복마다 한 줄 출력
    - 같은 호출이 3회 이어지면 맴돌기로 보고 멈춤
    """
    messages = [{"role": "system", "content": agent.SYSTEM_PROMPT},
                {"role": "user", "content": question}]
    if prefix:
        for message in prefix:
            messages.append(message)
    signatures = []
    used_tools = []
    per_iter = []
    outcome = "budget"
    reason = f"하드 상한 {hard_cap}회 도달"
    final = "(반복 상한 도달: 정중한 실패)"
    last_observation = ""
    first_repeat = None
    for number in range(1, hard_cap + 1):       # 상한 = 마지막 울타리
        left = budget["limits"]["tokens"] - budget["used"]["tokens"]   # 남은 토큰 예산
        max_tokens = int(max(16, min(256, left)))   # 남은 토큰 예산만큼만 생성을 허용
        turn = run_turn(base_url, messages, tools, execute, max_tokens)   # TODO(3)
        reply = turn["reply"]
        calls = reply["tool_calls"]
        add_usage(budget["used"], reply)        # TODO(2)
        names = []
        for call in calls:
            names.append(call["name"])
        n_messages = len(messages) - len(turn["outputs"])   # assistant 메시지까지의 길이
        per_iter.append({"n_messages": n_messages})
        # {number:2d} = 정수를 2칸에 맞춰 표시
        print(f"    iter {number:2d} | messages={n_messages:2d} "
              f"| prompt_tokens={reply['prompt_tokens']:5d} | tools={names}", flush=True)
        if reply["error"] == "context_overflow" or reply["prompt_tokens"] > agent.N_CTX:
            outcome = "failed"
            reason = f"창(n_ctx={agent.N_CTX}) 초과: prompt {reply['prompt_tokens']}"
            final = ""
            break
        if turn["done"] and reply["parse_errors"] > 0:
            outcome = "failed"
            reason = "도구 호출을 읽지 못함"
            final = ""
            break
        if turn["done"]:                        # ③ 호출이 없으면 답
            outcome = "success"
            reason = "호출 없는 응답"
            final = reply["text"]
            break
        for j in range(len(calls)):             # j번째 호출 ↔ j번째 결과
            used_tools.append(calls[j]["name"])
            last_observation = turn["outputs"][j][:200]   # [:200] = 앞 200글자
            signatures.append(agent.call_signature(calls[j]))
        # 맴돌기: 최근 호출 3개의 서명이 모두 같으면 처음 나타난 반복을 적어 둠 ([-1] = 마지막)
        if first_repeat is None and len(signatures) >= 3:
            if signatures[-1] == signatures[-2] and signatures[-2] == signatures[-3]:
                first_repeat = number
        if first_repeat is not None:
            outcome = "failed"
            reason = "맴돌기: 같은 호출 3회 연속"
            final = ""
            break
        axis = agent.budget_exceeded(budget)    # 예산의 네 축 검사
        if axis != "":
            outcome = "budget"
            reason = f"{axis} 한도 도달"
            final = ""
            break
    return {"label": label, "outcome": outcome, "reason": reason, "iters": len(per_iter),
            "tokens": budget["used"]["tokens"], "cost": round(budget["used"]["cost"], 6),
            "tools": used_tools, "first_repeat_iter": first_repeat, "answer": final,
            "last_observation": last_observation, "per_iter": per_iter}


# ---------- --self-test: 가짜 모델 답으로 확인 (GPU 없이) ----------
def fake_call(name, arguments):
    """가짜 모델이 낼 도구 호출 하나.

    입력
      name: 도구 이름
      arguments: 인자 dict
    반환: {"name", "arguments"}
    """
    return {"name": name, "arguments": arguments}


def run_fake(replies, budget, label):
    """가짜 모델 답 목록으로 루프를 한 번 돌림.

    입력
      replies: 차례마다 낼 호출 리스트의 리스트 (빈 리스트 = 최종 답)
      budget: 예산 dict
      label: 실행 이름
    반환: 실행 기록 dict
    """
    FAKE["replies"] = replies
    FAKE["position"] = 0
    print(f"[self-test] {label}")
    return run_agent("fake", "self-test", agent.TOOLS, execute_tool, budget, 30, None, label)


def self_test_tools():
    """TODO(1)은 agent.execute_tool과, TODO(2)는 agent.budget_add와 같은 값인지 확인.

    입력: 없음
    반환: 없음 (다르면 assert에서 멈춤)
    - TODO(1)의 ⑤ k 검사는 10가지 대조 밖에서 따로 봄: query가 한 글자이고 k가 20, 2.5이면
      agent.execute_tool은 query 오류를 내지만 TODO(1)은 k 오류를 내야 함
    """
    cases = [{"name": "nope", "arguments": {}},
             {"name": "search_docs", "arguments": "warranty"},
             {"name": "search_docs", "arguments": {"k": 2}},
             {"name": "search_docs", "arguments": {"query": "warranty", "top": 3}},
             {"name": "search_docs", "arguments": {"query": "express delivery cost", "k": 20}},
             {"name": "search_docs", "arguments": {"query": "battery warranty", "k": 2}},
             {"name": "search_docs", "arguments": {"query": "zzqx"}},
             {"name": "calculate", "arguments": {"expression": "24 - 19.8"}},
             {"name": "calculate", "arguments": {"expression": "1 / 0"}},
             {"name": "calculate", "arguments": {}}]
    for case in cases:
        mine = execute_tool(case["name"], case["arguments"])              # TODO(1)
        helper = agent.execute_tool(case["name"], case["arguments"])
        # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
        # 함수가 return 없이 끝나면 None을 돌려줌 → None에는 [:90]을 쓸 수 없어 print보다 먼저 확인
        assert mine is not None, "TODO(1)이 봉투를 return하지 않은 경로가 있음 (①~⑥의 return 확인)"
        print(f"[self-test] TODO(1) {case['name']} {case['arguments']} → {mine[:90]}")
        detail = f"\n  내 봉투: {mine}\n  기대 봉투: {helper}"   # 다르면 두 봉투를 끝까지 보임 (\n = 줄바꿈)
        assert mine == helper, "TODO(1)의 봉투가 agent.execute_tool과 다름" + detail
    k20 = json.loads(execute_tool("search_docs", INJECT_CALL["arguments"]))
    assert k20["error"]["code"] == "INVALID_ARGUMENT", "k=20은 실행하지 않고 오류 봉투"
    # ⑤ k 검사는 위 10가지 대조 밖에서 따로 봄 (이 두 경우는 agent.execute_tool과 결과가 일부러 다름)
    #   query "x"는 한 글자라 도구까지 가면 도우미 search_docs가 query 오류부터 냄
    #   → ⑤가 도구 실행 전에 k를 막아야 k 오류가 나옴
    order_note = "⑤ k 검사가 k = 20을 도구 실행 전에 막지 못함 → ⑤가 ⑥보다 앞에 있는지, 범위 조건이 맞는지 확인"
    k_too_big = json.loads(execute_tool("search_docs", {"query": "x", "k": 20}))
    assert k_too_big["error"]["message"] == "k는 1~5 정수 (받은 값: 20)", order_note
    int_note = "⑤ 2.5처럼 정수가 아닌 k도 도구 실행 전에 막아야 함 (도우미 search_docs는 query부터 검사)"
    k_not_int = json.loads(execute_tool("search_docs", {"query": "x", "k": 2.5}))
    assert k_not_int["error"]["message"] == "k는 1~5 정수 (받은 값: 2.5)", int_note
    used = {"iters": 0, "tokens": 0, "cost": 0.0}
    budget = agent.make_budget()
    first = {"prompt_tokens": 500, "completion_tokens": 40}
    second = {"prompt_tokens": 600, "completion_tokens": 30}
    add_usage(used, first)                      # TODO(2)
    add_usage(used, second)
    agent.budget_add(budget, first)
    agent.budget_add(budget, second)
    print("[self-test] TODO(2)", used, "도우미:", budget["used"])
    assert used["iters"] == 2, "반복 2 (호출 한 번마다 iters에 1을 더함)"
    assert used["tokens"] == 1170, "토큰 500 + 40 + 600 + 30 = 1170 (입력과 출력 토큰을 함께 더함)"
    # 비용 = (500 + 600) × 0.5 ÷ 10^6 + (40 + 30) × 1.5 ÷ 10^6 = 0.00055 + 0.000105
    assert abs(used["cost"] - 0.000655) < 10 ** -12, "비용 = 입력 × P_IN + 출력 × P_OUT"
    assert abs(used["cost"] - budget["used"]["cost"]) < 10 ** -12, "agent.budget_add와 같아야 함"


def self_test():
    """TODO(1), (2)를 도우미와 대조하고, 가짜 모델 답 3가지로 TODO(3)와 종료 유형을 확인.

    입력: 없음
    반환: 없음 (다르면 assert에서 멈춤)
    """
    setup_search_index()
    self_test_tools()
    search = fake_call("search_docs", {"query": "Atlas-L VRAM", "k": 2})
    compute = fake_call("calculate", {"expression": "24 - 19.8"})
    chain = run_fake([[search], [compute], []], agent.make_budget(), "chain")       # TODO(3)
    loop = run_fake([[search], [search], [search], [search]], agent.make_budget(), "loop")
    many = []
    for number in range(1, 9):                  # 식이 매번 달라 맴돌기가 아님 → 반복 한도
        many.append([fake_call("calculate", {"expression": f"{number} + 1"})])
    limit = run_fake(many, agent.make_budget(), "iters_limit")
    print("[self-test] chain:", chain["outcome"], chain["tools"], chain["per_iter"][-1])
    print("[self-test] loop:", loop["outcome"], loop["reason"], loop["first_repeat_iter"])
    print("[self-test] iters_limit:", limit["outcome"], limit["reason"], limit["iters"])
    assert chain["outcome"] == "success", "호출 없는 답에서 success"
    assert chain["tools"] == ["search_docs", "calculate"], "도구 2개를 차례로 실행"
    assert chain["per_iter"][-1]["n_messages"] == 7, "반복 3회 만에 메시지 2개 → 7개"
    assert chain["last_observation"].startswith('{"ok": true, "result": 4.2'), "계산 결과"
    assert loop["outcome"] == "failed", "같은 호출 3회 → failed"
    assert loop["first_repeat_iter"] == 3, "같은 호출 3회 → 3번째 반복에서 맴돌기를 처음 알아챔"
    assert limit["outcome"] == "budget", "반복 6회에서 budget"
    assert limit["iters"] == 6, "예산의 반복 한도가 6이라 6번째 반복에서 멈춰야 함"
    print("[PASS] ex04 self-test")


# ---------- wrapper 이름표 ----------
# 실제 동작
#   setup_: 준비
#   run_: 실행
#   save_: 저장
# 디버깅, 로그
#   debug_: 검증
#   log_: 화면 출력
def main():
    """실행 인자에 따라 self-test 또는 실제 실행.

    입력: 없음 (실행 인자는 setup_args가 읽음)
    반환: 없음
    """
    args = setup_args()
    if args.self_test:
        self_test()
        return
    setup_search_index()
    self_test_tools()                           # 서버를 켜기 전에 TODO(1), (2)부터 확인
    server = serving_utils.start_llm_server("ex04_llm.log")
    runs = run_questions(server["base_url"])
    runs.append(run_inject(server["base_url"]))
    serving_utils.stop_server(server)
    save_runs(runs)
    log_table(runs)
    debug_check(runs)


def setup_args():
    """실행 인자 읽기: --self-test (가짜 모델 답으로 확인, GPU 불필요).

    입력: 없음
    반환: 실행 인자 (args.self_test)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def setup_search_index():
    """search_docs의 색인을 글자층 + OCR로 만들어 둠.

    입력: 없음
    반환: 없음
    - M9 실습 결과 파일(results/ex02_page_texts.json, ex03_page_index.json)이 있어도 쓰지 않음
      → M9를 하지 않았어도 누구나 같은 검색 결과
    """
    agent.build_search_index(False)             # False: 앞 실습 결과 파일을 쓰지 않음


def run_questions(base_url):
    """질문 3종을 예산(반복 6, 토큰 8,000, 비용 0.01 USD, 60초)으로 하나씩 실행.

    입력: base_url: LLM 서버 주소
    반환: 실행 기록 리스트
    """
    runs = []
    for item in QUESTIONS:
        print(f"\n[{item['label']}] {item['question']}")
        record = run_agent(base_url, item["question"], agent.TOOLS, execute_tool,
                           agent.make_budget(), 30, None, item["label"])
        print(f"  → {record['outcome']} ({record['reason']}) tools={record['tools']} "
              f"answer={record['answer'][:80]!r}")   # !r = 따옴표를 붙여 그대로 표시
        runs.append(record)
    return runs


def run_inject(base_url):
    """오류 주입: k=20 호출과 그 오류 봉투를 앞 대화에 넣고 이어서 실행.

    입력: base_url: LLM 서버 주소
    반환: 실행 기록 dict (recovered 키를 더함)
    """
    envelope = execute_tool(INJECT_CALL["name"], INJECT_CALL["arguments"])   # TODO(1)
    prefix = [{"role": "assistant", "content": "", "tool_calls": [INJECT_CALL]},
              {"role": "tool", "name": "search_docs", "content": envelope}]
    print("\n[inject_k20] 잘못된 인자 k=20 주입 후 이어서")
    print("  주입한 봉투:", envelope)
    record = run_agent(base_url, INJECT_QUESTION, agent.TOOLS, execute_tool, agent.make_budget(),
                       30, prefix, "inject_k20")
    # 다시 검색했고 답까지 냈으면 회복
    record["recovered"] = "search_docs" in record["tools"] and record["outcome"] == "success"
    print(f"  → {record['outcome']} tools={record['tools']} recovered={record['recovered']} "
          f"answer={record['answer'][:80]!r}")
    return record


def has_number(answer, number):
    """답 글에 정수 number가 들었는지 (쉼표를 지우고 찾음).

    입력
      answer: 답 글
      number: 찾을 정수
    반환: 들었으면 True
    """
    return str(number) in answer.replace(",", "")


def save_runs(runs):
    """실행 기록을 results/ex04_runs.jsonl에 한 줄씩 저장 (반복별 기록 per_iter는 맨 끝 열).

    입력: runs: 실행 기록 리스트
    반환: 없음
    """
    lines = []
    for record in runs:
        line = {}
        # record의 키를 하나씩 꺼냄, record[key] = 그 키의 값
        for key in record:                      # per_iter만 빼고 원래 순서대로
            if key != "per_iter":
                line[key] = record[key]
        line["per_iter"] = record["per_iter"]
        lines.append(line)
    path = ax.save_jsonl(lines, ax.result_path("ex04_runs.jsonl"))
    print(f"\n산출: {path}")


def log_table(runs):
    """실행마다 종료 유형, 반복 수, 토큰, 도구 수, 비용을 표로 출력.

    입력: runs: 실행 기록 리스트
    반환: 없음
    """
    print("=" * 72)
    # {:14s} = 14칸 글자, {:>5s} = 오른쪽 맞춤 5칸, {:9.6f} = 9칸 소수 여섯째 자리
    print(f"{'label':14s} {'outcome':8s} {'iters':>5s} {'tokens':>7s} {'#tools':>6s} "
          f"{'cost$':>9s}")
    for record in runs:
        print(f"{record['label']:14s} {record['outcome']:8s} {record['iters']:5d} "
              f"{record['tokens']:7d} {len(record['tools']):6d} {record['cost']:9.6f}")
    print("=" * 72)


def debug_check(runs):
    """결과 확인 → [PASS] 출력.

    입력: runs: 실행 기록 리스트 (질문 3종 + 오류 주입)
    반환: 없음 (기준에 못 미치면 assert에서 멈춤)
    - 코드가 보장하는 것: 종료 유형 3가지 중 하나, 반복 6회 이하
    - 모델이 정하는 것은 넉넉하게: 도구가 필요 없는 질문은 도구 없이 답함
    """
    runs[0]["correct"] = has_number(runs[0]["answer"], CHAIN_ANSWER)
    assert len(runs) == 4, "질문 3종 + 오류 주입"
    for record in runs:
        assert record["outcome"] in ["success", "budget", "failed"], "종료 유형은 셋 중 하나"
    for record in runs:
        assert record["iters"] <= 6, "예산 반복 6회 울타리"
    for record in runs:
        assert record["cost"] < 0.01, "예산 비용 0.01 USD 울타리"
    assert runs[2]["outcome"] == "success", "no_tool 질문은 답을 냄"
    assert len(runs[2]["tools"]) == 0, "no_tool 질문은 도구 없이 답함"
    assert "search_docs" in runs[1]["tools"], "one_tool 질문은 search_docs를 부름"
    print(f"chain_2tools 정답 {CHAIN_ANSWER} 포함: correct={runs[0]['correct']}")
    print("[PASS] ex04")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
