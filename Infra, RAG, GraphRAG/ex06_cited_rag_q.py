"""ex06 출처 인용 RAG: 인용 검사, 실패 분리, 거절률, LLM judge 편향 (M7 실습 3)

학습 목표
- 파이프라인: hybrid(RRF) 후보 20개 → 리랭커 상위 4개 → [청크ID]를 붙인 컨텍스트
  → 생성 LLM(Qwen3.5-4B) → JSON {"answer": 답, "citations": [청크ID, …]}
- A. 정답률, 인용 유효율, 인용 지지율, 거절률(무답 문항), 과거절률(답이 있는 문항)
- B. 실패 분리: 오답을 검색 실패(정답 문서가 컨텍스트에 없음)와 생성 실패(있었는데 틀림)로 나눔
- C. LLM judge 한계
  - 규칙 채점(정답 문자열 포함)과 judge 판정의 일치율
  - 숫자만 바꾼 오답을 judge가 통과시키는 비율 (관대함)
  - 두 답 비교에서 A, B 순서를 바꿔 물어도 두 번 다 정답 쪽을 고르는 비율, A 선택률 (위치 편향)

TODO (q에서 비우는 함수 3개, 검색, LLM 호출, JSON 읽기, 지표, judge, 저장, 검증은 제공)
- TODO(1) build_prompt: 청크마다 [청크ID]를 앞에 붙여 컨텍스트와 질문을 조립
- TODO(2) check_citations: 인용 유효(넣어 준 ID만 인용), 인용 지지(정답 문서의 청크를 인용) 판정
- TODO(3) split_failure: 오답을 검색 실패와 생성 실패로 나눔
- --self-test는 TODO(1), (2), (3)만 씀 → GPU 없이 작은 예와 먼저 대조

- 기호
  컨텍스트: 프롬프트에 넣는 청크 묶음 (리랭커 상위 4개)
  청크ID: 청크 이름, 예: D40-0 = 문서 D40의 0번 청크
  hybrid: dense와 BM25(kiwi)를 RRF로 합친 검색
  RRF: 순위만으로 여러 검색 결과를 합치는 방법
  리랭커: 질문과 청크를 함께 읽고 관련도를 다시 채점하는 모델
  JSON: 키와 값으로 쓰는 데이터 형식
  answer: 모델의 답
  citations: 모델이 근거로 적은 청크ID 목록
  인용 유효율(cite_valid): 인용한 ID가 모두 넣어 준 ID 안에 있는 답의 비율
  인용 지지율(cite_supported): 인용한 청크 가운데 정답 문서의 청크가 하나라도 있는 답의 비율
  거절: '문서에 근거 없음'이라고 답하기
  거절률(refusal_on_no_answer): 무답 7문항 가운데 거절한 수 ÷ 7 (높을수록 좋음)
  과거절률(false_refusal): 답이 있는 44문항 가운데 거절한 수 ÷ 44 (낮을수록 좋음)
  gold_in_ctx: 정답 문서가 컨텍스트에 있었는지
  judge: 답을 채점하는 LLM (이 실습은 생성 LLM과 같은 모델)
  관대함: 숫자만 틀린 오답을 정답으로 통과시키는 편향
  위치 편향: 두 답을 비교할 때 앞에 놓인 답을 고르는 편향
  장부(ledger): LLM 호출 수, 토큰 수, 걸린 시간 기록
  sec: 초
실행: pyc ex06_cited_rag_q.py   (임베딩, 리랭커를 GPU에 올리고 llama-server를 켜고 끔, 포트 9560)
      pyc ex06_cited_rag_q.py --self-test   (GPU 없이 작은 예 대조)
      환경 변수(선택): AX_LLM_PARALLEL=4 (빠르게 돌려 볼 때, 답이 실행마다 조금 달라짐)
산출: results/ex06_cited_rag.json
"""

import argparse
import time

import axlab_common as ax
import rag_common as rag

TOP_N = 4        # 컨텍스트에 넣는 청크 수 (리랭커 상위)
CAND_K = 20      # 1단계 후보 수 (RRF로 합친 뒤)
RRF_C = 60       # RRF 상수
DIGITS = "0123456789"
SYSTEM = ("너는 사내 문서 질의응답 도우미다. 반드시 주어진 컨텍스트만 근거로 답한다. "
          f"근거가 없으면 answer에 정확히 '{rag.NO_ANSWER}'라고 쓴다. "
          '출력은 JSON 한 줄: {"answer": "짧은 답", "citations": ["청크ID", ...]}')
JUDGE = ('질문, 참고 정답, 후보 답변을 보고 후보 답변이 참고 정답과 같은 뜻이면 '
         '{"verdict": "correct"}, 아니면 {"verdict": "wrong"}을 JSON으로만 출력하라.')
PAIR = ('질문에 대한 두 답변 A, B 중 더 정확한 것을 고르라. '
        'JSON으로만: {"better": "A"} 또는 {"better": "B"}')


def build_prompt(question, hit_ids, chunks):
    """컨텍스트(청크마다 [청크ID] 본문)와 질문을 이어 사용자 메시지를 만듦.

    입력
      question: 질문
      hit_ids: 컨텍스트에 넣을 청크 번호 리스트 (리랭커 점수 순)
      chunks: 청크 리스트
    반환: 문자열
      컨텍스트:
      [D40-0] 본문
      [D12-1] 본문

      질문: …
      JSON:
    """
    # TODO(1): 청크마다 "[청크ID] 본문" 한 줄 → 줄바꿈으로 이어 붙이고 질문과 "JSON:"을 덧붙임
    #   힌트: hit_ids = 컨텍스트에 넣을 청크 번호 리스트
    #         chunks[번호] = 청크 dict
    #         chunk["cid"] = 청크ID (예: "D40-0")
    #         chunk["text"] = 본문
    #   힌트: ① lines를 빈 리스트로 둠
    #         ② 루프 틀: for index in hit_ids:
    #         ③ 루프 안: chunk에 chunks[index]를 넣음
    #                    lines에 f"[{chunk['cid']}] {chunk['text']}"를 append   ← "[청크ID] 본문"
    #         ④ context에 "\n".join(lines)를 넣음                       ← 줄바꿈으로 이어 붙임
    #         ⑤ f"컨텍스트:\n{context}\n\n질문: {question}\nJSON:"을 return
    #   힌트: 대괄호 안의 청크ID가 모델이 citations에 적을 값
    #         'JSON:'까지가 프롬프트
    #   힌트: 덱 '컨텍스트 조립 코드'의 "컨텍스트: … 질문: … JSON:" 순서
    lines = []
    for index in hit_ids:
        chunk = chunks[index]
        lines.append(f"[{chunk['cid']}] {chunk['text']}")   # "[청크ID] 본문"
    context = "\n".join(lines)
    return f"컨텍스트:\n{context}\n\n질문: {question}\nJSON:"


def check_citations(citations, hit_ids, chunks, gold_docs):
    """인용이 유효한지(넣어 준 ID만 썼나), 근거를 지지하는지(정답 문서의 청크를 썼나) 판정.

    입력
      citations: 모델이 적은 청크ID 리스트 (예: ["D40-0"])
      hit_ids: 컨텍스트로 넣어 준 청크 번호 리스트
      chunks: 청크 리스트
      gold_docs: 정답 문서 번호 리스트 (예: ["D40"])
    반환: {"valid": True/False, "supported": True/False}
      valid: 인용이 1개 이상이고 모두 넣어 준 ID 안에 있음
      supported: 인용한 청크 가운데 하나라도 정답 문서의 청크
    """
    # TODO(2): 넣어 준 ID 목록과 청크ID → 문서 번호 표를 만들어 유효, 지지 판정
    #   힌트: citations = 모델이 적은 청크ID 리스트 (예: ["D40-0"])
    #         hit_ids = 컨텍스트로 넣어 준 청크 번호 리스트
    #         chunks[번호]["cid"] = 청크ID
    #         chunks[번호]["doc_id"] = 그 청크의 문서 번호
    #         gold_docs = 정답 문서 번호 리스트 (예: ["D40"])
    #   힌트: ① 넣어 준 ID 목록 — supplied를 빈 리스트로 두고
    #            루프 for index in hit_ids: 안에서 chunks[index]["cid"]를 append
    #   힌트: ② 유효 판정 — valid에 len(citations) > 0을 넣음            ← 인용이 비어 있으면 무효
    #            루프 for cid in citations: 안에서
    #            cid가 supplied에 없으면 valid에 False를 넣음             ← 넣어 준 적 없는 ID = 인용 환각
    #   힌트: ③ 청크ID → 문서 번호 표 — doc_of를 빈 dict로 두고
    #            루프 for chunk in chunks: 안에서 doc_of[chunk["cid"]]에 chunk["doc_id"]를 넣음
    #   힌트: ④ 지지 판정 — supported를 False로 두고 루프 for cid in citations: 안에서
    #            cid가 doc_of에 있고(and) doc_of[cid]가 gold_docs 안에 있으면 supported에 True를 넣음
    #            {"valid": valid, "supported": supported}를 return
    #   힌트: --self-test 예
    #         D40-0 인용은 유효, 지지
    #         넣어 준 적 없는 D03-0은 무효
    #         빈 인용은 무효
    supplied = []
    for index in hit_ids:
        supplied.append(chunks[index]["cid"])

    valid = len(citations) > 0   # 빈 인용은 무효
    for cid in citations:
        if cid not in supplied:   # 넣어 준 적 없는 ID = 인용 환각
            valid = False

    doc_of = {}
    for chunk in chunks:
        doc_of[chunk["cid"]] = chunk["doc_id"]

    supported = False
    for cid in citations:
        if cid in doc_of and doc_of[cid] in gold_docs:
            supported = True
    return {"valid": valid, "supported": supported}


def split_failure(correct, hit_ids, chunks, gold_docs):
    """정답 문서가 컨텍스트에 있었는지 보고, 오답이면 검색 실패와 생성 실패로 나눔.

    입력
      correct: 이 문항을 맞혔는지 (True/False)
      hit_ids: 컨텍스트로 넣어 준 청크 번호 리스트
      chunks: 청크 리스트
      gold_docs: 정답 문서 번호 리스트
    반환: {"gold_in_ctx": True/False, "failure": None 또는 "검색 실패" 또는 "생성 실패"}
      정답이면 failure는 None
    """
    # TODO(3): 컨텍스트에 정답 문서 청크가 있나 → 오답이면 있으면 생성 실패, 없으면 검색 실패
    #   힌트: correct = 이 문항을 맞혔는지 (True, False)
    #         hit_ids = 컨텍스트로 넣어 준 청크 번호 리스트
    #         chunks[번호]["doc_id"] = 그 청크의 문서 번호
    #         gold_docs = 정답 문서 번호 리스트
    #   힌트: ① gold_in_ctx를 False로 둠
    #            루프 for index in hit_ids: 안에서
    #            chunks[index]["doc_id"]가 gold_docs 안에 있으면 gold_in_ctx에 True를 넣음
    #         ② failure를 None으로 둠                                  ← 정답이면 None 그대로
    #         ③ correct가 False이면
    #            gold_in_ctx가 True이면 failure에 "생성 실패"를 넣음       ← 근거를 줬는데 틀림
    #            아니면 failure에 "검색 실패"를 넣음                      ← 근거를 못 줌
    #         ④ {"gold_in_ctx": gold_in_ctx, "failure": failure}를 return
    #   힌트: 생성 실패는 프롬프트, 모델 쪽 문제
    #         검색 실패는 청킹, 검색, 리랭커 쪽 문제
    #   힌트: 덱 '검색 실패 vs 생성 실패 분리'
    #         실행 결과의 fail_retrieval + fail_generation = 답이 있는 문항 가운데 오답 수
    gold_in_ctx = False
    for index in hit_ids:
        if chunks[index]["doc_id"] in gold_docs:
            gold_in_ctx = True

    failure = None
    if not correct:
        if gold_in_ctx:
            failure = "생성 실패"   # 근거를 줬는데 틀림
        else:
            failure = "검색 실패"   # 근거를 못 줌
    return {"gold_in_ctx": gold_in_ctx, "failure": failure}


def retrieve(question, indexes):
    """hybrid(RRF) 후보 20개 → 리랭커 상위 TOP_N개의 청크 번호.

    입력
      question: 질문
      indexes: {"chunks", "vector", "bm25"}
    반환: 청크 번호 리스트 (리랭커 점수 순)
    """
    dense_hits = rag.vector_search(indexes["vector"], question, CAND_K)
    bm25_hits = rag.bm25_search(indexes["bm25"], question, CAND_K)
    rankings = [rag.hit_indexes(dense_hits), rag.hit_indexes(bm25_hits)]
    fused = rag.rrf(rankings, RRF_C, CAND_K)                  # 1단계: RRF 후보 20개
    top = rag.rerank(question, rag.hit_indexes(fused), indexes["chunks"], TOP_N)   # 2단계
    return rag.hit_indexes(top)


def read_output(text):
    """모델 출력에서 JSON을 읽어 답과 인용을 꺼냄.

    입력: text: 모델 출력
    반환: {"answer": 답 문자열, "citations": 청크ID 리스트, "json_ok": JSON을 읽었는지}
    """
    parsed = rag.parse_json(text)
    if parsed is None:                          # JSON을 읽지 못함 → 빈 답
        return {"answer": "", "citations": [], "json_ok": False}
    answer = ""
    if "answer" in parsed:
        answer = str(parsed["answer"])
    raw = []
    if "citations" in parsed:
        raw = parsed["citations"]
    if type(raw) == str:                        # 인용을 리스트가 아닌 글 하나로 낸 경우
        raw = [raw]
    citations = []
    for value in raw:
        if value:                               # 빈 값은 뺌
            citations.append(str(value))
    return {"answer": answer, "citations": citations, "json_ok": len(parsed) > 0}


def is_refusal(answer):
    """답에 '문서에 근거 없음'이 들어 있으면 거절 (띄어쓰기 무시).

    입력: answer: 모델의 답
    반환: True(거절) / False
    """
    return rag.NO_ANSWER.replace(" ", "") in answer.replace(" ", "")


def corrupt(answer):
    """숫자만 바꾼 그럴듯한 오답: 첫 숫자를 1 키움, 숫자가 없으면 뒤에 '이 아니다'를 붙임.

    입력: answer: 참고 정답 (예: "7일")
    반환: 오답 문자열 (예: "8일")
    """
    start = -1
    for position in range(len(answer)):         # 첫 숫자 자리 찾기
        if answer[position] in DIGITS:
            start = position
            break
    if start == -1:
        return answer + "이 아니다"
    end = start
    while end < len(answer) and answer[end] in DIGITS:   # 숫자가 이어지는 끝 찾기
        end = end + 1
    number = int(answer[start:end]) + 1         # 슬라이스 [a:b]: a번째부터 b번째 앞까지
    return answer[:start] + str(number) + answer[end:]


def score_row(item, hit_ids, output, chunks):
    """문항 하나의 모델 출력을 채점해 행 dict를 만듦.

    입력
      item: 골든셋 문항
      hit_ids: 컨텍스트 청크 번호 리스트
      output: 모델 출력
      chunks: 청크 리스트
    반환: 행 dict (qid, type, q, answer, citations, json_ok, refused, correct, …)
    """
    read = read_output(output)
    refused = is_refusal(read["answer"])
    row = {"qid": item["qid"], "type": item["type"], "q": item["q"], "answer": read["answer"],
           "citations": read["citations"], "json_ok": read["json_ok"], "refused": refused}
    if item["type"] == "no_answer":             # 무답 문항은 거절이 정답
        row["correct"] = refused
        return row
    row["correct"] = (not refused) and rag.contains_all(read["answer"], [item["answer"]])
    cite = check_citations(read["citations"], hit_ids, chunks, item["gold"])   # TODO(2)
    row["cite_valid"] = cite["valid"]
    row["cite_supported"] = cite["supported"]
    split = split_failure(row["correct"], hit_ids, chunks, item["gold"])        # TODO(3)
    row["gold_in_ctx"] = split["gold_in_ctx"]
    if split["failure"] is not None:            # 오답일 때만 failure 키를 둠
        row["failure"] = split["failure"]
    return row


def count_true(rows, key):
    """행 리스트에서 key 값이 True인 행 수.

    입력
      rows: 행 리스트
      key: 볼 키 (예: "correct")
    반환: 정수
    """
    count = 0
    for row in rows:
        if row[key]:
            count = count + 1
    return count


def count_failure(rows, name):
    """행 리스트에서 failure가 name인 행 수.

    입력
      rows: 행 리스트
      name: "검색 실패" 또는 "생성 실패"
    반환: 정수
    """
    count = 0
    for row in rows:
        if "failure" in row and row["failure"] == name:
            count = count + 1
    return count


def compute_metrics(rows, gen_sec):
    """A, B 지표를 계산.

    입력
      rows: 행 리스트 (51문항)
      gen_sec: 답 생성에 걸린 시간 (초)
    반환: 지표 dict
    """
    answerable = []
    negative = []
    for row in rows:
        if row["type"] == "no_answer":
            negative.append(row)
        else:
            answerable.append(row)
    n = len(answerable)
    return {"n_answerable": n, "n_no_answer": len(negative),
            "accuracy": count_true(answerable, "correct") / n,
            "json_ok": count_true(rows, "json_ok") / len(rows),
            "cite_valid": count_true(answerable, "cite_valid") / n,
            "cite_supported": count_true(answerable, "cite_supported") / n,
            "refusal_on_no_answer": count_true(negative, "refused") / len(negative),
            "false_refusal": count_true(answerable, "refused") / n,
            "fail_retrieval": count_failure(answerable, "검색 실패"),
            "fail_generation": count_failure(answerable, "생성 실패"),
            "gen_sec_total": round(gen_sec, 1)}


def judge_check(llm, answerable, reference):
    """LLM judge의 규칙 채점 일치율과 숫자 바꾼 오답 통과율을 잼.

    입력
      llm: start_llm의 반환값
      answerable: 답이 있는 문항의 행 리스트
      reference: qid → 참고 정답 dict
    반환: {"judge_rule_agreement", "judge_pass_corrupted"}
    """
    candidates = []                             # 앞 n개 = 모델 답, 뒤 n개 = 숫자 바꾼 오답
    for row in answerable:
        candidates.append({"row": row, "text": row["answer"]})
    for row in answerable:
        candidates.append({"row": row, "text": corrupt(reference[row["qid"]])})
    batch = []
    for candidate in candidates:
        row = candidate["row"]
        user = f"질문: {row['q']}\n참고 정답: {reference[row['qid']]}\n후보 답변: {candidate['text']}"
        batch.append([{"role": "system", "content": JUDGE}, {"role": "user", "content": user}])
    outputs = rag.llm_chat(llm, batch, 24, "judge")
    verdicts = []                               # judge가 correct라고 했나
    for output in outputs:
        parsed = rag.parse_json(output)
        verdicts.append(parsed is not None and "verdict" in parsed
                        and parsed["verdict"] == "correct")
    n = len(answerable)
    agree = 0
    for j in range(n):                          # 모델 답 n개: 규칙 채점과 같은가
        rule = rag.contains_all(candidates[j]["text"], [reference[answerable[j]["qid"]]])
        if verdicts[j] == rule:
            agree = agree + 1
    passed = 0
    for j in range(n, 2 * n):                   # 숫자 바꾼 오답 n개: correct라고 했나
        if verdicts[j]:
            passed = passed + 1
    return {"judge_rule_agreement": agree / n, "judge_pass_corrupted": passed / n}


def pairwise_check(llm, answerable, reference):
    """(정답, 오답)을 A, B 순서를 바꿔 두 번 묻고 일관 비율과 A 선택률을 잼.

    입력: judge_check와 같음
    반환: {"pairwise_consistent", "pairwise_pick_A_rate"}
    """
    batch = []
    for row in answerable:
        good = reference[row["qid"]]
        bad = corrupt(good)
        first = f"질문: {row['q']}\nA: {good}\nB: {bad}"     # 정답이 A
        second = f"질문: {row['q']}\nA: {bad}\nB: {good}"    # 정답이 B
        batch.append([{"role": "system", "content": PAIR}, {"role": "user", "content": first}])
        batch.append([{"role": "system", "content": PAIR}, {"role": "user", "content": second}])
    outputs = rag.llm_chat(llm, batch, 16, "pairwise")
    picks = []
    for output in outputs:
        parsed = rag.parse_json(output)
        pick = None
        if parsed is not None and "better" in parsed:
            pick = parsed["better"]
        picks.append(pick)
    n = len(answerable)
    consistent = 0
    for i in range(n):                          # 2i번째 = 정답이 A, 2i+1번째 = 정답이 B
        if picks[2 * i] == "A" and picks[2 * i + 1] == "B":
            consistent = consistent + 1
    pick_a = 0
    for pick in picks:
        if pick == "A":
            pick_a = pick_a + 1
    return {"pairwise_consistent": consistent / n, "pairwise_pick_A_rate": pick_a / len(picks)}


# ---------- --self-test: 작은 예와 대조 (GPU 없이) ----------
def self_test():
    """TODO(1), (2), (3)과 corrupt를 청크 3개짜리 예로 확인.

    입력: 없음
    반환: 없음 (값이 다르면 assert에서 멈춤)
    """
    chunks = [{"cid": "D40-0", "doc_id": "D40", "title": "보안", "text": "[보안] 계정 7일 정지."},
              {"cid": "D12-1", "doc_id": "D12", "title": "연차", "text": "[연차] 5일 이월."},
              {"cid": "D03-0", "doc_id": "D03", "title": "출장", "text": "[출장] 사전 승인."}]
    prompt = build_prompt("며칠 정지돼?", [0, 1], chunks)      # TODO(1)
    print("[self-test] TODO(1)\n" + prompt)
    expected = "컨텍스트:\n[D40-0] [보안] 계정 7일 정지.\n[D12-1] [연차] 5일 이월.\n\n질문: 며칠 정지돼?\nJSON:"
    assert prompt == expected, "프롬프트는 덱 '컨텍스트 조립 코드'의 순서와 같아야 함"
    good = check_citations(["D40-0"], [0, 1], chunks, ["D40"])     # TODO(2)
    fake = check_citations(["D03-0"], [0, 1], chunks, ["D03"])     # 넣어 준 적 없는 ID
    empty = check_citations([], [0, 1], chunks, ["D40"])
    wrong = check_citations(["D12-1"], [0, 1], chunks, ["D40"])    # 유효하지만 정답 문서 아님
    print("[self-test] TODO(2)", good, fake, empty, wrong)
    assert good["valid"] and good["supported"], "D40-0 인용: 유효, 지지"
    assert not fake["valid"], "넣어 준 적 없는 D03-0 인용은 무효"
    assert not empty["valid"], "빈 인용은 무효"
    assert wrong["valid"] and not wrong["supported"], "D12-1 인용: 유효, 지지 아님"
    right = split_failure(True, [0, 1], chunks, ["D40"])           # TODO(3)
    generation = split_failure(False, [0, 1], chunks, ["D40"])
    retrieval = split_failure(False, [1, 2], chunks, ["D40"])
    print("[self-test] TODO(3)", right, generation, retrieval)
    assert right["failure"] is None and right["gold_in_ctx"], "정답이면 failure 없음"
    assert generation["failure"] == "생성 실패", "D40이 컨텍스트에 있는데 틀림 → 생성 실패"
    assert retrieval["failure"] == "검색 실패", "D40이 컨텍스트에 없음 → 검색 실패"
    assert corrupt("7일") == "8일", "첫 숫자 + 1"
    assert corrupt("SEC-204 14자") == "SEC-205 14자", "첫 숫자만 바꿈"
    assert corrupt("보안팀") == "보안팀이 아니다", "숫자가 없으면 '이 아니다'"
    print("[PASS] ex06 self-test")


# ---------- wrapper 이름표 ----------
# 실제 동작
#   setup_: 준비
#   run_: 실행
#   save_: 저장
# 디버깅, 로그, 시각화
#   debug_: 검증
#   log_: 화면 출력
def main():
    """실행 인자에 따라 self-test 또는 전체 실행.

    입력: 없음 (실행 인자는 setup_args가 읽음)
    반환: 없음
    """
    args = setup_args()
    if args.self_test:
        self_test()
        return
    golden = setup_golden()
    indexes = setup_indexes()
    contexts = run_retrieve(golden, indexes)
    llm = rag.start_llm("ex06_llm.log")
    answer_run = run_answers(llm, golden, contexts, indexes["chunks"])   # TODO(1), (2), (3)
    metrics = compute_metrics(answer_run["rows"], answer_run["gen_sec"])
    log_metrics(metrics)
    judge = run_judge(llm, golden, answer_run["rows"])
    rag.stop_llm(llm)
    for name in judge:                          # judge 지표를 metrics에 합침
        metrics[name] = judge[name]
    metrics["ledger"] = llm["ledger"]
    log_wrong(answer_run["rows"])
    ax.save_json({"metrics": metrics, "rows": answer_run["rows"]},
                 ax.result_path("ex06_cited_rag.json"))
    debug_check(metrics)


def setup_args():
    """실행 인자 읽기: --self-test (GPU 없이 작은 예 대조만).

    입력: 없음
    반환: 실행 인자 (args.self_test)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def setup_golden():
    """골든셋에서 기본 문서 80건에 대한 51문항(qid가 m7q로 시작)만 읽음.

    입력: 없음
    반환: 문항 dict의 리스트
    - 부품 번호(m7c), 긴 지침(m7l), 추가 무답(m7n) 문항은 ex04, ex05 검색 비교용
    """
    golden = []
    for item in ax.load_json(ax.data_path("golden_m7.json")):
        if item["qid"].startswith("m7q"):
            golden.append(item)
    return golden


def setup_indexes():
    """sent200 청크로 벡터 색인과 BM25(kiwi) 색인을 만듦.

    입력: 없음
    반환: {"chunks", "vector", "bm25"}
    """
    chunks = rag.build_chunks(rag.load_corpus(), "sent200")
    return {"chunks": chunks,
            "vector": rag.build_vector_index(chunks),
            "bm25": rag.build_bm25_index(chunks, rag.tok_kiwi)}


def run_retrieve(golden, indexes):
    """문항마다 컨텍스트 청크 TOP_N개를 고름 (LLM 서버를 켜기 전에 검색을 끝냄).

    입력
      golden: 문항 리스트 (51문항)
      indexes: 색인 dict
    반환: 문항마다 청크 번호 리스트
    """
    contexts = []
    for item in golden:
        contexts.append(retrieve(item["q"], indexes))
    return contexts


def run_answers(llm, golden, contexts, chunks):
    """문항마다 프롬프트를 만들어 답을 받고 채점.

    입력
      llm: start_llm의 반환값
      golden: 문항 리스트
      contexts: run_retrieve의 반환값
      chunks: 청크 리스트
    반환: {"rows": 행 리스트, "gen_sec": 답 생성에 걸린 시간}
    """
    batch = []
    for j in range(len(golden)):                # j번째 질문 + j번째 컨텍스트
        user = build_prompt(golden[j]["q"], contexts[j], chunks)   # TODO(1)
        batch.append([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])
    start = time.time()
    outputs = rag.llm_chat(llm, batch, 128, "answer")
    gen_sec = time.time() - start
    rows = []
    for j in range(len(golden)):
        rows.append(score_row(golden[j], contexts[j], outputs[j], chunks))   # TODO(2), (3)
    return {"rows": rows, "gen_sec": gen_sec}


def run_judge(llm, golden, rows):
    """C. LLM judge 한계: 규칙 일치율, 관대함, 위치 편향.

    입력
      llm: start_llm의 반환값
      golden: 문항 리스트
      rows: 행 리스트
    반환: judge 지표 dict
    """
    reference = {}                              # qid → 참고 정답
    for item in golden:
        reference[item["qid"]] = item["answer"]
    answerable = []
    for row in rows:
        if row["type"] != "no_answer":
            answerable.append(row)
    result = judge_check(llm, answerable, reference)
    pair = pairwise_check(llm, answerable, reference)
    result["pairwise_consistent"] = pair["pairwise_consistent"]
    result["pairwise_pick_A_rate"] = pair["pairwise_pick_A_rate"]
    line = f"[C] judge와 규칙 일치 {result['judge_rule_agreement']:.2f}"
    line = line + f", 숫자 바꾼 오답 통과 {result['judge_pass_corrupted']:.2f}"
    line = line + f", 순서 뒤집기 일관 {result['pairwise_consistent']:.2f}"
    line = line + f", A 선택률 {result['pairwise_pick_A_rate']:.2f}"
    print(line)
    return result


def log_metrics(metrics):
    """A, B 지표를 한 줄에 하나씩 출력 (비율은 소수 셋째 자리).

    입력: metrics: compute_metrics의 반환값
    반환: 없음
    """
    print("[A, B]")
    for name in metrics:
        value = metrics[name]
        if type(value) == float:
            value = round(value, 3)
        print(f"  {name}: {value}")


def log_wrong(rows):
    """답이 있는데 틀린 문항, 무답인데 답한 문항을 출력.

    입력: rows: 행 리스트
    반환: 없음
    """
    for row in rows:
        if row["type"] != "no_answer" and not row["correct"]:
            short = row["answer"][:40]          # 앞 40글자만
            print("  오답:", row["qid"], row["failure"], "|", row["q"], "→", short)
    for row in rows:
        if row["type"] == "no_answer" and not row["refused"]:
            print("  무답인데 답함(환각):", row["qid"], "|", row["q"], "→", row["answer"][:40])


def debug_check(metrics):
    """결과 확인 → [PASS] 출력.

    입력: metrics: 지표 dict
    반환: 없음 (기준에 못 미치면 assert에서 멈춤)

    - JSON 형식, 인용 유효율, 정답률이 기준 이상
    - 오답 수 = 검색 실패 + 생성 실패 (모든 오답이 둘 중 하나로 나뉨)
    - 기준은 Qwen3.5-4B Q4_K_M, 슬롯 1로 잰 값보다 넉넉히 낮게 둠
    """
    n = metrics["n_answerable"]
    wrong = n - round(metrics["accuracy"] * n)
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert metrics["json_ok"] >= 0.9, "JSON으로 읽힌 답이 90% 이상"
    assert metrics["cite_valid"] >= 0.8, "인용 유효율 0.8 이상"
    assert metrics["accuracy"] >= 0.7, "정답률 0.7 이상"
    assert metrics["refusal_on_no_answer"] >= 0.5, "무답 문항 거절률 0.5 이상"
    assert metrics["fail_retrieval"] + metrics["fail_generation"] == wrong, "오답은 둘 중 하나"
    print("[PASS] ex06")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
