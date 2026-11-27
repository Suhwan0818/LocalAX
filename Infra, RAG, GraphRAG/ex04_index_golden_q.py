"""ex04 골든셋 검증과 청킹 전략 비교: 청크 수, 문장 잘림, dense recall@3 (M7 실습 1)

학습 목표
- 골든셋은 질문, 정답 문서 번호, 정답 문자열을 미리 적어 둔 평가용 문항 묶음
- 정답 문서 번호가 문서 목록에 있는지, 정답 문자열이 그 문서에 있는지 기계로 검증한 뒤 측정
- 무답 문항(코퍼스에 근거 없음)이 섞였는지 확인 (거절 능력을 재려면 꼭 필요)
- 청킹 전략 5종(doc, fixed80, fixed150, sent120, sent200)의 청크 수, 평균 길이,
  문장 잘림 비율, dense recall@3(전체, longdoc 유형) 비교

TODO (q에서 비우는 함수 2개, 청킹, 임베딩, 검색, 잘림 비율, 저장, 검증은 제공)
- TODO(1) validate_golden: 정답 문서 번호와 정답 문자열을 검사하고 유형별 문항 수, 무답 비율 계산
- TODO(2) average_recall: 질문마다 recall@k를 구해 평균
- --self-test는 TODO(1), (2)만 씀 → GPU 없이 손계산과 먼저 대조

- 기호
  골든셋: 질문, 정답 문서 번호, 정답 문자열을 적어 둔 평가 문항 묶음 (data/golden_m7.json, 92문항)
  qid: 문항 번호
  gold: 정답 문서 번호 목록
  type: 질문 유형 (keyword, semantic, mixed, code, longdoc, no_answer)
  longdoc: 긴 운영 지침 문서(약 700자) 안의 한 문장을 묻는 유형
  무답(no_answer): 문서에 답이 없는 문항
  청크: 문서를 잘라 만든 검색 단위
  doc: 문서 통째로 청크 하나
  fixed80, fixed150: 글자 수 80, 150마다 자름 (15% 겹침)
  sent120, sent200: 문장 경계를 지키며 120자, 200자 이내로 묶음
  문장 잘림 비율: 마침표로 끝나지 않는 청크의 비율
  dense: 임베딩 벡터로 찾는 검색 (bge-m3)
  recall@k: 상위 k 안의 정답 문서 수 ÷ 정답 문서 수
  longdoc_recall@3: longdoc 문항만 모아 낸 recall@3
  k: 상위 몇 개까지 볼지 (이 실습은 3)
  sec: 초
실행: pyc ex04_index_golden_q.py   (임베딩 모델을 GPU에 올림)
      pyc ex04_index_golden_q.py --self-test   (GPU 없이 손계산 대조)
산출: results/ex04_golden_check.json, results/ex04_chunking.json
"""

import argparse
import time

import axlab_common as ax
import rag_common as rag

STRATEGIES = ["doc", "fixed80", "fixed150", "sent120", "sent200"]   # 비교할 청킹 전략 5종
SEARCH_K = 20   # 검색으로 가져올 청크 수 (문서 순위로 접기 전)
RECALL_K = 3    # recall@3


def validate_golden(golden, docs):
    """골든셋을 검사하고 유형별 문항 수와 무답 비율을 셈.

    입력
      golden: 문항 dict의 리스트 (키: qid, q, gold, answer, type)
      docs: 문서 dict의 리스트 (키: doc_id, kind, title, text)
    반환: 검사 결과 dict
      n: 문항 수
      by_type: 유형 이름 → 문항 수
      no_answer_ratio: 무답 문항 수 ÷ 전체 문항 수
      problems: 문제 목록, 문제 하나 = [qid, 설명]
    """
    # TODO(1): 정답 문서 번호, 정답 문자열 검사 + 유형별 문항 수 + 무답 비율
    #   힌트: golden = 문항 dict의 리스트
    #         문항 하나 예) {"qid": "c", "q": "이월 한도?", "gold": ["D2"], "answer": "9일", "type": "semantic"}
    #         docs = 문서 dict의 리스트
    #         문서 하나 예) {"doc_id": "D2", "kind": "rule", "title": "연차 규정", "text": "연차는 5일까지 이월."}
    #         위 예는 정답 '9일'이 D2에 없음 → 문제 ["c", 설명]
    #   힌트: ① 문서 번호로 문서를 찾는 표 — by_id를 빈 dict로 두고
    #            루프 for doc in docs: 안에서 by_id[doc["doc_id"]]에 doc을 넣음
    #   힌트: ② 검사 — problems를 빈 리스트로 두고 루프 for item in golden: 안에서
    #            item["type"]이 "no_answer"이면 continue             ← 무답 문항은 정답이 없어 검사하지 않음
    #            answer에 item["answer"].replace(" ", "")를 넣음      ← 공백을 지워 띄어쓰기 차이를 무시
    #            안쪽 루프: for doc_id in item["gold"]:
    #            안쪽 루프 안: doc_id가 by_id에 없으면
    #                            problems에 [item["qid"], f"없는 문서 {doc_id}"]를 append하고 continue
    #                          그 문서의 text, title에서도 같은 방법으로 공백을 지움
    #                          answer가 둘 다에 없으면(not in)
    #                            problems에 [item["qid"], f"정답 '{item['answer']}'이 {doc_id}에 없음"]을 append
    #   힌트: ③ 유형별 문항 수 — by_type을 빈 dict로 두고 루프 for item in golden: 안에서
    #            item["type"]이 by_type에 없으면 0을 넣은 뒤, 그 값에 1을 더함
    #   힌트: ④ 무답 비율 — no_answer_count를 0으로 두고
    #            by_type에 "no_answer"가 있으면 그 값을 넣음
    #            키가 n, by_type, no_answer_ratio, problems인 dict를 return
    #            n은 len(golden), no_answer_ratio는 no_answer_count / len(golden)
    #   힌트: --self-test에서 문제 2건(b, c), 무답 비율 0.25
    #         실제 골든셋은 92문항, 무답 10문항(11%), 문제 0건
    by_id = {}
    for doc in docs:
        by_id[doc["doc_id"]] = doc

    problems = []
    for item in golden:
        if item["type"] == "no_answer":   # 무답 문항은 검사하지 않음
            continue
        answer = item["answer"].replace(" ", "")   # 띄어쓰기 차이 무시
        for doc_id in item["gold"]:
            if doc_id not in by_id:
                problems.append([item["qid"], f"없는 문서 {doc_id}"])
                continue
            text = by_id[doc_id]["text"].replace(" ", "")
            title = by_id[doc_id]["title"].replace(" ", "")
            if answer not in text and answer not in title:
                problems.append([item["qid"], f"정답 '{item['answer']}'이 {doc_id}에 없음"])

    by_type = {}
    for item in golden:
        if item["type"] not in by_type:
            by_type[item["type"]] = 0
        by_type[item["type"]] = by_type[item["type"]] + 1

    no_answer_count = 0
    if "no_answer" in by_type:
        no_answer_count = by_type["no_answer"]
    return {"n": len(golden), "by_type": by_type,
            "no_answer_ratio": no_answer_count / len(golden), "problems": problems}


def average_recall(ranked_lists, golden, k):
    """질문마다 recall@k를 구해 평균을 냄.

    입력
      ranked_lists: 질문마다 문서 번호 순위 목록 (1위부터), golden과 같은 순서
      golden: 문항 dict의 리스트 (답이 있는 문항만)
      k: 상위 몇 개까지 볼지
    반환: recall@k 평균 (0 ~ 1)
    """
    # TODO(2): recall@k = 상위 k 안의 정답 문서 수 ÷ 정답 문서 수, 질문마다 구해 평균
    #   힌트: ranked_lists[j] = j번째 질문의 문서 번호 순위 (1위부터, 예: ["D19", "D05", "D22"])
    #         golden[j]["gold"] = j번째 질문의 정답 문서 번호 리스트 (예: ["D19", "D10"])
    #         위 예에서 k = 3이면 정답 2개 가운데 D19만 상위 3 안 → recall@3 = 0.5
    #   힌트: ① total을 0.0으로 둠                                    ← 질문별 recall@k의 합
    #         ② 루프 틀: for j in range(len(golden)):                 ← j = 질문 번호 0, 1, 2, …
    #         ③ 루프 안: top_k에 ranked_lists[j][:k]를 넣음             ← 슬라이스 [:k] = 앞에서 k개
    #                    gold에 golden[j]["gold"]를 넣음
    #                    found를 0으로 두고, gold의 문서마다 top_k 안에 있으면(in) found에 1을 더함
    #                    total에 found / len(gold)를 더함              ← 이 질문의 recall@k
    #         ④ 루프가 끝나면 total / len(golden)을 return              ← 평균 = 합 ÷ 질문 수
    #   힌트: --self-test가 덱 '지표 예제 표'와 대조
    #         Q1 1.0, Q2 0.5, Q3 0 → 평균 0.5
    total = 0.0
    for j in range(len(golden)):
        top_k = ranked_lists[j][:k]   # 앞에서 k개
        gold = golden[j]["gold"]
        found = 0
        for doc_id in gold:
            if doc_id in top_k:
                found = found + 1
        total = total + found / len(gold)   # 이 질문의 recall@k
    return total / len(golden)


def broken_ratio(chunks):
    """문장 잘림 비율 = 마침표('.')로 끝나지 않는 청크 수 ÷ 청크 수.

    입력: chunks: 청크 dict의 리스트
    반환: 0 ~ 1 사이 실수
    - '다.'로 끝나는 문장도 마지막 글자는 '.'
    """
    broken = 0
    for chunk in chunks:
        text = chunk["text"].rstrip()       # 끝의 공백, 줄바꿈은 빼고 봄
        if not text.endswith("."):
            broken = broken + 1
    return broken / len(chunks)


def answerable_items(golden):
    """무답 문항을 뺀 문항 리스트를 만듦.

    입력: golden: 문항 dict의 리스트
    반환: 답이 있는 문항 dict의 리스트
    """
    items = []
    for item in golden:
        if item["type"] != "no_answer":
            items.append(item)
    return items


def measure_strategy(strategy, docs, golden):
    """청킹 전략 하나로 청크를 만들고, 벡터 색인을 만들어 dense recall@3을 잼.

    입력
      strategy: 청킹 전략 이름 (예: "sent200")
      docs: 문서 리스트
      golden: 답이 있는 문항 리스트
    반환: 표의 행 dict (strategy, n_chunks, avg_chars, broken_ratio, index_sec,
          dense_recall@3, longdoc_recall@3)
    """
    chunks = rag.build_chunks(docs, strategy)
    start = time.time()
    vector_index = rag.build_vector_index(chunks)       # 청크마다 임베딩 (GPU)
    index_sec = time.time() - start
    ranked_lists = []
    for item in golden:                                 # 질문마다 청크 20개 검색
        hits = rag.vector_search(vector_index, item["q"], SEARCH_K)
        ranked = rag.doc_ranking(rag.hit_indexes(hits), chunks)   # 청크 순위 → 문서 순위
        ranked_lists.append(ranked)
    recall = average_recall(ranked_lists, golden, RECALL_K)   # TODO(2)
    long_ranked = []                                    # longdoc 문항만 따로 모음
    long_golden = []
    for j in range(len(golden)):
        if golden[j]["type"] == "longdoc":
            long_ranked.append(ranked_lists[j])
            long_golden.append(golden[j])
    long_recall = average_recall(long_ranked, long_golden, RECALL_K)   # TODO(2)
    total_chars = 0
    for chunk in chunks:
        total_chars = total_chars + len(chunk["text"])
    return {"strategy": strategy, "n_chunks": len(chunks),
            "avg_chars": round(total_chars / len(chunks), 1),
            "broken_ratio": round(broken_ratio(chunks), 3),
            "index_sec": round(index_sec, 2),
            "dense_recall@3": round(recall, 3),
            "longdoc_recall@3": round(long_recall, 3)}


# ---------- --self-test: 손계산과 대조 (GPU 없이) ----------
def self_test():
    """TODO(1), (2)를 작은 예와 덱 '지표 예제 표'의 표로 대조.

    입력: 없음
    반환: 없음 (값이 다르면 assert에서 멈춤)
    """
    docs = [{"doc_id": "D1", "kind": "rule", "title": "보안 규정", "text": "위반하면 계정 7 일 정지."},
            {"doc_id": "D2", "kind": "rule", "title": "연차 규정", "text": "연차는 5일까지 이월."}]
    golden = [
        {"qid": "a", "q": "정지 기간?", "gold": ["D1"], "answer": "7일", "type": "keyword"},
        {"qid": "b", "q": "이월 한도?", "gold": ["D9"], "answer": "5일", "type": "keyword"},
        {"qid": "c", "q": "이월 한도?", "gold": ["D2"], "answer": "9일", "type": "semantic"},
        {"qid": "d", "q": "매출은?", "gold": [], "answer": None, "type": "no_answer"}]
    report = validate_golden(golden, docs)              # TODO(1)
    print("[self-test] TODO(1)", report)
    # a: 띄어쓰기를 지우면 '7일'이 본문에 있음 → 문제 없음
    # b: D9는 없는 문서, c: '9일'은 D2에 없음 → 문제 2건
    assert len(report["problems"]) == 2, "문제는 b, c 두 건"
    assert report["problems"][0][0] == "b", "첫 문제는 b(없는 문서)"
    assert report["by_type"]["keyword"] == 2, "keyword 2문항"
    assert report["no_answer_ratio"] == 0.25, "무답 1 ÷ 4 = 0.25"
    # 덱 '지표 예제 표': Q1 1.0, Q2 0.5, Q3 0 → 평균 0.5
    ranked_lists = [["D12", "D40", "D03"], ["D19", "D05", "D22"], ["D02", "D07", "D09"]]
    table = [{"gold": ["D40"]}, {"gold": ["D19", "D10"]}, {"gold": ["D31"]}]
    recall = average_recall(ranked_lists, table, 3)     # TODO(2)
    print(f"[self-test] TODO(2) recall@3 평균 {recall:.3f} (손계산 0.5)")   # :.3f = 소수 셋째 자리
    assert abs(recall - 0.5) < 10 ** -9, "recall@3 평균은 (1.0 + 0.5 + 0) ÷ 3 = 0.5"
    print("[PASS] ex04 self-test")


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
    docs = rag.load_corpus_m7()                         # 기본 문서 + 부품 설명, 운영 지침
    golden = ax.load_json(ax.data_path("golden_m7.json"))
    report = validate_golden(golden, docs)              # TODO(1)
    log_report(report)
    rows = run_chunking(docs, answerable_items(golden))   # TODO(2)
    save_results(report, rows)
    debug_check(report, rows)


def setup_args():
    """실행 인자 읽기: --self-test (GPU 없이 손계산 대조만).

    입력: 없음
    반환: 실행 인자 (args.self_test)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def log_report(report):
    """골든셋 검사 결과를 화면에 출력.

    입력: report: validate_golden의 반환값
    반환: 없음
    """
    percent = report["no_answer_ratio"] * 100
    print(f"[골든셋] {report['n']}문항, 유형 {report['by_type']}, 무답 {percent:.0f}%")
    print(f"  검사 문제 {len(report['problems'])}건", report["problems"][:5])   # 앞 5건만


def run_chunking(docs, golden):
    """청킹 전략 5종을 차례로 재서 표를 만듦.

    입력
      docs: 문서 리스트
      golden: 답이 있는 문항 리스트
    반환: 행 dict의 리스트
    """
    rows = []
    for strategy in STRATEGIES:
        row = measure_strategy(strategy, docs, golden)   # TODO(2)
        rows.append(row)
        print(" ", row)
    columns = ["strategy", "n_chunks", "avg_chars", "broken_ratio", "index_sec",
               "dense_recall@3", "longdoc_recall@3"]
    print(ax.table_text(rows, columns))
    print("  (첫 전략 doc의 index_sec에는 임베딩 모델을 올리는 시간이 들어 있음)")
    print("→ 이후 실습은 sent200(문장 경계 유지, 잘림 0)을 기본 인덱스로 사용")
    return rows


def save_results(report, rows):
    """검사 결과와 전략 비교 표를 results/에 저장.

    입력
      report: validate_golden의 반환값
      rows: run_chunking의 반환값
    반환: 없음
    """
    ax.save_json(report, ax.result_path("ex04_golden_check.json"))
    ax.save_json(rows, ax.result_path("ex04_chunking.json"))


def debug_check(report, rows):
    """결과 확인 → [PASS] 출력.

    입력: report, rows (save_results와 같음)
    반환: 없음 (기준에 못 미치면 assert에서 멈춤)

    - 골든셋에 문제 0건, 무답 10% 이상
    - 문장 경계 청킹(sent200)은 잘림 0, recall@3이 고정 길이(fixed80)보다 낮지 않음
    """
    by_name = {}
    for row in rows:                                    # 전략 이름 → 행
        by_name[row["strategy"]] = row
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert len(report["problems"]) == 0, "골든셋 검사 문제가 0건이어야 함"
    assert report["no_answer_ratio"] >= 0.1, "무답 문항이 10% 이상이어야 함"
    assert by_name["sent200"]["broken_ratio"] == 0, "sent200은 문장 중간에서 자르지 않음"
    sent_recall = by_name["sent200"]["dense_recall@3"]
    assert sent_recall >= by_name["fixed80"]["dense_recall@3"], "sent200 recall@3 ≥ fixed80"
    assert sent_recall >= 0.8, "sent200 dense recall@3이 0.8 이상이어야 함"
    print("[PASS] ex04")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
