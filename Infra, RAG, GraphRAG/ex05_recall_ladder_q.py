"""ex05 검색 사다리: 벡터 → BM25 → 하이브리드(RRF) → 리랭커 단계별 recall (M7 실습 2)

학습 목표
- 검색 방법 6단을 같은 골든셋(답이 있는 82문항)으로 재서 비교
  - ① dense(bge-m3)
  - ② BM25(공백 분리)
  - ③ BM25(kiwi 형태소)
  - ④ hybrid = RRF(dense, BM25 kiwi)
  - ⑤ hybrid → 리랭커(bge-reranker-v2-m3, 후보 20개를 다시 채점)
  - ⑥ dense → 리랭커
- RRF 점수 = 검색기마다 1 ÷ (c + 순위)를 구해 더한 값 (c = 60)
- 지표: recall@1, @3, @5, MRR, 질문 유형별(keyword, semantic, mixed, code, longdoc) recall@3, 질문당 지연(ms)

TODO (q에서 비우는 함수 2개, 색인, 검색, 리랭커, 평균, 그래프, 저장, 검증은 제공)
- TODO(1) rrf_scores: 순위 목록 여러 개를 RRF 점수로 합침
- TODO(2) reciprocal_rank: 첫 정답 문서 순위의 역수(RR) 계산
- --self-test는 TODO(1), (2)만 씀 → GPU 없이 덱의 손계산 표와 먼저 대조

- 기호
  dense: 임베딩 벡터로 찾는 검색 (bge-m3)
  BM25: 단어 일치로 찾는 키워드 검색
  kiwi: 한국어 형태소 분석기 (조사를 떼고 낱말만 남김)
  RRF: 순위만으로 여러 검색 결과를 합치는 방법 (Reciprocal Rank Fusion)
  c: RRF 식의 상수, 순위 차이를 완만하게 만듦 (60)
  hybrid: dense와 BM25(kiwi)를 RRF로 합친 검색
  리랭커: 질문과 청크를 함께 읽고 관련도를 다시 채점하는 모델 (cross-encoder)
  후보: 1단계 검색이 고른 청크 20개 (CAND_K)
  recall@k: 상위 k 안의 정답 문서 수 ÷ 정답 문서 수
  RR: 1 ÷ 첫 정답 문서 순위 (없으면 0)
  MRR: 문항별 RR의 평균
  r@1, r@3, r@5: recall@1, @3, @5
  kw, sem, mix: keyword, semantic, mixed 유형
  code: 부품 번호(HP-5883 등)를 그대로 묻는 유형
  long: 긴 운영 지침 문서 안의 한 문장을 묻는 유형 (longdoc)
  ms: 밀리초 (1/1000초)
실행: pyc ex05_recall_ladder_q.py   (임베딩, 리랭커 모델을 GPU에 올림)
      pyc ex05_recall_ladder_q.py --self-test   (GPU 없이 손계산 대조)
산출: results/ex05_recall_ladder.json, results/ex05_recall_ladder.png
"""

import argparse
import time

import matplotlib
import matplotlib.pyplot as plt

import axlab_common as ax
import rag_common as rag

matplotlib.use("Agg")   # 화면 없이 그림 파일만 만듦

CAND_K = 20      # 1단계 후보 수 (넓게)
RRF_C = 60       # RRF 상수 (원 논문 기본값)
METHODS = ["①dense", "②bm25_ws", "③bm25_kiwi", "④hybrid_rrf", "⑤hybrid+rerank", "⑥dense+rerank"]
TYPES = ["keyword", "semantic", "mixed", "code", "longdoc"]   # 유형별 recall@3을 볼 질문 유형


def rrf_scores(rankings, c):
    """순위 목록 여러 개를 RRF 점수로 합침.

    입력
      rankings: 순위 목록의 리스트, 순위 목록 = 청크 번호의 리스트 (1위부터)
                예: [[dense 1위, dense 2위, …], [BM25 1위, BM25 2위, …]]
      c: RRF 상수
    반환: 청크 번호 → RRF 점수 dict (처음 나온 순서대로 키가 들어감)
    """
    # TODO(1): 검색기 목록마다 1 ÷ (c + 순위)를 청크 점수에 더함
    #   힌트: rankings = 순위 목록의 리스트, 순위 목록 = 청크 번호의 리스트 (1위부터)
    #         예) rankings = [["A", "B", "D"], ["C", "D", "A"]]        ← dense 목록, BM25 목록
    #         A는 dense 1위, BM25 3위 → c = 60이면 1 ÷ 61 + 1 ÷ 63 ≈ 0.0323
    #   힌트: ① scores를 빈 dict로 둠                                  ← 청크 번호 → 누적 점수
    #         ② 바깥 루프: for ranking in rankings:                    ← 검색기 목록 하나씩 (dense → BM25)
    #         ③ 안쪽 루프: for position in range(len(ranking)):        ← position = 자리 0, 1, 2, …
    #         ④ 안쪽 루프 안: index에 ranking[position]을 넣음           ← 청크 번호
    #                         rank에 position + 1을 넣음                ← 자리는 0부터, 순위는 1부터
    #                         index가 scores에 없으면 scores[index]에 0.0을 넣음
    #                         scores[index]에 1.0 / (c + rank)를 더함
    #         ⑤ 루프가 끝나면 scores를 return
    #   힌트: 점수가 아닌 순위만 쓰므로 점수 단위가 다른 dense와 BM25도 합칠 수 있음
    #   힌트: --self-test가 덱 'RRF ③ BM25 항 쌓기'와 대조
    #         A 0.0323, D 0.0320, C 0.0164, B 0.0161
    scores = {}
    for ranking in rankings:   # 검색기 목록 하나씩
        for position in range(len(ranking)):
            index = ranking[position]
            rank = position + 1   # 자리는 0부터, 순위는 1부터
            if index not in scores:
                scores[index] = 0.0
            scores[index] = scores[index] + 1.0 / (c + rank)
    return scores


def reciprocal_rank(ranked_docs, gold):
    """RR = 1 ÷ 첫 정답 문서의 순위, 정답이 순위에 없으면 0.

    입력
      ranked_docs: 문서 번호의 리스트 (1위부터)
      gold: 정답 문서 번호의 리스트
    반환: 0 ~ 1 사이 실수 (1위 1.0, 2위 0.5, 3위 0.33)
    """
    # TODO(2): 위에서부터 보다가 처음 만난 정답 문서의 순위로 1 ÷ 순위
    #   힌트: ranked_docs = 문서 번호의 리스트 (1위부터, 예: ["D12", "D40", "D03"])
    #         gold = 정답 문서 번호의 리스트 (예: ["D40"])
    #         위 예는 첫 정답 문서 D40이 2위 → RR = 1 ÷ 2 = 0.5
    #   힌트: ① 루프 틀: for position in range(len(ranked_docs)):     ← position = 자리 0, 1, 2, …
    #         ② 루프 안: ranked_docs[position]이 gold 안에 있으면(in)
    #                    1.0 / (position + 1)을 return                 ← 순위 = 자리 + 1
    #         ③ 루프가 끝날 때까지 return하지 못했다면 0.0을 return        ← 정답 문서가 순위에 없음
    #   힌트: 처음 만난 정답 문서에서 바로 return → 그 뒤의 정답 문서는 보지 않음
    #   힌트: 1위 1.0, 2위 0.5, 3위 0.33, 없으면 0
    #         --self-test가 덱 '지표 예제 표'와 대조 (RR 0.5, 1.0, 0 → MRR 0.5)
    for position in range(len(ranked_docs)):
        if ranked_docs[position] in gold:
            return 1.0 / (position + 1)   # 처음 만난 정답에서 바로 끝
    return 0.0


def top_from_scores(scores, k):
    """점수 dict에서 점수가 큰 순으로 k개를 고름 (동률이면 먼저 들어간 청크가 앞).

    입력
      scores: 청크 번호 → 점수 dict
      k: 고를 개수
    반환: hit의 리스트, hit = {"index": 청크 번호, "score": 점수}
    """
    remaining = []
    for index in scores:                        # 처음 나온 순서대로
        remaining.append(index)
    hits = []
    while len(hits) < k and len(remaining) > 0:
        best = remaining[0]
        for index in remaining:                 # 남은 것 중 가장 큰 점수 찾기
            if scores[index] > scores[best]:    # 더 클 때만 바꿈 → 동률이면 앞의 것 유지
                best = index
        hits.append({"index": best, "score": scores[best]})
        remaining.remove(best)
    return hits


def hybrid_search(question, indexes):
    """dense와 BM25(kiwi) 순위를 RRF로 합쳐 후보 CAND_K개를 고름.

    입력
      question: 질문
      indexes: setup_indexes()가 만든 색인 dict
    반환: hit의 리스트 (점수 = RRF 점수)
    """
    dense_hits = rag.vector_search(indexes["vector"], question, CAND_K)
    bm25_hits = rag.bm25_search(indexes["bm25_kiwi"], question, CAND_K)
    rankings = [rag.hit_indexes(dense_hits), rag.hit_indexes(bm25_hits)]
    scores = rrf_scores(rankings, RRF_C)        # TODO(1)
    return top_from_scores(scores, CAND_K)


def run_search(method, question, indexes):
    """검색 방법 이름에 맞는 검색을 함.

    입력
      method: METHODS 가운데 하나
      question: 질문
      indexes: 색인 dict
    반환: hit의 리스트 (점수 큰 순)
    """
    chunks = indexes["chunks"]
    if method == "①dense":
        return rag.vector_search(indexes["vector"], question, CAND_K)
    if method == "②bm25_ws":
        return rag.bm25_search(indexes["bm25_ws"], question, CAND_K)
    if method == "③bm25_kiwi":
        return rag.bm25_search(indexes["bm25_kiwi"], question, CAND_K)
    if method == "④hybrid_rrf":
        return hybrid_search(question, indexes)   # TODO(1)
    if method == "⑤hybrid+rerank":
        candidates = rag.hit_indexes(hybrid_search(question, indexes))   # TODO(1)
        return rag.rerank(question, candidates, chunks, CAND_K)   # 후보 20개 순서만 바꿈
    dense_hits = rag.vector_search(indexes["vector"], question, CAND_K)   # ⑥dense+rerank
    return rag.rerank(question, rag.hit_indexes(dense_hits), chunks, CAND_K)


def average(rows, key, digits):
    """행 리스트에서 key 값의 평균을 digits 자리로 반올림.

    입력
      rows: 행 dict의 리스트
      key: 평균 낼 키
      digits: 소수 자리 수
    반환: 평균 (반올림한 실수)
    """
    total = 0.0
    for row in rows:
        total = total + row[key]
    return round(total / len(rows), digits)


def evaluate(method, golden, indexes):
    """검색 방법 하나로 모든 질문을 검색해 질문별 지표와 평균을 구함.

    입력
      method: 검색 방법 이름
      golden: 답이 있는 문항 리스트
      indexes: 색인 dict
    반환: {"summary": 평균 행 dict, "rows": 질문별 행 리스트}
    """
    run_search(method, golden[0]["q"], indexes)     # 예열 (모델을 처음 올리는 시간은 빼려고)
    rows = []
    for item in golden:
        start = time.perf_counter()
        hits = run_search(method, item["q"], indexes)
        ms = (time.perf_counter() - start) * 1000
        ranked = rag.doc_ranking(rag.hit_indexes(hits), indexes["chunks"])   # 청크 → 문서 순위
        row = {"qid": item["qid"], "type": item["type"], "ms": ms, "rank_docs": ranked[:5]}
        row["r@1"] = rag.recall_at_k(ranked, item["gold"], 1)
        row["r@3"] = rag.recall_at_k(ranked, item["gold"], 3)
        row["r@5"] = rag.recall_at_k(ranked, item["gold"], 5)
        row["mrr"] = reciprocal_rank(ranked, item["gold"])      # TODO(2), 질문 하나의 RR
        rows.append(row)
    summary = {"method": method}
    for key in ["r@1", "r@3", "r@5", "mrr"]:        # 평균 행 (MRR = RR의 평균)
        summary[key] = average(rows, key, 3)
    summary["ms_per_q"] = average(rows, "ms", 1)
    for kind in TYPES:                              # 질문 유형별 recall@3
        subset = []
        for row in rows:
            if row["type"] == kind:
                subset.append(row)
        summary["r@3_" + kind] = average(subset, "r@3", 3)
    return {"summary": summary, "rows": rows}


# ---------- --self-test: 손계산과 대조 (GPU 없이) ----------
def self_test():
    """TODO(1)은 덱 'RRF ③ BM25 항 쌓기'의 A, B, C, D 예,
    TODO(2)는 덱 '지표 예제 표'와 대조.

    입력: 없음
    반환: 없음 (값이 다르면 assert에서 멈춤)
    """
    dense = ["A", "B", "D"]                     # dense 순위: A 1위, B 2위, D 3위
    bm25 = ["C", "D", "A"]                      # BM25 순위: C 1위, D 2위, A 3위
    scores = rrf_scores([dense, bm25], 60)      # TODO(1)
    print("[self-test] TODO(1) c = 60", scores)
    assert abs(scores["A"] - (1 / 61 + 1 / 63)) < 10 ** -9, "A = 1/61 + 1/63 ≈ 0.0323"
    assert abs(scores["D"] - (1 / 63 + 1 / 62)) < 10 ** -9, "D = 1/63 + 1/62 ≈ 0.0320"
    assert abs(scores["C"] - 1 / 61) < 10 ** -9, "C = 1/61 ≈ 0.0164 (BM25 1위만)"
    order = rag.hit_indexes(top_from_scores(scores, 4))
    assert order == ["A", "D", "C", "B"], "합친 순위 A > D > C > B"
    ranked_lists = [["D12", "D40", "D03"], ["D19", "D05", "D22"], ["D02", "D07", "D09"]]
    golds = [["D40"], ["D19", "D10"], ["D31"]]
    total = 0.0
    for j in range(3):
        total = total + reciprocal_rank(ranked_lists[j], golds[j])   # TODO(2)
    mrr = total / 3
    print(f"[self-test] TODO(2) MRR {mrr:.3f} (손계산 (0.5 + 1.0 + 0) ÷ 3 = 0.5)")
    assert abs(mrr - 0.5) < 10 ** -9, "MRR = 0.5"
    print("[PASS] ex05 self-test")


# ---------- wrapper 이름표 ----------
# 실제 동작
#   setup_: 준비
#   run_: 실행
#   save_: 저장
# 디버깅, 로그, 시각화
#   debug_: 검증
#   log_: 화면 출력
#   viz_: 그래프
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
    print(f"청크 {len(indexes['chunks'])}개, 질문 {len(golden)}개")
    results = run_ladder(golden, indexes)           # TODO(1), (2)
    misses = log_misses(results["detail"]["⑤hybrid+rerank"])
    save_results(results)
    viz_ladder(results["summaries"])
    debug_check(results, golden, indexes, misses)


def setup_args():
    """실행 인자 읽기: --self-test (GPU 없이 손계산 대조만).

    입력: 없음
    반환: 실행 인자 (args.self_test)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def setup_golden():
    """골든셋에서 무답 문항을 뺀 82문항을 읽음.

    입력: 없음
    반환: 문항 dict의 리스트
    """
    golden = []
    for item in ax.load_json(ax.data_path("golden_m7.json")):
        if item["type"] != "no_answer":
            golden.append(item)
    return golden


def setup_indexes():
    """기본 문서 80건과 추가 문서 2404건(부품 설명 2400건, 운영 지침 4건)을 sent200 청크로 나눠
    벡터 색인, BM25 색인 두 가지(공백 분리, kiwi)를 만듦.

    입력: 없음
    반환: {"chunks", "vector", "bm25_ws", "bm25_kiwi"}
    """
    chunks = rag.build_chunks(rag.load_corpus_m7(), "sent200")
    return {"chunks": chunks,
            "vector": rag.build_vector_index(chunks),
            "bm25_ws": rag.build_bm25_index(chunks, rag.tok_whitespace),
            "bm25_kiwi": rag.build_bm25_index(chunks, rag.tok_kiwi)}


def run_ladder(golden, indexes):
    """검색 방법 6단을 차례로 평가하고 한 줄씩 출력.

    입력
      golden: 답이 있는 문항 리스트
      indexes: 색인 dict
    반환: {"summaries": 평균 행 리스트, "detail": 방법 이름 → 질문별 행 리스트}
    """
    summaries = []
    detail = {}
    for method in METHODS:
        result = evaluate(method, golden, indexes)      # TODO(1), (2)
        summary = result["summary"]
        summaries.append(summary)
        detail[method] = result["rows"]
        # {method:16s}: 16칸에 맞춤, {x:.3f}: 소수 셋째 자리
        line = f"  {method:16s} r@1={summary['r@1']:.3f} r@3={summary['r@3']:.3f}"
        line = line + f" r@5={summary['r@5']:.3f} MRR={summary['mrr']:.3f}"
        line = line + f" | kw={summary['r@3_keyword']:.2f} sem={summary['r@3_semantic']:.2f}"
        line = line + f" mix={summary['r@3_mixed']:.2f} code={summary['r@3_code']:.2f}"
        line = line + f" long={summary['r@3_longdoc']:.2f} | {summary['ms_per_q']}ms"
        print(line)
    return {"summaries": summaries, "detail": detail}


def log_misses(rows):
    """⑤hybrid+rerank에서도 recall@3이 0인 질문을 출력 (골든셋, 청킹을 다시 볼 대상).

    입력: rows: ⑤의 질문별 행 리스트
    반환: 놓친 질문 리스트, 항목 = [qid, 상위 3문서]
    """
    misses = []
    for row in rows:
        if row["r@3"] == 0:
            misses.append([row["qid"], row["rank_docs"][:3]])
    print("⑤에서도 놓친 질문:", misses)
    return misses


def save_results(results):
    """평균 행과 질문별 행을 results/ex05_recall_ladder.json으로 저장.

    입력: results: run_ladder의 반환값
    반환: 없음
    """
    out = {"summary": results["summaries"], "detail": results["detail"]}
    ax.save_json(out, ax.result_path("ex05_recall_ladder.json"))


def viz_ladder(summaries):
    """방법마다 r@1, r@3, MRR 막대 3개를 나란히 그려 results/ex05_recall_ladder.png로 저장.

    입력: summaries: 평균 행 리스트
    반환: 없음
    """
    rag.set_korean_font(plt)                    # 한글 글꼴 (①~⑥ 표시)
    figure = plt.figure(figsize=(9, 4.2))
    axes = figure.add_subplot(1, 1, 1)
    width = 0.25                                # 막대 폭
    keys = ["r@1", "r@3", "mrr"]
    for j in range(len(keys)):
        positions = []
        heights = []
        for i in range(len(summaries)):         # 지표마다 막대를 width만큼 옆으로 옮김
            positions.append(i + (j - 1) * width)
            heights.append(summaries[i][keys[j]])
        axes.bar(positions, heights, width, label=keys[j])
    names = []
    for summary in summaries:
        names.append(summary["method"])
    axes.set_xticks(range(len(names)))
    axes.set_xticklabels(names, fontsize=9)
    axes.set_ylim(0, 1.05)
    axes.legend()
    axes.set_title("Recall ladder (82 answerable Qs, 2484 docs)")
    figure.tight_layout()
    figure.savefig(ax.result_path("ex05_recall_ladder.png"), dpi=150)
    print("그림:", ax.result_path("ex05_recall_ladder.png"))


def debug_check(results, golden, indexes, misses):
    """결과 확인 → [PASS] 출력.

    입력
      results: run_ladder의 반환값
      golden: 답이 있는 문항 리스트
      indexes: 색인 dict
      misses: log_misses의 반환값
    반환: 없음 (기준에 못 미치면 assert에서 멈춤)

    - TODO(1)이 rag.rrf와 같은 순위를 내는지 (질문 82개 모두)
    - TODO(2)로 낸 MRR이 rag.mrr로 낸 값과 같은지
    - kiwi 형태소 BM25가 공백 분리 BM25보다 recall@3이 낮지 않은지
    - 하이브리드(④)가 dense(①)보다 recall@3이 낮지 않은지
      (부품 번호처럼 글자가 정확히 맞아야 하는 질문은 BM25가 찾아 줌)
    - 리랭커(⑤)가 RRF 후보(④)보다 recall@3이 낮지 않은지
    """
    same = 0
    for item in golden:
        mine = rag.hit_indexes(hybrid_search(item["q"], indexes))
        dense_hits = rag.vector_search(indexes["vector"], item["q"], CAND_K)
        bm25_hits = rag.bm25_search(indexes["bm25_kiwi"], item["q"], CAND_K)
        rankings = [rag.hit_indexes(dense_hits), rag.hit_indexes(bm25_hits)]
        library = rag.hit_indexes(rag.rrf(rankings, RRF_C, CAND_K))
        if mine == library:
            same = same + 1
    print(f"RRF 순위 rag.rrf와 같음 {same}/{len(golden)}")
    by_name = {}
    for summary in results["summaries"]:
        by_name[summary["method"]] = summary
    rows = results["detail"]["⑤hybrid+rerank"]
    same_rr = 0
    for j in range(len(golden)):                # rows와 golden은 같은 순서
        mine_rr = reciprocal_rank(rows[j]["rank_docs"], golden[j]["gold"])   # TODO(2)
        library_rr = rag.mrr(rows[j]["rank_docs"], golden[j]["gold"])
        if abs(mine_rr - library_rr) < 10 ** -9:
            same_rr = same_rr + 1
    print(f"RR rag.mrr와 같음 {same_rr}/{len(golden)}")
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert same == len(golden), "RRF 순위가 rag.rrf와 같아야 함"
    assert same_rr == len(golden), "RR이 rag.mrr와 같아야 함"
    kiwi_recall = by_name["③bm25_kiwi"]["r@3"]
    assert kiwi_recall >= by_name["②bm25_ws"]["r@3"], "형태소 BM25 r@3 ≥ 공백 BM25 r@3"
    assert by_name["④hybrid_rrf"]["r@3"] >= by_name["①dense"]["r@3"], "④ r@3 ≥ ① r@3"
    assert by_name["⑤hybrid+rerank"]["r@3"] >= by_name["④hybrid_rrf"]["r@3"], "⑤ r@3 ≥ ④ r@3"
    assert len(misses) <= 3, "⑤에서도 놓친 질문이 3개 이하"
    print("[PASS] ex05")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
