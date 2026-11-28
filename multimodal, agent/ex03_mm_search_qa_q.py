"""ex03 멀티모달 문서 검색과 질의응답: 검색 → 생성 2단 경로와 실패의 3분할 (M9 실습 3)

학습 목표
- 쪽별 글(ex02 산출물: 글자층 우선, 없으면 OCR)에 표와 차트 쪽은 VLM 요약을 덧붙여 BM25로 색인
- retrieval 20문항으로 recall@1, recall@3을 잼 (정답 쪽은 골든셋에 있음)
- 1위 쪽 이미지와 질문을 VLM에 보내 답을 만들고, 정답 문자열이 답 안에 있는지로 채점 (E2E)
- 틀린 문항을 파싱, 검색, 생성 실패로 나눠 어디를 고쳐야 하는지 숫자로 봄
- MaxSim 점수 식을 덱의 손계산 예로 확인 (멀티벡터 검색의 점수 매기기)
- 덱 '실패의 3분할 진단', 'ColPali late interaction 3단계'와 맞춰 봄

TODO (q에서 비우는 함수 3개, 색인 만들기, 검색, VLM 요약과 답 생성, 저장은 제공)
- TODO(1) evaluate_retrieval: 질문마다 검색해 순위와 recall@1, recall@3 적중 여부를 기록
- TODO(2) classify_failure: 문항 하나를 ok, 생성, 검색, 파싱 실패 가운데 하나로 나눔
- TODO(3) maxsim_score: 닮은 정도 표에서 행마다 가장 큰 값을 골라 더함
- --self-test는 TODO(1)~(3)만 씀 → GPU 없이 손계산과 먼저 대조

- 기호
  BM25: 질문 단어가 쪽 글에 얼마나 나오는지로 점수를 매기는 검색 방식
  색인 글(index_text): 검색에 쓰는 쪽 글 (글자층 + OCR + VLM 요약)
  VLM 요약: 차트나 스캔 쪽 이미지를 VLM이 글로 설명한 것
  recall@k: 정답 쪽이 상위 k개 안에 든 문항 수 ÷ 문항 수
  k, TOPK: 상위 몇 쪽까지 볼지 (3)
  r1, r3: 정답 쪽이 1위인지, 상위 3개 안인지 (True / False)
  E2E: 검색부터 답까지 이어서 맞혔는지 (End to End)
  내용어: 질문에서 불용어를 뺀 단어
  불용어: what, the, is처럼 어느 쪽에나 나오는 단어
  cover: 질문 내용어 가운데 정답 쪽 색인 글에 든 비율
  MaxSim: 질의 토큰마다 가장 닮은 패치 하나의 유사도를 골라 모두 더한 쪽 점수
  패치: 쪽 이미지를 잘게 나눈 조각 (조각마다 벡터 하나)
  N_q: 질의 하나의 토큰 벡터 수
  N_d: 쪽 하나의 패치 벡터 수
실행: pyc ex03_mm_search_qa_q.py   (llama-server를 켜서 GPU 사용)
      pyc ex03_mm_search_qa_q.py --no-summary   (VLM 요약 없이 색인, 요약 효과 비교)
      pyc ex03_mm_search_qa_q.py --self-test   (GPU 없이 손계산 대조)
산출: results/ex03_search_qa.json, results/ex03_page_index.json (M10 검색 도구의 색인 원본)
"""

import argparse
import os

import axlab_common as ax
import mm_common as mm
import serving_utils

TOPK = 3                # 상위 몇 쪽까지 볼지
WEAK_WORDS = 12         # 글자층의 3글자 이상 단어가 이보다 적으면 차트, 스캔 쪽으로 봄
COVER_LIMIT = 0.5       # 내용어가 이 비율 이상 정답 쪽에 있으면 '검색 실패', 아니면 '파싱 실패'
SUMMARY_EDGE = 896      # VLM 요약에 쓰는 쪽 이미지의 긴 변 (px)
ANSWER_EDGE = 1024      # 답 생성에 쓰는 쪽 이미지의 긴 변 (px)
SUMMARY_MAX_TOKENS = 96
ANSWER_MAX_TOKENS = 24
SUMMARY_PROMPT = ("Describe this document page for a search index in 2 sentences: its title, "
                  "what kind of content it has (table/chart/text), and the key labels and values "
                  "you can read.")
ANSWER_SUFFIX = " Answer briefly with the value only."
STOP_WORDS = ["what", "which", "how", "many", "much", "does", "the", "is", "of", "in", "a", "an",
              "was", "were", "there", "to", "should", "i", "call", "kept", "long", "time", "had",
              "need"]


def evaluate_retrieval(index, items, k):
    """질문마다 검색해 쪽 순위와 recall@1, recall@k 적중 여부를 기록.

    입력
      index: mm.build_page_index가 만든 색인
      items: retrieval 문항 dict의 리스트 (키 q, page, a)
      k: 상위 몇 쪽까지 볼지
    반환: 행 dict의 리스트
      q: 질문, gold_page: 정답 쪽, gold: 정답 후보, ranked: 상위 k쪽 번호(1위부터)
      r1: 정답 쪽이 1위인지, r3: 정답 쪽이 상위 k 안에 있는지
    """
    # TODO(1): 검색 순위 → r1(1위가 정답 쪽), r3(상위 k 안에 정답 쪽)
    #   힌트: items = retrieval 문항 dict의 리스트
    #         item["q"] = 질문
    #         item["page"] = 정답 쪽 번호
    #         item["a"] = 정답 후보 리스트
    #         예) {"q": "How long is the battery warranty?", "page": 1, "a": ["18"]}
    #   힌트: mm.search_pages(index, 질문, k) = 점수 높은 순으로 k쪽을 담은 결과 dict의 리스트
    #         result["page"] = 쪽 번호 (1부터)
    #   힌트: ① 문항별 기록을 담을 빈 리스트를 만듦
    #         ② items의 문항을 하나씩 돌며 ③을 함
    #         ③ mm.search_pages에 색인, 그 문항의 질문, k를 넘겨 검색함
    #            검색 결과에서 쪽 번호만 순위대로 모아 리스트를 만듦
    #            기록 리스트에 키가 q, gold_page, gold, ranked, r1, r3인 dict를 덧붙임
    #         ④ 다 돌면 기록 리스트를 return
    #   힌트: ③에서 덧붙이는 dict의 값 (키 이름은 글자 그대로)
    #         q는 문항의 질문, gold_page는 문항의 정답 쪽 번호(page), gold는 정답 후보(a)
    #         ranked는 순위대로 모은 쪽 번호 리스트
    #         r1은 1위 쪽이 정답 쪽과 같은지 (True, False)
    #         r3은 정답 쪽이 순위 리스트 안에 있는지 (True, False)
    #   힌트: pyc ex03_mm_search_qa_q.py --self-test가 ranked [1, ...], [3, ...]을 출력
    #         옵션 없이 pyc ex03_mm_search_qa_q.py를 실행하면 [2]에서 recall@1, recall@3이 나옴
    rows = []
    for item in items:
        results = mm.search_pages(index, item["q"], k)
        ranked = []
        for result in results:   # 쪽 번호만 순위대로
            ranked.append(result["page"])
        rows.append({"q": item["q"], "gold_page": item["page"], "gold": item["a"],
                     "ranked": ranked,
                     "r1": ranked[0] == item["page"],    # 1위가 정답 쪽
                     "r3": item["page"] in ranked})      # 상위 k 안에 정답 쪽
    return rows


def classify_failure(row, gold_text):
    """문항 하나를 ok, generation(생성), retrieval(검색), parse(파싱) 실패 가운데 하나로 나눔.

    입력
      row: 문항 기록 dict (키 q, r1, e2e)
      gold_text: 정답 쪽의 색인 글
    반환: dict
      failure: "ok", "generation", "retrieval", "parse" 중 하나
      cover: 질문 내용어 가운데 정답 쪽 색인 글에 든 비율 (1위가 정답 쪽이면 None)
    - 생성 실패: 1위가 정답 쪽인데 답이 틀림
    - 검색 실패: 1위가 정답 쪽이 아니고, 정답 쪽 색인 글에 내용어가 절반 이상 있음 (순위가 밀림)
    - 파싱 실패: 1위가 정답 쪽이 아니고, 정답 쪽 색인 글에 내용어가 거의 없음 (글로 안 들어감)
    - 검색은 틀렸는데 우연히 답이 맞은 문항도 ok로 세지 않음
    """
    # TODO(2): 실패의 3분할 (파싱, 검색, 생성)
    #   힌트: row = 문항 기록 dict
    #         row["q"] = 질문
    #         row["r1"] = 검색 1위가 정답 쪽인지 (True, False)
    #         row["e2e"] = 답이 맞았는지 (True, False)
    #         gold_text = 정답 쪽의 색인 글
    #         COVER_LIMIT = 검색 실패와 파싱 실패를 가르는 비율 (0.5)
    #         content_terms(질문) = 질문에서 불용어를 뺀 소문자 단어(내용어) 리스트 (제공 함수)
    #           예) "How much VRAM does Atlas-L need?" → ["vram", "atlas-l"]
    #         글.lower() = 영문을 모두 소문자로 바꾼 새 글 (원래 글은 그대로 남음, 예: "Atlas-L VRAM" → "atlas-l vram")
    #   힌트: ① r1과 e2e가 모두 참이면 failure "ok", cover None인 dict를 return
    #            ← 정답 쪽을 찾고 답도 맞음
    #         ② r1만 참이면 failure "generation", cover None인 dict를 return
    #            ← 정답 쪽을 찾았는데 답이 틀림
    #   힌트: ③ 여기까지 왔으면 1위가 정답 쪽이 아님 → 질문 내용어가 정답 쪽 색인 글에 든 비율을 구함
    #            content_terms로 질문(row의 q)의 내용어를 얻음
    #            정답 쪽 색인 글을 소문자로 바꿈 (내용어가 소문자이기 때문)
    #            내용어마다 그 글 안에 들어 있는지 보고 든 개수를 셈
    #            비율 = 든 개수 ÷ 내용어 수 (내용어가 없으면 0으로 나누지 않게 1로 나눔)
    #   힌트: ④ 비율이 COVER_LIMIT 이상이면 failure "retrieval", cover는 그 비율인 dict를 return
    #            ← 색인은 됐는데 순위가 밀림
    #            아니면 failure "parse", cover는 그 비율인 dict를 return
    #            ← 애초에 글로 들어가지 않음
    #         dict 키 failure, cover와 값 "ok", "generation", "retrieval", "parse"는 글자 그대로 씀
    #   힌트: 검색은 틀렸는데 우연히 답이 맞은 문항(r1이 False, e2e가 True)도 ok로 세지 않음
    #         r1이 False면 ①, ②에 걸리지 않고 ③으로 넘어감
    #   힌트: --self-test가 ['ok', 'generation', 'retrieval', 'parse']를 출력
    #         내용어 vram, atlas-l이 정답 쪽 글 "Atlas-L VRAM 19.8"에는 2/2 → retrieval
    #         정답 쪽 글 "Quarterly revenue"에는 0/2 → parse
    if row["r1"] and row["e2e"]:
        return {"failure": "ok", "cover": None}
    if row["r1"]:   # 정답 쪽을 찾았는데 답이 틀림
        return {"failure": "generation", "cover": None}

    # 1위가 정답 쪽이 아님 → 정답 쪽 글에 질문 내용어가 얼마나 있나
    terms = content_terms(row["q"])
    text = gold_text.lower()
    found = 0
    for term in terms:
        if term in text:
            found = found + 1
    cover = found / max(len(terms), 1)   # 내용어가 없으면 1로 나눔
    if cover >= COVER_LIMIT:
        return {"failure": "retrieval", "cover": cover}   # 색인은 됐는데 순위가 밀림
    return {"failure": "parse", "cover": cover}           # 글로 들어가지 않음


def maxsim_score(similarity):
    """MaxSim 점수 = 질의 토큰(행)마다 가장 큰 유사도를 골라 모두 더한 값.

    입력: similarity: 닮은 정도 표, 행 = 질의 토큰, 칸 = 쪽의 패치 (N_q × N_d)
    반환: 쪽 점수 (실수)
    """
    # TODO(3): 행마다 최댓값(짝 고르기) → 모두 더함(모으기)
    #   힌트: similarity = 닮은 정도 표 (리스트의 리스트, N_q × N_d)
    #         행 = 질의 토큰 하나
    #         칸 = 쪽의 패치 하나
    #         예) 행 [0.12, 0.08, 0.71, 0.20, 0.05, 0.10]의 최댓값은 0.71
    #   힌트: ① 점수 합을 0.0에서 시작함
    #         ② similarity의 행(질의 토큰)을 하나씩 돌며 아래를 함
    #         ③ 그 행의 최댓값을 합에 더함 (가장 닮은 패치 하나의 값만 씀)
    #         ④ 다 돌면 합을 return
    #   힌트: 질의 토큰마다 가장 닮은 패치 하나만 골라 더함 → 나머지 패치의 값은 점수에 들어가지 않음
    #   힌트: --self-test에서 페이지 A MaxSim 1.97이 나옴 (.71 + .68 + .58)
    total = 0.0
    for row in similarity:   # 질의 토큰 하나씩
        total = total + max(row)   # 가장 닮은 패치 하나만
    return total


# ---------- 제공: 색인, 검색, 생성 ----------
def content_terms(question):
    """질문을 소문자 단어로 나누고 불용어를 뺌.

    입력: question: 질문 글
    반환: 내용어 리스트 (예: "How much VRAM does Atlas-L need?" → ["vram", "atlas-l"])
    """
    terms = []
    for word in mm.query_terms(question):
        if word not in STOP_WORDS:
            terms.append(word)
    return terms


def load_base_pages():
    """ex02가 저장한 쪽별 글을 읽음, 없으면 안내하고 끝냄.

    입력: 없음
    반환: 쪽 dict의 리스트 (page, index_text)
    """
    path = ax.result_path("ex02_page_texts.json")
    if os.path.exists(path):
        return ax.load_json(path)["pages"]
    print("  [안내] results/ex02_page_texts.json 없음 → ex02_ocr_vs_vlm_q.py를 먼저 실행")
    raise SystemExit(1)   # 프로그램을 여기서 끝냄(종료 코드 1)


def build_index_pages(base_url, use_summary):
    """쪽별 색인 글을 만듦: ex02의 글 + (차트, 스캔 쪽은) VLM 요약.

    입력
      base_url: 서버 주소 (use_summary가 False면 쓰지 않음)
      use_summary: True면 글자층이 약한 쪽에 VLM 요약을 덧붙임
    반환: 쪽 dict의 리스트 (page, index_text)
    """
    pages = []
    for base in load_base_pages():
        page = base["page"]
        words = mm.long_words(mm.text_layer(page))
        weak = len(words) < WEAK_WORDS             # 차트, 스캔 쪽: 글자층에 문장이 거의 없음
        summary = ""
        if use_summary and weak:
            image = mm.render_page(page, SUMMARY_EDGE)
            messages = mm.image_message(image, SUMMARY_PROMPT)
            summary = serving_utils.chat(base_url, messages, SUMMARY_MAX_TOKENS, 0.0)["text"]
        text = base["index_text"] + "\n" + summary
        pages.append({"page": page, "index_text": text.strip()})
    return pages


def recall(rows, key):
    """recall = 적중한 문항 수 ÷ 문항 수.

    입력
      rows: evaluate_retrieval의 행 리스트
      key: "r1" 또는 "r3"
    반환: 0 ~ 1 사이 실수
    """
    n_hit = 0
    for row in rows:
        if row[key]:
            n_hit = n_hit + 1
    return n_hit / len(rows)


def answer_rows(base_url, rows):
    """1위 쪽 이미지와 질문을 VLM에 보내 답을 만들고 채점.

    입력
      base_url: 서버 주소
      rows: evaluate_retrieval의 행 리스트
    반환: 없음 (행마다 answer, e2e를 채움)
    """
    for row in rows:
        top1 = row["ranked"][0]
        image = mm.render_page(top1, ANSWER_EDGE)
        messages = mm.image_message(image, row["q"] + ANSWER_SUFFIX)
        reply = serving_utils.chat(base_url, messages, ANSWER_MAX_TOKENS, 0.0)
        row["answer"] = reply["text"]
        row["e2e"] = mm.hit(reply["text"], row["gold"])


def count_failures(rows, pages):
    """문항마다 실패 종류를 붙이고 종류별 수를 셈.

    입력
      rows: answer_rows를 마친 행 리스트
      pages: build_index_pages의 반환값
    반환: dict, 종류 → 문항 수 (ok, parse, retrieval, generation)
    """
    counts = {"ok": 0, "parse": 0, "retrieval": 0, "generation": 0}
    for row in rows:
        gold_text = pages[row["gold_page"] - 1]["index_text"]   # 쪽 번호는 1부터, 리스트는 0부터
        result = classify_failure(row, gold_text)               # TODO(2)
        row["failure"] = result["failure"]
        if result["cover"] is not None:
            row["gold_page_term_cover"] = round(result["cover"], 2)
        counts[result["failure"]] = counts[result["failure"]] + 1
    return counts


# ---------- --self-test: 손계산과 대조 (GPU 없이) ----------
def self_test():
    """TODO(1)~(3)을 작은 예와 덱의 손계산 예로 대조.

    입력: 없음
    반환: 없음 (값이 다르면 assert에서 멈춤)
    """
    texts = ["battery warranty 18 months", "telemetry kept 90 days", "express delivery 12 dollars"]
    index = mm.build_page_index(texts)
    items = [{"q": "How long is the battery warranty?", "page": 1, "a": ["18"]},
             {"q": "How much does express delivery cost?", "page": 2, "a": ["12"]}]
    rows = evaluate_retrieval(index, items, 2)          # TODO(1)
    print(f"[self-test] TODO(1) ranked {rows[0]['ranked']}, {rows[1]['ranked']}")
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert rows[0]["ranked"][0] == 1, "battery 질문의 1위는 1쪽"
    assert rows[0]["r1"], "battery 질문은 1위가 정답 쪽(1쪽)이라 r1이 True여야 함"
    assert not rows[1]["r1"], "delivery 질문의 1위는 3쪽 (정답으로 적은 2쪽이 아님)"
    assert recall(rows, "r1") == 0.5, "recall@1 = 1 ÷ 2"
    examples = [
        {"q": "How much VRAM does Atlas-L need?", "r1": True, "e2e": True},
        {"q": "How much VRAM does Atlas-L need?", "r1": True, "e2e": False},
        {"q": "How much VRAM does Atlas-L need?", "r1": False, "e2e": True},
        {"q": "How much VRAM does Atlas-L need?", "r1": False, "e2e": False}]
    gold_texts = ["", "", "Atlas-L VRAM 19.8", "Quarterly revenue"]
    labels = []
    for i in range(len(examples)):
        labels.append(classify_failure(examples[i], gold_texts[i])["failure"])   # TODO(2)
    print(f"[self-test] TODO(2) {labels}")
    # 내용어 vram, atlas-l → 3번째 정답 쪽 글에 2/2 (검색 실패), 4번째에 0/2 (파싱 실패)
    expected_labels = ["ok", "generation", "retrieval", "parse"]
    assert labels == expected_labels, "실패 3분할 규칙 확인 (3번째가 parse로 나오면 ③의 소문자 바꾸기를 확인)"
    # 덱 '단계 2 · 세 행의 최댓값', '단계 4 · 페이지 점수 합산'의 페이지 A: 행 최댓값 .71, .68, .58
    page_a = [[0.12, 0.08, 0.71, 0.20, 0.05, 0.10],
              [0.10, 0.68, 0.22, 0.15, 0.09, 0.07],
              [0.05, 0.30, 0.41, 0.11, 0.58, 0.06]]
    score = maxsim_score(page_a)                        # TODO(3)
    print(f"[self-test] TODO(3) 페이지 A MaxSim {score:.2f} (손계산 1.97)")   # :.2f = 소수 둘째 자리
    assert abs(score - 1.97) < 10 ** -9, ".71 + .68 + .58 = 1.97"
    print("[PASS] ex03 self-test")


# ---------- wrapper 이름표 ----------
# 실제 동작
#   setup_: 준비
#   run_: 실행
#   save_: 저장
# 디버깅, 로그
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
    golden = ax.load_json(ax.data_path("golden.json"))
    use_summary = not args.no_summary
    load_base_pages()              # ex02 결과가 없으면 서버를 켜기 전에 안내하고 끝냄
    server = setup_server()
    base_url = server["base_url"]
    print("[1] 쪽별 색인 글")
    pages = build_index_pages(base_url, use_summary)
    ax.save_json({"pages": pages}, ax.result_path("ex03_page_index.json"))
    texts = []
    for page in pages:
        texts.append(page["index_text"])
    index = mm.build_page_index(texts)
    print("[2] BM25 검색 recall")
    rows = evaluate_retrieval(index, golden["retrieval"], TOPK)   # TODO(1)
    result = {"bm25": {"recall@1": round(recall(rows, "r1"), 2),
                       "recall@3": round(recall(rows, "r3"), 2)},
              "rows": rows}
    log_retrieval(rows, result["bm25"])
    run_answer(base_url, rows, pages, result)                    # TODO(2)
    serving_utils.stop_server(server)
    ax.save_json(result, ax.result_path("ex03_search_qa.json"))
    debug_check(result)


def setup_args():
    """실행 인자 읽기.

    입력: 없음
    반환: 실행 인자
      args.no_summary: VLM 요약 없이 글자층과 OCR만 색인
      args.self_test: GPU 없이 손계산 대조만
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-summary", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def setup_server():
    """VLM 서버를 켬.

    입력: 없음
    반환: 서버 정보 dict
    """
    server = serving_utils.start_llm_server("ex03_llm.log")
    print(f"[서버] 모델 {server['model']}")
    return server


def run_answer(base_url, rows, pages, result):
    """1위 쪽으로 답을 만들고 E2E 정답률과 실패 3분할을 result에 채움.

    입력
      base_url: 서버 주소
      rows: evaluate_retrieval의 행 리스트
      pages: build_index_pages의 반환값
      result: 결과 dict (e2e_acc, failures 키를 채움)
    반환: 없음
    """
    print("[3] 1위 쪽 → VLM 답 생성")
    answer_rows(base_url, rows)
    n_e2e = 0
    for row in rows:                                    # 1위 쪽으로 답까지 맞힌 문항 수
        if row["e2e"]:
            n_e2e = n_e2e + 1
    result["e2e_acc"] = round(n_e2e / len(rows), 2)
    result["failures"] = count_failures(rows, pages)    # TODO(2)
    for row in rows:
        print(f"  {row['failure']:10s} p{row['ranked'][0]:<2} {row['q'][:48]:48s} "
              f"-> {row['answer'][:24]}")
    print(f"  E2E 정답률 {result['e2e_acc']:.2f} | 실패 3분할 {result['failures']}")


def log_retrieval(rows, bm25):
    """문항마다 검색 결과와 recall을 출력 (O: 1위 적중, 3: 상위 3 안, X: 놓침).

    입력
      rows: evaluate_retrieval의 행 리스트
      bm25: recall@1, recall@3 dict
    반환: 없음
    """
    for row in rows:
        sign = "X"
        if row["r1"]:
            sign = "O"
        elif row["r3"]:
            sign = "3"
        print(f"  [{sign}] gold p{row['gold_page']:<2} ranked={row['ranked']}  {row['q']}")
    print(f"  recall@1={bm25['recall@1']:.2f}  recall@3={bm25['recall@3']:.2f}")


def debug_check(result):
    """결과 확인 → [PASS] 출력.

    입력: result: 결과 dict
    반환: 없음 (기준에 못 미치면 assert에서 멈춤)

    - 문항 수 = golden.json의 retrieval 수, recall@3 ≥ recall@1, recall@3 0.7 이상
    - 실패 3분할의 합 = 문항 수, E2E 정답률 0.5 이상
    """
    rows = result["rows"]
    bm25 = result["bm25"]
    n_questions = len(ax.load_json(ax.data_path("golden.json"))["retrieval"])
    assert len(rows) == n_questions, "retrieval 문항 수와 결과 행 수가 다름"
    assert bm25["recall@3"] >= bm25["recall@1"], "상위 3 적중은 1위 적중보다 적을 수 없음"
    assert bm25["recall@3"] >= 0.7, "BM25 recall@3이 0.7 미만 (색인 글 확인)"
    total = 0
    # failures의 키(종류 이름)를 하나씩 꺼냄, result["failures"][name] = 그 종류의 문항 수
    for name in result["failures"]:
        total = total + result["failures"][name]
    assert total == len(rows), "실패 3분할과 ok를 더하면 문항 수"
    assert result["e2e_acc"] >= 0.5, "E2E 정답률이 0.5 미만 (서버, 해상도 확인)"
    print(f"산출: {ax.result_path('ex03_search_qa.json')}")
    print("[PASS] ex03")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
