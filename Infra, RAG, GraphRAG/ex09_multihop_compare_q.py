"""ex09 다중 홉 질문: 벡터 RAG와 GraphRAG의 정답률 비교 (M8 실습 2)

학습 목표
- 같은 질문 44개(단일 홉 10, 다중 홉 24, 전역 10)에 검색 방법 4가지를 모두 적용해 정답률을 비교
  - vector: 하이브리드 검색(RRF) + 리랭커 상위 4개 청크 → 답
  - local: 질문 속 엔티티를 그래프 노드에 연결 → 3홉까지 이웃 트리플 + 근거 문서 → 답
  - global: 커뮤니티 요약마다 부분 답(map) → 부분 답 합치기(reduce)
  - mix: vector 청크 + local 트리플을 한 컨텍스트에
- 질문 하나의 LLM 호출 수: vector, local, mix는 1회, global은 K + 1회
- 바꾸는 것은 컨텍스트 하나(같은 질문, 같은 LLM, 답 최대 160토큰, global은 map과 reduce 전용 지시)

TODO (q에서 비우는 함수 2개, 그래프 읽기, 로컬 검색 컨텍스트, 벡터 검색, 채점, 저장, 그림은 제공)
- TODO(1) link_entities: 정규화 키가 질문에 들어 있는 노드를 시드로 고름(긴 이름 먼저, 겹치는 짧은 이름 제외)
- TODO(2) global_answers: 커뮤니티 요약마다 부분 답(map) → '없음'을 뺀 부분 답 합치기(reduce)

- 기호
  홉: 노드 하나를 건너는 걸음
  시드: 탐색을 시작하는 노드
  엔티티 연결: 질문 속 이름을 그래프 노드에 맞추는 일
  트리플: (head, 관계, tail) 한 묶음
  큐: 먼저 넣은 것을 먼저 꺼내는 줄
  u, v: 노드
  d: 시드에서 건너온 홉 수
  K: 커뮤니티 수(요약이 있는 것)
  map: 커뮤니티 요약마다 부분 답을 만드는 단계
  reduce: 부분 답을 하나로 합치는 단계
  RRF: 여러 검색 결과를 순위만으로 합치는 방법
  리랭커: (질문, 청크) 쌍을 함께 읽고 관련도를 다시 매기는 모델
  컨텍스트: LLM에 질문과 함께 넣는 자료
  contains_all: 정답 문자열이 답에 모두 들어 있으면 정답으로 보는 판정
  calls_per_q: 질문당 LLM 호출 수
  sec_per_q: 질문당 걸린 시간(초, 검색 포함)
실행: pyc ex09_multihop_compare_q.py   (약 3분)
      그래프: results/ex07_graph.json이 문서 80건으로 만든 것이면 그것, 아니면 data/kg_prebuilt.json
산출: results/ex09_multihop.json, results/ex09_multihop.png
"""

import os
import time

import matplotlib
import matplotlib.pyplot as plt

import axlab_common as ax
import rag_common as rag

matplotlib.use("Agg")   # 화면 없이 그림 파일만 만듦

SYSTEM = ("주어진 자료만 근거로 한국어로 짧게 답하라. 여러 개면 모두 나열하라. "
          "근거가 없으면 '" + rag.NO_ANSWER + "'.")
MAP_SYSTEM = ("아래 요약에서 질문의 답이 되는 항목 이름을 빠짐없이 쉼표로 이어 쓰라. "
              "설명은 붙이지 말 것. 질문과 관련된 항목이 없으면 '없음'이라고만 쓰라.")
MAX_HOPS = 3        # 시드에서 이 홉 수까지 탐색
MAX_TRIPLES = 60    # 모으는 트리플 상한
MAX_DOCS = 5        # 붙이는 근거 문서 상한
ANSWER_TOKENS = 160 # 답 최대 토큰 수(네 방법 모두 같음)
REDUCE_SYSTEM = ("아래 부분 답변들을 위에서부터 한 줄씩 차례대로 보며, 각 줄에서 질문이 묻는 "
                 "항목 이름을 그대로 옮겨 쓰라. 첫 줄부터 마지막 줄까지 모든 줄을 볼 것. "
                 "이미 쓴 이름은 다시 쓰지 말고, 이름만 쉼표로 이어 쓰라.")
MAP_TOKENS = 160    # map 부분 답 최대 토큰 수
JOSA = ["에서", "은", "는", "이", "가", "을", "를", "과", "와", "의", "에"]
METHODS = ["vector", "local", "global", "mix"]
TYPES = ["single", "multi_hop", "global"]


def norm_key(name):
    """이름을 비교용 키로 바꿈(ex07의 norm_key와 같음): 공백, 끝의 조사, 끝의 '프로젝트' 제거.

    입력: name: 이름 또는 질문
    반환: 키 문자열(소문자)
    """
    text = "".join(name.split())
    for ending in JOSA:
        if text.endswith(ending):
            text = text[:len(text) - len(ending)]
            break
    if text.endswith("프로젝트"):
        text = text[:len(text) - len("프로젝트")]
    return text.lower()


def nodes_by_key_length(graph):
    """노드를 정규화 키가 긴 것부터 늘어놓음(길이가 같으면 그래프에 들어간 순서).

    입력: graph: load_graph의 결과
    반환: 노드 이름 리스트
    """
    longest = 0
    for name in graph["nodes"]:
        if len(norm_key(name)) > longest:
            longest = len(norm_key(name))
    ordered = []
    for length in range(longest, -1, -1):
        for name in graph["nodes"]:
            if len(norm_key(name)) == length:
                ordered.append(name)
    return ordered


def link_entities(question, graph):
    """엔티티 연결: 정규화 키가 질문 안에 들어 있는 노드를 시드로 고름.

    입력
      question: 질문
      graph: load_graph의 결과
    반환: 시드 노드 이름 리스트
    - 긴 이름부터 보고, 이미 고른 이름 안에 든 짧은 이름은 뺌
      (예: '아틀라스 프로젝트'를 골랐으면 '아틀라스'는 뺌)
    """
    # TODO(1): 정규화 키가 질문에 들어 있는 노드를 시드로 고름(긴 이름 먼저, 겹치는 짧은 이름 제외)
    #   힌트: 쓰는 도구
    #         norm_key(글자) = 비교용 키 (공백, 끝의 조사, 끝의 '프로젝트' 제거)
    #         nodes_by_key_length(graph) = 키가 긴 것부터 늘어놓은 노드 이름 리스트
    #   힌트: ① question_key에 norm_key(question.replace(" ", ""))를 넣음   ← 질문도 공백 없는 키로
    #         ② found를 빈 리스트로 둠                                  ← 고른 시드
    #         ③ 바깥 루프: for name in nodes_by_key_length(graph):      ← 키가 긴 노드부터
    #         ④ 바깥 루프 안: key에 norm_key(name)을 넣음
    #                         len(key) < 2이거나(or) key가 question_key 안에 없으면 continue
    #                         covered를 False로 둠                      ← 이미 고른 긴 이름 안에 든 이름인가
    #                         안쪽 루프 for chosen in found: 안에서
    #                           key가 norm_key(chosen) 안에 있으면 covered에 True를 넣고 break
    #                         covered가 False이면 found에 name을 append
    #         ⑤ 루프가 끝나면 found를 return
    #   힌트: 한 글자 키는 질문 속 다른 낱말과 우연히 겹치기 쉬워 뺌
    #   힌트: '아틀라스 프로젝트 책임자가 …' → ['아틀라스 프로젝트']
    question_key = norm_key(question.replace(" ", ""))
    found = []
    for name in nodes_by_key_length(graph):   # 키가 긴 노드부터
        key = norm_key(name)
        if len(key) < 2 or key not in question_key:   # 한 글자 키는 우연히 겹치기 쉬움
            continue
        covered = False
        for chosen in found:
            if key in norm_key(chosen):   # 이미 고른 긴 이름 안에 든 짧은 이름
                covered = True
                break
        if not covered:
            found.append(name)
    return found


def triple_text(graph, node_a, node_b):
    """간선 하나를 '(head) -[관계]-> (tail)' 글로 만듦(간선에 저장한 head를 앞에).

    입력: graph, node_a, node_b(간선의 두 끝)
    반환: 문자열
    """
    edge = edge_between(graph, node_a, node_b)
    head = node_a
    tail = node_b
    if edge["head"] != node_a:
        head = node_b
        tail = node_a
    return "(" + head + ") -[" + "/".join(edge["rels"]) + "]-> (" + tail + ")"


def local_context(question, graph, docs_by_id):
    """로컬 검색 컨텍스트: 시드에서 이웃을 따라가며 트리플과 근거 문서를 모음.

    입력
      question: 질문
      graph: load_graph의 결과
      docs_by_id: 문서 번호 → 문서 dict
    반환: {"seeds": 시드 리스트, "text": 컨텍스트 글}
    - 큐에서 (노드 u, 홉 d)를 꺼내 d가 MAX_HOPS 미만이면 이웃 v를 봄
    - 트리플은 처음 나온 것만, MAX_TRIPLES개까지
    - d가 1 이하일 때 모은 간선에만 근거 문서를 붙임, MAX_DOCS건까지
    """
    seeds = link_entities(question, graph)                    # TODO(1)
    seen = []                          # 큐에 넣은 적 있는 노드
    queue = []                         # 큐: [노드, 홉 수]를 뒤에 넣고 앞에서 꺼냄
    for seed in seeds:
        seen.append(seed)
        queue.append([seed, 0])
    triples = []
    doc_ids = []
    position = 0                       # 큐에서 다음에 꺼낼 자리
    while position < len(queue) and len(triples) < MAX_TRIPLES:
        node = queue[position][0]
        hops = queue[position][1]
        position = position + 1
        if hops >= MAX_HOPS:           # 3홉 이상이면 이웃을 보지 않음
            continue
        for neighbor in graph["neighbors"][node]:
            triple = triple_text(graph, node, neighbor)
            if triple not in triples:
                triples.append(triple)
                if hops <= 1:          # 시드에서 1홉 이내 간선만 근거 문서 첨부
                    for doc_id in edge_between(graph, node, neighbor)["docs"]:
                        if doc_id not in doc_ids:
                            doc_ids.append(doc_id)
            if neighbor not in seen:   # 처음 본 이웃 → 큐 뒤에 (홉 + 1)로 넣음
                seen.append(neighbor)
                queue.append([neighbor, hops + 1])
    texts = []
    for doc_id in doc_ids[:MAX_DOCS]:
        texts.append("[" + doc_id + "] " + docs_by_id[doc_id]["text"])
    text = ("그래프 트리플:\n" + "\n".join(triples[:MAX_TRIPLES])
            + "\n\n근거 문서:\n" + "\n".join(texts))
    return {"seeds": seeds, "text": text}


def answer_messages(context, question):
    """자료(컨텍스트) + 질문 → 대화 메시지.

    입력: context: 자료 글, question: 질문
    반환: 메시지 리스트
    """
    user = context + "\n\n질문: " + question + "\n답:"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def reduce_messages(context, question):
    """부분 답변들(컨텍스트) + 질문 → reduce 대화 메시지(모아서 나열하라는 지시).

    입력: context: 부분 답변 글, question: 질문
    반환: 메시지 리스트
    """
    user = context + "\n\n질문: " + question + "\n답:"
    return [{"role": "system", "content": REDUCE_SYSTEM}, {"role": "user", "content": user}]


def global_answers(llm, golden, communities):
    """글로벌 검색: 질문마다 커뮤니티 요약 K개에 부분 답(map) → 합치기(reduce).

    입력
      llm: rag.start_llm의 반환값
      golden: 질문 리스트
      communities: 커뮤니티 요약 리스트(ex07이 만든 것)
    반환: 답 문자열 리스트(golden과 같은 순서)
    - 질문 하나의 호출 수 = K(map) + 1(reduce)
    """
    # TODO(2): 커뮤니티 요약마다 부분 답(map) → '없음'을 뺀 부분 답 합치기(reduce)
    #   힌트: communities = 커뮤니티 요약 리스트, community["summary"] = 요약 글
    #         golden = 질문 리스트, item["q"] = 질문
    #         K = 커뮤니티 수 = len(communities)
    #         rag.llm_chat(llm, 대화의 리스트, 최대 토큰 수, 단계 이름) = 답의 리스트 (보낸 순서대로)
    #         reduce_messages(컨텍스트, 질문) = reduce 대화
    #   힌트: ① map 대화 모으기 — count에 len(communities)를 넣고, map_batch를 빈 리스트로 둠
    #            바깥 루프: for item in golden:
    #            안쪽 루프: for community in communities:
    #            안쪽 루프 안: user에 "요약: " + community["summary"] + "\n질문: " + item["q"]를 넣음
    #                          map_batch에 메시지 2개짜리 대화(리스트)를 append
    #                            {"role": "system", "content": MAP_SYSTEM}
    #                            {"role": "user", "content": user}
    #   힌트: ② map 호출 — partials에 rag.llm_chat(llm, map_batch, MAP_TOKENS, "global_map")의 결과를 넣음
    #            ← 부분 답이 질문 수 × K개, 질문 순서대로 K개씩 이어져 있음
    #   힌트: ③ reduce 대화 모으기 — reduce_batch를 빈 리스트로 두고
    #            루프 for i in range(len(golden)): 안에서
    #            lines를 빈 리스트로 둠
    #            partials[i * count:(i + 1) * count]의 part마다          ← i번째 질문의 부분 답 K개
    #              part.strip()이 "없음"으로 시작하지 않으면(startswith) lines에 "- " + part를 append
    #            context에 "부분 답변들:\n" + "\n".join(lines)를 넣음
    #            reduce_batch에 reduce_messages(context, golden[i]["q"])를 append
    #   힌트: ④ reduce 호출 — rag.llm_chat(llm, reduce_batch, ANSWER_TOKENS, "global_reduce")의 결과를 return
    #   힌트: 실행하면 calls_per_q가 global만 K + 1
    # map: 질문마다 커뮤니티 요약 K개에 각각 부분 답
    count = len(communities)
    map_batch = []
    for item in golden:
        for community in communities:
            user = "요약: " + community["summary"] + "\n질문: " + item["q"]
            map_batch.append([{"role": "system", "content": MAP_SYSTEM},
                              {"role": "user", "content": user}])
    partials = rag.llm_chat(llm, map_batch, MAP_TOKENS, "global_map")   # 질문 순서대로 K개씩

    # reduce: '없음'을 뺀 부분 답을 모아 한 번 더 물음
    reduce_batch = []
    for i in range(len(golden)):
        lines = []
        for part in partials[i * count:(i + 1) * count]:   # i번째 질문의 부분 답 K개
            if not part.strip().startswith("없음"):
                lines.append("- " + part)
        context = "부분 답변들:\n" + "\n".join(lines)
        reduce_batch.append(reduce_messages(context, golden[i]["q"]))
    return rag.llm_chat(llm, reduce_batch, ANSWER_TOKENS, "global_reduce")


def edge_between(graph, node_a, node_b):
    """두 노드 사이의 간선 dict를 찾음.

    입력: graph, node_a, node_b
    반환: 간선 dict {"u", "v", "head", "rels", "docs"}
    """
    return graph["edges"][pair_key(node_a, node_b)]


def pair_key(name_a, name_b):
    """방향 없는 간선의 키: 두 이름을 사전 순으로 놓고 탭으로 이음.

    입력: name_a, name_b
    반환: 문자열
    """
    if name_a < name_b:
        return name_a + "\t" + name_b
    return name_b + "\t" + name_a


def graph_file(n_docs):
    """읽을 그래프 파일을 고름: results/ex07_graph.json이 문서 전체로 만든 것이면 그것, 아니면 미리 넣은 것.

    입력: n_docs: 코퍼스 문서 수
    반환: 파일 경로
    """
    own = ax.result_path("ex07_graph.json")
    if os.path.exists(own):
        if ax.load_json(own)["docs"] == n_docs:
            return own
        print("[안내] results/ex07_graph.json은 문서 일부로 만든 그래프 → 미리 넣은 그래프를 씀")
    return ax.data_path("kg_prebuilt.json")


def load_graph(path):
    """그래프 파일을 읽어 이웃 목록과 간선 표로 만듦.

    입력: path: ex07_graph.json 꼴의 파일
    반환: {"nodes": 이름 리스트, "neighbors": 이름 → 이웃 리스트,
           "edges": 간선 키 → 간선 dict, "communities": 커뮤니티 요약 리스트}
    """
    data = ax.load_json(path)
    graph = {"nodes": [], "neighbors": {}, "edges": {}, "communities": data["communities"]}
    for node in data["nodes"]:
        graph["nodes"].append(node["name"])
        graph["neighbors"][node["name"]] = []
    for edge in data["edges"]:      # 간선을 저장된 순서대로 넣음 → 이웃 순서가 매번 같음
        graph["edges"][pair_key(edge["u"], edge["v"])] = edge
        graph["neighbors"][edge["u"]].append(edge["v"])
        graph["neighbors"][edge["v"]].append(edge["u"])
    return graph


def vector_context(question, setup):
    """하이브리드 검색(벡터 + BM25를 RRF로) 후보 20개 → 리랭커 상위 4개 청크.

    입력: question: 질문, setup: setup_search의 결과
    반환: 청크 4개를 '[청크 번호] 글' 줄로 이은 글
    """
    chunks = setup["chunks"]
    dense = rag.vector_search(setup["vector_index"], question, 20)
    sparse = rag.bm25_search(setup["bm25_index"], question, 20)
    fused = rag.rrf([rag.hit_indexes(dense), rag.hit_indexes(sparse)], 60, 20)
    top = rag.rerank(question, rag.hit_indexes(fused), chunks, 4)
    lines = []
    for hit in top:
        chunk = chunks[hit["index"]]
        lines.append("[" + chunk["cid"] + "] " + chunk["text"])
    return "\n".join(lines)


def build_context(method, question, setup):
    """방법 이름에 맞는 컨텍스트를 만듦(vector, local, mix).

    입력: method: 방법 이름, question: 질문, setup: setup_search의 결과
    반환: 컨텍스트 글
    """
    if method == "vector":
        return vector_context(question, setup)
    local = local_context(question, setup["graph"], setup["docs_by_id"])   # TODO(1)
    if method == "local":
        return local["text"]
    return vector_context(question, setup) + "\n\n" + local["text"]       # mix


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
    """검색 준비 → 네 방법으로 답 → 채점 → 저장 → 그림 → 검증.

    입력: 없음
    반환: 없음
    """
    golden = ax.load_json(ax.data_path("golden_m8.json"))
    setup = setup_search()
    llm = rag.start_llm("ex09_llm.log")
    rows = setup_rows(golden, setup["graph"])                   # TODO(1)
    cost = {}
    for method in ["vector", "local", "mix"]:
        cost[method] = run_method(llm, method, golden, setup, rows)   # TODO(1)
    cost["global"] = run_global(llm, golden, setup, rows)       # TODO(2)
    rag.stop_llm(llm)
    table = run_score(rows)
    log_table(table, cost)
    save_results(table, cost, rows, setup, llm)
    viz_accuracy(table, golden)
    debug_check(table, cost, setup)


def setup_search():
    """코퍼스, 청크, 벡터와 BM25 색인, 그래프를 준비.

    입력: 없음
    반환: dict {"docs_by_id", "chunks", "vector_index", "bm25_index", "graph", "graph_path"}
    """
    docs = rag.load_corpus()
    docs_by_id = {}
    for doc in docs:                # 문서 번호 → 문서
        docs_by_id[doc["doc_id"]] = doc
    chunks = rag.build_chunks(docs, "sent200")
    path = graph_file(len(docs))
    print("그래프:", path)
    graph = load_graph(path)
    print(f"노드 {len(graph['nodes'])}, 간선 {len(graph['edges'])}, "
          f"커뮤니티 요약 {len(graph['communities'])}")
    return {"docs_by_id": docs_by_id, "chunks": chunks,
            "vector_index": rag.build_vector_index(chunks),
            "bm25_index": rag.build_bm25_index(chunks, rag.tok_kiwi),
            "graph": graph, "graph_path": path}


def setup_rows(golden, graph):
    """질문마다 결과 행을 만들고 시드를 적어 둠.

    입력: golden: 질문 리스트, graph: 그래프
    반환: 행 리스트(golden과 같은 순서)
    """
    rows = []
    for item in golden:
        rows.append({"qid": item["qid"], "type": item["type"], "q": item["q"],
                     "gold": item["answer_all"], "seeds": link_entities(item["q"], graph)})
    return rows


def run_method(llm, method, golden, setup, rows):
    """한 방법으로 모든 질문에 답함(컨텍스트 조립 시간도 포함).

    입력: llm, method(방법 이름), golden, setup, rows(답을 여기에 적음)
    반환: 비용 dict {"calls_per_q", "sec_per_q"}
    """
    start = time.time()
    calls_before = llm["ledger"]["calls"]
    batch = []
    for item in golden:
        context = build_context(method, item["q"], setup)   # TODO(1)
        batch.append(answer_messages(context, item["q"]))
    answers = rag.llm_chat(llm, batch, ANSWER_TOKENS, method)
    for i in range(len(rows)):
        rows[i][method] = answers[i]
    calls = llm["ledger"]["calls"] - calls_before
    seconds = time.time() - start
    print(f"  {method}: {seconds:.0f}초")   # {x:.0f}: 소수점 없이
    return {"calls_per_q": calls / len(golden), "sec_per_q": seconds / len(golden)}


def run_global(llm, golden, setup, rows):
    """글로벌 검색으로 모든 질문에 답함.

    입력: llm, golden, setup, rows(답을 여기에 적음)
    반환: 비용 dict {"calls_per_q", "sec_per_q"}
    """
    start = time.time()
    calls_before = llm["ledger"]["calls"]
    answers = global_answers(llm, golden, setup["graph"]["communities"])   # TODO(2)
    for i in range(len(rows)):
        rows[i]["global"] = answers[i]
    calls = llm["ledger"]["calls"] - calls_before
    seconds = time.time() - start
    print(f"  global: {seconds:.0f}초")
    return {"calls_per_q": calls / len(golden), "sec_per_q": seconds / len(golden)}


def run_score(rows):
    """방법마다 답을 채점하고 유형별 정답률을 계산.

    입력: rows: 행 리스트(방법별 답이 적힌 것)
    반환: 표 dict, 방법 → {"single", "multi_hop", "global", "all"}
    """
    table = {}
    for method in METHODS:
        for row in rows:
            row[method + "_ok"] = rag.contains_all(row[method], row["gold"])
        table[method] = {}
        for question_type in TYPES:     # 유형별 정답률 = 맞힌 수 ÷ 그 유형 문항 수
            total = 0
            correct = 0
            for row in rows:
                if row["type"] == question_type:
                    total = total + 1
                    if row[method + "_ok"]:
                        correct = correct + 1
            table[method][question_type] = round(correct / total, 3)
        correct = 0
        for row in rows:
            if row[method + "_ok"]:
                correct = correct + 1
        table[method]["all"] = round(correct / len(rows), 3)
    return table


def log_table(table, cost):
    """방법별 정답률과 비용을 출력.

    입력: table: run_score의 결과, cost: 방법 → 비용 dict
    반환: 없음
    """
    for method in METHODS:
        calls = round(cost[method]["calls_per_q"], 2)
        seconds = round(cost[method]["sec_per_q"], 2)
        print(f"  {method:7s} {table[method]}  calls_per_q {calls}  sec_per_q {seconds}")


def save_results(table, cost, rows, setup, llm):
    """결과를 results/ex09_multihop.json에 저장(ex10이 읽음).

    입력: table, cost, rows, setup, llm
    반환: 없음
    """
    out = {"accuracy": table, "cost": cost, "communities": len(setup["graph"]["communities"]),
           "graph_path": os.path.basename(setup["graph_path"]), "rows": rows,
           "ledger": llm["ledger"]}
    ax.save_json(out, ax.result_path("ex09_multihop.json"))


def viz_accuracy(table, golden):
    """질문 유형별 정답률 막대그래프를 results/ex09_multihop.png로 저장.

    입력: table: run_score의 결과, golden: 질문 리스트(유형별 문항 수를 셈)
    반환: 없음
    """
    rag.set_korean_font(plt)
    counts = {"single": 0, "multi_hop": 0, "global": 0}
    for item in golden:
        counts[item["type"]] = counts[item["type"]] + 1
    fig = plt.figure(figsize=(8, 4))
    for j in range(len(METHODS)):
        positions = []                  # 방법마다 막대를 0.2씩 옆으로
        heights = []
        for i in range(len(TYPES)):
            positions.append(i + (j - 1.5) * 0.2)
            heights.append(table[METHODS[j]][TYPES[i]])
        plt.bar(positions, heights, 0.2, label=METHODS[j])
    labels = [f"단일 홉({counts['single']})", f"다중 홉({counts['multi_hop']})",
              f"전역({counts['global']})"]
    plt.xticks([0, 1, 2], labels)
    plt.ylim(0, 1.05)
    plt.ylabel("정답률")
    plt.legend()
    plt.title("벡터 RAG와 GraphRAG의 질문 유형별 정답률")
    fig.tight_layout()
    fig.savefig(ax.result_path("ex09_multihop.png"), dpi=150)


def debug_check(table, cost, setup):
    """엔티티 연결, 호출 수 식, 정답률 차이를 확인 → [PASS].

    입력: table, cost, setup
    반환: 없음
    """
    graph = setup["graph"]
    question = "아틀라스 프로젝트 책임자가 소속된 팀은 어느 도시에 있나?"
    seeds = link_entities(question, graph)
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert len(seeds) >= 1, "엔티티 연결: 질문 속 '아틀라스 프로젝트'를 찾아야 함"
    local = local_context(question, graph, setup["docs_by_id"])
    assert "대전" in local["text"], "로컬 검색: 3홉 안에 '대전'이 들어와야 함"
    count = len(graph["communities"])
    assert cost["global"]["calls_per_q"] == count + 1, "글로벌 검색 호출 수 = K + 1"
    assert cost["local"]["calls_per_q"] == 1, "로컬 검색 호출 수 = 1"
    assert table["local"]["multi_hop"] > table["vector"]["multi_hop"], "다중 홉: local > vector"
    print("[PASS] ex09")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
