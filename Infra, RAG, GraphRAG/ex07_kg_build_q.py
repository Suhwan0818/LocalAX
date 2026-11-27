"""ex07 지식 그래프 구축: 추출, 동일 개체 병합, 커뮤니티, 커뮤니티 요약 (M8 실습 1)

학습 목표
- GraphRAG 인덱싱의 단계를 직접 따라감
  - 1) 문서마다 LLM으로 엔티티와 관계를 JSON으로 추출 (타입 사전을 주는 추출 프롬프트)
  - 2) 동일 개체 병합: 이름 정규화 + RapidFuzz 유사도 → 병합 전후 노드 수
  - 3) 정답 그래프(data/gold_graph.json)와 비교한 엔티티, 관계의 정밀도와 재현율
  - 4) Louvain 커뮤니티 탐지 → 커뮤니티마다 LLM 요약 (관계 목록 + 개체 소개 문서, 글로벌 검색의 재료)
  - 5) 구축 비용 장부: LLM 호출 수, 생성 토큰 수, 걸린 시간 (벡터 인덱스 구축 시간과 비교)
- 구축 호출 수 = 문서 수 + 요약한 커뮤니티 수 (문서 80건, 커뮤니티 11개 → 91회)

TODO (q에서 비우는 함수 2개, 추출, 그래프 조립, 정답 비교, 커뮤니티, 요약, 저장은 제공)
- TODO(1) norm_key: 공백, 끝의 조사, 끝의 '프로젝트'를 없앤 비교용 키
- TODO(2) resolve: 키가 같거나 유사도가 90 이상인 이름을 한 그룹으로 묶고 대표명(가장 긴 표기)을 정함

- 기호
  엔티티: 문서에 나오는 개체(팀, 사람, 프로젝트 등), 그래프의 노드
  관계: 두 엔티티의 연결(소속, 위치 등), 그래프의 간선
  트리플: (head, 관계, tail) 한 묶음
  head, tail: 관계의 출발 엔티티와 도착 엔티티
  정규화 키: 비교하려고 표기를 한 가지 꼴로 맞춘 이름
  대표명: 한 그룹으로 묶은 이름들 가운데 노드 이름으로 쓰는 것
  RapidFuzz: 문자열 유사도 라이브러리, fuzz.ratio는 0~100점
  정밀도: 뽑은 것 가운데 정답의 비율
  재현율: 정답 가운데 뽑은 것의 비율
  커뮤니티: 간선이 촘촘한 노드 묶음
  Louvain: 커뮤니티 탐지 알고리즘
  JSON: 중괄호와 따옴표로 쓰는 데이터 형식
  장부(ledger): LLM 호출 수, 토큰 수, 걸린 시간 기록
실행: pyc ex07_kg_build_q.py --prebuilt   (LLM 없이 병합, 비교, 커뮤니티만, GPU 불필요, 수 초)
      pyc ex07_kg_build_q.py --docs 8     (앞 문서 8건만 추출해 전체 단계를 짧게, 1분 안팎)
      pyc ex07_kg_build_q.py              (문서 80건 전체 구축, 약 2분 30초)
      환경 변수(선택): AX_LLM_PARALLEL=4 (동시 요청 4개, 빠르지만 실행마다 추출 결과가 조금 달라짐)
산출: results/ex07_kg_metrics.json, results/ex07_graph.png
      results/ex07_graph.json (--prebuilt가 아닐 때, ex09와 ex10이 읽는 그래프)
"""

import argparse
import time

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
from rapidfuzz import fuzz

import axlab_common as ax
import rag_common as rag

matplotlib.use("Agg")   # 화면 없이 그림 파일만 만듦

ENTITY_TYPES = ["팀", "사람", "프로젝트", "제품", "부품", "기업", "기관", "도시", "국가"]
EXTRACT = ("다음 문서에서 엔티티와 관계를 추출하라.\n"
           "엔티티 유형: " + ", ".join(ENTITY_TYPES) + "\n"
           "규칙: 이름은 문서에 쓰인 그대로(조사 제외), 관계는 짧은 명사"
           "(예: 소속, 위치, 책임자, 대상제품, 협력, 핵심부품, 공급사, 본사국가, 도입, 팀장).\n"
           "규정, 날짜, 금액 같은 속성은 엔티티로 만들지 말 것. 최대 엔티티 8개, 관계 8개.\n"
           'JSON만 출력: {"entities":[{"name":"","type":""}],'
           '"relations":[{"head":"","relation":"","tail":""}]}\n\n문서:\n')
JOSA = ["에서", "은", "는", "이", "가", "을", "를", "과", "와", "의", "에"]   # 이름 끝에서 뗄 조사
FUZZ_THRESHOLD = 90    # 유사도(0~100)가 이 값 이상이면 같은 개체로 봄
MIN_FUZZ_LEN = 4       # 키가 이보다 짧으면 유사도로 병합하지 않음(짧은 이름은 한 글자 차이도 큼)
SUMMARY_TOKENS = 800   # 커뮤니티 요약 최대 토큰 수(개체마다 한 줄씩 빠짐없이 담을 만큼)
MIN_SUMMARY_NODES = 3  # 노드가 이보다 적은 커뮤니티는 요약하지 않음(비용 절약)
LOUVAIN_SEED = 42      # 커뮤니티 탐지 난수 씨앗(같은 그래프면 매번 같은 결과)
PREBUILT = ax.data_path("kg_prebuilt.json")   # 문서 80건으로 미리 구축한 그래프와 추출 결과


def norm_key(name):
    """이름을 비교용 키로 바꿈: 공백 제거 → 끝의 조사 하나 제거 → 끝의 '프로젝트' 제거 → 소문자.

    입력: name: 엔티티 이름(예: "아틀라스 프로젝트")
    반환: 키 문자열(예: "아틀라스")
    """
    # TODO(1): 공백, 끝의 조사, 끝의 '프로젝트'를 없앤 비교용 키
    #   힌트: name = 엔티티 이름 (예: "아틀라스 프로젝트", "제어팀은", "HB-Arm 7")
    #         JOSA = 이름 끝에서 뗄 조사 리스트
    #   힌트: ① 공백 제거 — parts에 name.split()을 넣음                 ← 공백으로 나눈 조각 리스트
    #            text에 "".join(parts)를 넣음                           ← 공백 없이 다시 붙임
    #   힌트: ② 조사 제거 — 루프 for ending in JOSA: 안에서
    #            text가 ending으로 끝나면(endswith)
    #            text에 text[:len(text) - len(ending)]을 넣고 break
    #            ← 슬라이스로 끝의 조사 글자 수만큼 잘라 냄, 조사는 하나만 뗌
    #   힌트: ③ '프로젝트' 제거 — text가 "프로젝트"로 끝나면 같은 방법으로 잘라 냄
    #   힌트: ④ text.lower()를 return                                  ← 영문은 소문자로 (HB-Arm, hb-arm을 같게)
    #   힌트: 확인
    #         norm_key("아틀라스 프로젝트") → "아틀라스"
    #         norm_key("제어팀은") → "제어팀"
    #         norm_key("HB-Arm 7") → "hb-arm7"
    parts = name.split()
    text = "".join(parts)   # 공백 제거
    for ending in JOSA:
        if text.endswith(ending):
            text = text[:len(text) - len(ending)]   # 조사는 하나만 뗌
            break
    if text.endswith("프로젝트"):
        text = text[:len(text) - len("프로젝트")]
    return text.lower()


def longest_first(names):
    """이름 목록에서 중복을 빼고 긴 이름부터 늘어놓음(길이가 같으면 먼저 나온 이름부터).

    입력: names: 이름 리스트(중복 있음)
    반환: 이름 리스트(중복 없음, 긴 것부터)
    """
    unique = []
    longest = 0
    for name in names:
        if name not in unique:
            unique.append(name)
            if len(name) > longest:
                longest = len(name)
    ordered = []
    for length in range(longest, 0, -1):   # 가장 긴 길이부터 1까지 내려가며
        for name in unique:
            if len(name) == length:
                ordered.append(name)
    return ordered


def resolve(names):
    """동일 개체 병합: 같은 개체의 여러 표기를 한 그룹으로 묶고 대표명을 정함.

    입력: names: 추출에서 나온 이름 리스트(중복 있음)
    반환: dict, 이름 → 대표명 (대표명은 그룹에서 가장 긴 표기)
    - 규칙: 정규화 키가 같으면 병합, 달라도 키가 4글자 이상이고 유사도가 90 이상이면 병합
    """
    # TODO(2): 키가 같거나 유사도가 90 이상인 이름을 한 그룹으로 묶고 대표명을 정함
    #   힌트: names = 이름 리스트 (중복 있음, 예: ["아틀라스", "아틀라스 프로젝트", "제어팀"])
    #         groups = 그룹의 리스트, 그룹 = 같은 개체로 묶은 이름 리스트
    #         group[0] = 그룹의 첫 이름 = 대표명
    #         fuzz.ratio(글자, 글자) = 유사도 0~100점
    #   힌트: ① groups를 빈 리스트로 둠
    #         ② 바깥 루프: for name in longest_first(names):
    #            ← 긴 표기부터 넣음 → 그룹의 첫 이름이 가장 긴 표기
    #         ③ 바깥 루프 안: key에 norm_key(name)을 넣음
    #                         placed를 False로 둠                       ← 기존 그룹에 넣었는지
    #         ④ 안쪽 루프: for group in groups:
    #         ⑤ 안쪽 루프 안: group_key에 norm_key(group[0])을 넣음
    #                         same에 key == group_key를 넣음             ← 키가 같음
    #                         score에 fuzz.ratio(key, group_key)를 넣음
    #                         similar에 len(key) >= MIN_FUZZ_LEN and score >= FUZZ_THRESHOLD를 넣음
    #                         same이거나(or) similar이면
    #                           group에 name을 append, placed에 True를 넣고 break
    #         ⑥ 안쪽 루프가 끝났는데 placed가 False이면 groups에 [name]을 append   ← 새 그룹
    #   힌트: ⑦ 이름 → 대표명 — canon을 빈 dict로 두고
    #            그룹마다, 그 안의 이름마다 canon[name]에 group[0]을 넣음
    #            canon을 return
    #   힌트: 짧은 키는 한 글자 차이도 크므로 MIN_FUZZ_LEN보다 짧으면 유사도로 병합하지 않음
    #   힌트: 확인
    #         resolve(["아틀라스", "아틀라스 프로젝트"])["아틀라스"] → "아틀라스 프로젝트"
    #         --prebuilt 실행에서 merged_examples, nodes_after_merge 확인
    groups = []
    for name in longest_first(names):   # 긴 표기부터 → 그룹의 첫 이름이 대표명
        key = norm_key(name)
        placed = False
        for group in groups:
            group_key = norm_key(group[0])
            same = key == group_key
            score = fuzz.ratio(key, group_key)
            similar = len(key) >= MIN_FUZZ_LEN and score >= FUZZ_THRESHOLD
            if same or similar:
                group.append(name)
                placed = True
                break
        if not placed:   # 맞는 그룹이 없으면 새 그룹
            groups.append([name])

    canon = {}
    for group in groups:
        for name in group:
            canon[name] = group[0]
    return canon


def extract_prompt(doc):
    """문서 1건의 추출 대화(메시지 리스트)를 만듦.

    입력: doc: 문서 dict
    반환: 메시지 리스트
    """
    content = EXTRACT + "[" + doc["title"] + "] " + doc["text"]
    return [{"role": "user", "content": content}]


def add_mentions(parsed, doc_id, raw):
    """추출 JSON 하나에서 엔티티와 관계를 꺼내 raw 리스트에 붙임.

    입력
      parsed: rag.parse_json의 결과 dict
      doc_id: 문서 번호
      raw: 언급 리스트(여기에 붙임)
    반환: 없음
    - 언급 = {"kind": "entity", "name", "type", "doc_id"}
             또는 {"kind": "relation", "head", "relation", "tail", "doc_id"}
    - 이름이 비었거나 글이 아닌 항목은 건너뜀(모델이 형식을 어긴 경우)
    """
    # dict.get(키, 기본값): 키가 있으면 그 값, 없으면 기본값(기본값을 안 주면 None)
    entities = parsed.get("entities", [])
    relations = parsed.get("relations", [])
    if type(entities) != list:
        entities = []
    if type(relations) != list:
        relations = []
    for item in entities:
        # 이름이 글(str)이고 비어 있지 않은 항목만 받음
        if type(item) == dict and type(item.get("name")) == str and item["name"].strip() != "":
            raw.append({"kind": "entity", "name": item["name"].strip(),
                        "type": str(item.get("type", "")), "doc_id": doc_id})
    for item in relations:
        if type(item) != dict:
            continue
        head = item.get("head")
        tail = item.get("tail")
        if type(head) == str and type(tail) == str and head.strip() != "" and tail.strip() != "":
            raw.append({"kind": "relation", "head": head.strip(),
                        "relation": str(item.get("relation", "")),
                        "tail": tail.strip(), "doc_id": doc_id})


def extract_all(llm, docs):
    """문서마다 LLM으로 엔티티, 관계를 추출(문서 1건 = 호출 1회).

    입력
      llm: rag.start_llm의 반환값
      docs: 문서 리스트
    반환: {"raw": 언급 리스트, "fails": JSON을 읽지 못한 문서 수}
    """
    batch = []
    for doc in docs:
        batch.append(extract_prompt(doc))
    outputs = rag.llm_chat(llm, batch, 400, "extract")   # 문서마다 최대 400토큰
    raw = []
    fails = 0
    for i in range(len(docs)):
        parsed = rag.parse_json(outputs[i])
        if parsed is None:          # JSON 형식 위반 → 실패 수만 셈
            fails = fails + 1
            continue
        add_mentions(parsed, docs[i]["doc_id"], raw)
    return {"raw": raw, "fails": fails}


def mention_names(raw):
    """언급에 나온 이름을 모두 모음(엔티티 → 관계 head → 관계 tail 순서).

    입력: raw: 언급 리스트
    반환: 이름 리스트(중복 있음)
    """
    names = []
    for item in raw:
        if item["kind"] == "entity":
            names.append(item["name"])
    for item in raw:
        if item["kind"] == "relation":
            names.append(item["head"])
    for item in raw:
        if item["kind"] == "relation":
            names.append(item["tail"])
    return names


def add_unique(values, value):
    """리스트에 값이 없을 때만 붙임.

    입력: values: 리스트, value: 값
    반환: 없음
    """
    if value not in values:
        values.append(value)


def pair_key(name_a, name_b):
    """방향 없는 간선의 키: 두 이름을 사전 순으로 놓고 탭으로 이음.

    입력: name_a, name_b: 노드 이름
    반환: 문자열
    """
    if name_a < name_b:
        return name_a + "\t" + name_b
    return name_b + "\t" + name_a


def add_node(graph, name):
    """노드가 없으면 만듦.

    입력: graph: 그래프 dict, name: 노드 이름
    반환: 노드 dict {"types": [...], "docs": [...]}
    """
    if name not in graph["nodes"]:
        graph["nodes"][name] = {"types": [], "docs": []}
    return graph["nodes"][name]


def build_graph(raw, canon):
    """언급을 대표명으로 바꿔 그래프(dict)를 만듦.

    입력
      raw: 언급 리스트
      canon: 이름 → 대표명 (resolve의 결과)
    반환: 그래프 dict
      nodes: 이름 → {"types": 유형 리스트, "docs": 문서 번호 리스트}
      edges: 간선 키 → {"u", "v", "head", "rels": 관계 리스트, "docs": 문서 번호 리스트}
    - 같은 두 노드 사이의 관계는 간선 하나에 모음, 자기 자신으로 가는 관계는 버림
    """
    graph = {"nodes": {}, "edges": {}}
    for item in raw:
        if item["kind"] == "entity":
            node = add_node(graph, canon[item["name"]])
            add_unique(node["types"], item["type"])
            add_unique(node["docs"], item["doc_id"])
    for item in raw:
        if item["kind"] != "relation":
            continue
        head = canon[item["head"]]
        tail = canon[item["tail"]]
        if head == tail:                  # 병합 뒤 같은 노드가 된 관계는 버림
            continue
        add_unique(add_node(graph, head)["docs"], item["doc_id"])
        add_unique(add_node(graph, tail)["docs"], item["doc_id"])
        key = pair_key(head, tail)
        if key not in graph["edges"]:     # 처음 보는 두 노드 → 간선 새로 만듦
            graph["edges"][key] = {"u": head, "v": tail, "head": head, "rels": [], "docs": []}
        edge = graph["edges"][key]
        add_unique(edge["rels"], item["relation"])
        add_unique(edge["docs"], item["doc_id"])
    return graph


def precision_recall(predicted, gold):
    """정밀도 = 맞힌 수 ÷ 예측 수(예측이 없으면 0), 재현율 = 맞힌 수 ÷ 정답 수.

    입력: predicted, gold: 키 리스트(중복 없음)
    반환: {"precision", "recall"}
    """
    hit = 0
    for key in predicted:
        if key in gold:
            hit = hit + 1
    precision = 0.0
    if len(predicted) > 0:
        precision = hit / len(predicted)
    return {"precision": precision, "recall": hit / len(gold)}


def score_vs_gold(graph, gold):
    """정답 그래프와 비교(엔티티 = 정규화 키, 관계 = 두 끝 키의 쌍, 방향 무시).

    입력
      graph: build_graph의 결과
      gold: data/gold_graph.json의 내용
    반환: dict(엔티티, 관계의 정밀도와 재현율, 빠진 관계 예 15개)
    """
    gold_entities = []
    for entity in gold["entities"]:
        add_unique(gold_entities, norm_key(entity["name"]))   # TODO(1)
    pred_entities = []
    for name in graph["nodes"]:
        add_unique(pred_entities, norm_key(name))             # TODO(1)
    gold_relations = []
    for relation in gold["relations"]:
        add_unique(gold_relations, pair_key(norm_key(relation["head"]), norm_key(relation["tail"])))
    pred_relations = []
    for key in graph["edges"]:
        edge = graph["edges"][key]
        add_unique(pred_relations, pair_key(norm_key(edge["u"]), norm_key(edge["v"])))
    entity_score = precision_recall(pred_entities, gold_entities)
    relation_score = precision_recall(pred_relations, gold_relations)
    missing = []                          # 정답에만 있는 관계
    for key in gold_relations:
        if key not in pred_relations:
            missing.append(key.replace("\t", " - "))
    return {"entity_precision": entity_score["precision"], "entity_recall": entity_score["recall"],
            "relation_precision": relation_score["precision"],
            "relation_recall": relation_score["recall"],
            "missing_relations": sorted(missing)[:15]}


def contained_pairs(graph):
    """병합하지 않은 후보: 한 노드의 키가 다른 노드의 키 안에 들어 있는 쌍(사람이 판단할 몫).

    입력: graph: build_graph의 결과
    반환: [짧은 이름, 긴 이름] 리스트(최대 12개)
    - 예: '감속기'와 '하모닉 감속기'는 같은 개체일 수도, 다른 개체일 수도 있음
    """
    names = []
    for name in graph["nodes"]:
        names.append(name)
    pairs = []
    for short in names:
        for long in names:
            short_key = norm_key(short)                       # TODO(1)
            long_key = norm_key(long)                         # TODO(1)
            if len(short_key) >= 2 and short_key != long_key and short_key in long_key:
                pairs.append([short, long])
    return pairs[:12]


def to_networkx(graph):
    """그래프 dict를 networkx 그래프로 옮김(커뮤니티 탐지와 그림에 씀).

    입력: graph: build_graph의 결과
    반환: networkx.Graph
    """
    nx_graph = nx.Graph()
    for name in graph["nodes"]:
        nx_graph.add_node(name)
    for key in graph["edges"]:
        edge = graph["edges"][key]
        nx_graph.add_edge(edge["u"], edge["v"])
    return nx_graph


def find_communities(nx_graph):
    """Louvain으로 커뮤니티를 찾음.

    입력: nx_graph: networkx 그래프
    반환: 커뮤니티 리스트, 커뮤니티 = 노드 이름 리스트(가나다순)
    """
    found = nx.community.louvain_communities(nx_graph, seed=LOUVAIN_SEED)
    communities = []
    for members in found:
        communities.append(sorted(members))
    return communities


def community_triples(graph, members):
    """커뮤니티 안의 간선을 'head -[관계]- tail' 줄로 만듦(앞에서 40줄까지).

    입력: graph: 그래프 dict, members: 노드 이름 리스트
    반환: 문자열 리스트
    """
    lines = []
    for key in graph["edges"]:
        edge = graph["edges"][key]
        if edge["u"] in members and edge["v"] in members:
            relation = "/".join(sorted(edge["rels"]))
            lines.append(edge["u"] + " -[" + relation + "]- " + edge["v"])
    return lines[:40]


def community_docs(docs, members):
    """커뮤니티 노드와 제목이 같은 문서(그 개체를 소개하는 문서)의 글을 모음.

    입력: docs: 문서 리스트, members: 노드 이름 리스트
    반환: '[문서 번호] 글' 문자열 리스트
    - 트리플에는 개체의 유형과 소속(예: 어느 회사의 연구 조직인지)이 빠지기 쉬워 원문으로 채움
    """
    texts = []
    for doc in docs:
        if doc["title"] in members:
            texts.append("[" + doc["doc_id"] + "] " + doc["text"])
    return texts


def summarize_communities(llm, graph, communities, docs):
    """노드 3개 이상인 커뮤니티마다 LLM으로 요약 보고서를 씀(커뮤니티 1개 = 호출 1회).

    입력
      llm: rag.start_llm의 반환값
      graph: 그래프 dict
      communities: find_communities의 결과
      docs: 문서 리스트(요약에 개체 소개 문서를 함께 넣음)
    반환: 요약 리스트, 요약 = {"cid": 커뮤니티 번호, "members": 노드 이름 리스트, "summary": 글}
    """
    batch = []
    kept = []
    for cid in range(len(communities)):
        members = communities[cid]
        if len(members) < MIN_SUMMARY_NODES:   # 작은 커뮤니티는 생략
            continue
        lines = community_triples(graph, members)
        texts = community_docs(docs, members)
        content = ("다음은 지식 그래프의 한 커뮤니티다. 관계 목록과 근거 문서를 보고 "
                   "한국어 요약 보고서를 쓰라.\n"
                   "규칙: 개체마다 한 줄씩 '이름(유형, 소속 조직): 그 개체의 관계 사실'로 쓸 것. "
                   "관계 하나하나를 빠뜨리지 말 것. 고유명사는 그대로 쓸 것.\n"
                   "관계 목록:\n" + "\n".join(lines) + "\n\n근거 문서:\n" + "\n".join(texts))
        batch.append([{"role": "user", "content": content}])
        kept.append(cid)
    outputs = rag.llm_chat(llm, batch, SUMMARY_TOKENS, "community_summary")
    summaries = []
    for i in range(len(kept)):
        cid = kept[i]
        summaries.append({"cid": cid, "members": communities[cid], "summary": outputs[i]})
    return summaries


def graph_to_json(built):
    """그래프를 저장할 꼴(ex09, ex10이 읽는 꼴)로 바꿈.

    입력: built: run_with_llm의 결과
    반환: dict {"docs", "json_fail_docs", "nodes", "edges", "communities", "raw"}
    """
    graph = built["graph"]
    nodes = []
    for name in graph["nodes"]:
        node = graph["nodes"][name]
        nodes.append({"name": name, "types": sorted(node["types"]), "docs": sorted(node["docs"])})
    edges = []
    for key in graph["edges"]:
        edge = graph["edges"][key]
        edges.append({"u": edge["u"], "v": edge["v"], "head": edge["head"],
                      "rels": sorted(edge["rels"]), "docs": sorted(edge["docs"])})
    return {"docs": built["docs"], "json_fail_docs": built["fails"], "nodes": nodes, "edges": edges,
            "communities": built["summaries"], "raw": built["raw"]}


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
    """실행 인자에 따라 구축(또는 병합만) → 지표 → 저장 → 그림 → 검증.

    입력: 없음
    반환: 없음
    """
    args = setup_args()
    gold = ax.load_json(ax.data_path("gold_graph.json"))
    if args.prebuilt:
        built = run_from_prebuilt()             # TODO(1), TODO(2)
    else:
        built = run_with_llm(args.docs)         # TODO(1), TODO(2)
    metrics = run_metrics(built, gold)          # TODO(1)
    log_metrics(metrics)
    save_results(metrics, built)
    viz_graph(built)
    debug_check(metrics, args)


def setup_args():
    """실행 인자를 읽음.

    입력: 없음
    반환: 인자 묶음(prebuilt: 미리 넣어 둔 추출 결과로 병합만, docs: 앞 문서 N건만, 0이면 전체)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--prebuilt", action="store_true")
    parser.add_argument("--docs", type=int, default=0)   # 0이면 문서 전체
    return parser.parse_args()


def run_merge(raw):
    """병합 → 그래프 → 커뮤니티 탐지(LLM 없음).

    입력: raw: 언급 리스트
    반환: dict {"raw", "canon", "graph", "communities", "raw_unique_names"}
    """
    names = mention_names(raw)
    canon = resolve(names)                      # TODO(2)
    graph = build_graph(raw, canon)
    communities = find_communities(to_networkx(graph))
    return {"raw": raw, "canon": canon, "graph": graph, "communities": communities,
            "raw_unique_names": len(longest_first(names))}


def run_from_prebuilt():
    """data/kg_prebuilt.json의 추출 결과(문서 80건)로 병합부터 다시 함.

    입력: 없음
    반환: run_merge의 결과 + mode, docs, fails, summaries, ledger
    """
    prebuilt = ax.load_json(PREBUILT)
    built = run_merge(prebuilt["raw"])          # TODO(1), TODO(2)
    built["mode"] = "prebuilt"
    built["docs"] = prebuilt["docs"]
    built["fails"] = prebuilt["json_fail_docs"]
    built["summaries"] = []                     # 요약은 LLM이 필요해 이 모드에서는 하지 않음
    built["ledger"] = None
    print(f"[안내] 미리 추출한 언급 {len(prebuilt['raw'])}개로 병합, 비교, 커뮤니티만 실행")
    return built


def run_with_llm(n_docs):
    """LLM으로 추출 → 병합 → 커뮤니티 → 요약(구축 전체).

    입력: n_docs: 쓸 문서 수(0이면 전체)
    반환: run_merge의 결과 + mode, docs, fails, summaries, ledger, 시간
    """
    docs = rag.load_corpus()
    if n_docs > 0:
        docs = docs[:n_docs]                    # 슬라이스: 앞에서 n_docs건
    start = time.time()
    rag.build_vector_index(rag.build_chunks(docs, "sent200"))   # 비교 기준: 벡터 인덱스 구축
    vector_sec = time.time() - start
    llm = rag.start_llm("ex07_llm.log")
    start = time.time()
    extracted = extract_all(llm, docs)
    built = run_merge(extracted["raw"])         # TODO(1), TODO(2)
    built["summaries"] = summarize_communities(llm, built["graph"], built["communities"], docs)
    built["graph_build_sec"] = round(time.time() - start, 1)
    built["vector_index_sec"] = round(vector_sec, 2)
    rag.stop_llm(llm)
    built["mode"] = "llm"
    built["docs"] = len(docs)
    built["fails"] = extracted["fails"]
    built["ledger"] = llm["ledger"]
    return built


def run_metrics(built, gold):
    """병합 전후 노드 수, 정답 비교, 커뮤니티 수, 비용을 한 dict로 모음.

    입력: built: run_from_prebuilt 또는 run_with_llm의 결과, gold: 정답 그래프
    반환: 지표 dict
    """
    graph = built["graph"]
    merged = []                                 # 병합된 예: [원래 이름, 대표명]
    for name in built["canon"]:
        if built["canon"][name] != name and len(merged) < 12:
            merged.append([name, built["canon"][name]])
    metrics = {"mode": built["mode"], "docs": built["docs"], "json_fail_docs": built["fails"],
               "raw_mentions": len(built["raw"]), "raw_unique_names": built["raw_unique_names"],
               "nodes_after_merge": len(graph["nodes"]), "edges": len(graph["edges"]),
               "merged_examples": merged,
               "unmerged_candidates": contained_pairs(graph),
               "communities": len(built["communities"]),
               "summarized_communities": len(built["summaries"])}
    scores = score_vs_gold(graph, gold)         # TODO(1)
    for key in scores:
        metrics[key] = scores[key]
    if built["ledger"] is not None:
        metrics["vector_index_sec"] = built["vector_index_sec"]
        metrics["graph_build_sec"] = built["graph_build_sec"]
        metrics["ledger"] = built["ledger"]
    return metrics


def log_metrics(metrics):
    """지표를 화면에 출력(실수는 소수 셋째 자리).

    입력: metrics: 지표 dict
    반환: 없음
    """
    for key in metrics:
        value = metrics[key]
        if type(value) == float:
            value = round(value, 3)
        print(f"  {key}: {value}")


def save_results(metrics, built):
    """지표와 그래프를 results/에 저장(그래프는 LLM으로 구축했을 때만).

    입력: metrics: 지표 dict, built: 구축 결과
    반환: 없음
    """
    ax.save_json(metrics, ax.result_path("ex07_kg_metrics.json"))
    if built["mode"] == "llm":
        data = graph_to_json(built)
        ax.save_json(data, ax.result_path("ex07_graph.json"))
        print("저장: results/ex07_graph.json (ex09, ex10이 문서 80건 그래프일 때 읽음)")


def viz_graph(built):
    """그래프 그림을 results/ex07_graph.png로 저장(노드 색 = 커뮤니티).

    입력: built: 구축 결과
    반환: 없음
    """
    rag.set_korean_font(plt)
    nx_graph = to_networkx(built["graph"])
    color_of = {}                               # 노드 이름 → 커뮤니티 번호(색)
    for cid in range(len(built["communities"])):
        for name in built["communities"][cid]:
            color_of[name] = cid
    colors = []
    for name in nx_graph.nodes:
        colors.append(color_of[name])
    fig = plt.figure(figsize=(11, 8))
    positions = nx.spring_layout(nx_graph, seed=7, k=0.6)   # 노드 위치(씨앗 고정)
    nx.draw_networkx(nx_graph, positions, node_color=colors, cmap="tab20", node_size=260,
                     font_size=7, edge_color="#bbbbbb", font_family=plt.rcParams["font.family"])
    plt.axis("off")
    title = f"KG: 노드 {nx_graph.number_of_nodes()}, 간선 {nx_graph.number_of_edges()}, "
    plt.title(title + f"커뮤니티 {len(built['communities'])}")
    fig.tight_layout()
    fig.savefig(ax.result_path("ex07_graph.png"), dpi=130)


def debug_check(metrics, args):
    """병합 규칙과 정답 비교 결과를 확인 → [PASS].

    입력: metrics: 지표 dict, args: 실행 인자
    반환: 없음
    """
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert norm_key("아틀라스 프로젝트") == "아틀라스", "norm_key: 공백과 '프로젝트' 제거"
    assert norm_key("제어팀은") == "제어팀", "norm_key: 끝의 조사 제거"
    assert norm_key("HB-Arm 7") == "hb-arm7", "norm_key: 공백 제거, 소문자"
    canon = resolve(["아틀라스", "아틀라스 프로젝트", "HB-Arm 7", "HB-Arm7", "제어팀", "비전팀"])
    assert canon["아틀라스"] == "아틀라스 프로젝트", "resolve: 키가 같으면 긴 표기로 병합"
    assert canon["HB-Arm7"] == "HB-Arm 7", "resolve: 키가 같으면 병합"
    assert canon["제어팀"] == "제어팀", "resolve: 다른 개체는 병합하지 않음"
    assert metrics["nodes_after_merge"] <= metrics["raw_unique_names"], "병합 뒤 노드 수는 늘지 않음"
    if args.prebuilt or args.docs == 0:         # 문서 80건 전체일 때만 정답 그래프와 비교
        assert metrics["entity_recall"] >= 0.8, "엔티티 재현율 0.8 이상"
        assert metrics["relation_recall"] >= 0.8, "관계 재현율 0.8 이상"
        assert metrics["communities"] >= 5, "커뮤니티 5개 이상"
    print("[PASS] ex07")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
