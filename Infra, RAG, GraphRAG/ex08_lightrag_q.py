"""ex08 LightRAG로 같은 코퍼스의 그래프 구축과 질의 (M8 실습 1 선택)

학습 목표
- 라이브러리(LightRAG)에 로컬 함수 2개만 꽂아 인덱싱과 질의 모드를 체험
  - 생성: 이 실습의 llama-server(rag.llm_chat), 임베딩: bge-m3(rag.embed) → 모델을 따로 올리지 않음
  - 인덱싱: 엔티티와 관계 추출, 병합, 키와 값, 벡터, 그래프 저장을 라이브러리가 함
- 질의 모드 4개 비교: naive(벡터만), local(엔티티 중심), global(관계 중심), hybrid(local + global)
- ex07 직접 구현과 노드, 간선 수, LLM 호출 수, 시간을 비교

TODO (q에서 비우는 함수 2개, LightRAG 준비, 문서 넣기, 그래프 읽기, 저장은 제공)
- TODO(1) lightrag_llm: LightRAG가 넘긴 system, 이전 대화, 이번 질문을 메시지로 묶어 rag.llm_chat으로 답을 받음
- TODO(2) run_queries: 모드마다 질문을 보내 답을 받고 정답 문자열이 모두 들어 있는지 채점

- 기호
  LightRAG: 경량 GraphRAG 라이브러리(lightrag-hku)
  naive, local, global, hybrid: LightRAG의 질의 모드
  top_k: 질의 때 가져올 엔티티, 관계 수
  gleaning: 추출 뒤 빠진 것을 다시 묻는 호출(LightRAG 기본 1회)
  async, await: 라이브러리가 요구하는 비동기 함수 표시(아래 주석에 풀이)
  graphml: 그래프를 저장하는 파일 형식
  contains_all: 정답 문자열이 답에 모두 들어 있으면 정답으로 보는 판정
실행: pyc ex08_lightrag_q.py             (문서 80건 전체, 다중 홉 질문 20개, 약 8분 30초)
      pyc ex08_lightrag_q.py --docs 10   (앞 문서 10건만 넣어 구축을 짧게 확인, 약 3분 30초)
        질문 20개의 정답 문서가 앞 10건에 없어 정답률이 0 근처로 나옴 → 모드 비교는 전체 80건으로
      lightrag 설치가 필요함(README_LINUX.md 4절 M8 명령 아래 'ex08 lightrag 설치')
산출: results/ex08_lightrag.json
      작업 폴더: week5/_lightrag_work, RunPod에서는 /root/_lightrag_work (실행마다 다시 만듦)
"""

import argparse
import asyncio
import os
import shutil
import time

import networkx as nx
from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc

import axlab_common as ax
import rag_common as rag

WORK = os.path.join(ax.HERE, "_lightrag_work")   # LightRAG 작업 폴더(실행마다 지우고 새로 만듦)
if ax.HERE.startswith("/workspace") and os.access("/root", os.W_OK):   # RunPod일 때만
    # 볼륨(/workspace)에서는 파일 이름을 바꿀 수 없어 LightRAG의 저장(임시 파일 → 이름 바꾸기)이 실패함
    # → 작업 폴더만 컨테이너 디스크(/root)에 둠 (결과 파일은 그대로 week5/results)
    WORK = os.path.join("/root", "_lightrag_work")
MODES = ["naive", "local", "global", "hybrid"]
LLM_TOKENS = 1024     # LightRAG 호출 하나의 최대 생성 토큰 수
STATE = {"llm": None}  # 아래 두 함수가 쓸 LLM(main에서 넣음)


# async def: LightRAG가 이 함수를 'await 함수(...)'로 부르기 때문에 붙임(비동기 함수 표시)
# **options: LightRAG가 더 넘기는 이름 있는 인자(쓰지 않음)를 모두 받아 둠
async def lightrag_llm(prompt, system_prompt=None, history_messages=None, **options):
    """LightRAG가 부르는 생성 함수: 메시지를 묶어 이 실습의 LLM 서버에 보냄.

    입력
      prompt: 이번 질문(추출 지시, 요약 지시, 답변 지시 등)
      system_prompt: 시스템 메시지(없으면 None)
      history_messages: 이전 대화 메시지 리스트(없으면 None)
      options: LightRAG가 더 넘기는 인자(쓰지 않음)
    반환: 답 문자열
    """
    # TODO(1): system, 이전 대화, 이번 질문을 메시지로 묶어 rag.llm_chat으로 답을 받음
    #   힌트: 메시지 = {"role": 역할, "content": 글} dict
    #         대화 = 메시지 리스트 (system → 이전 대화 → 이번 질문 순서)
    #         rag.llm_chat(llm, 대화의 리스트, 최대 토큰 수, 단계 이름) = 답의 리스트
    #   힌트: ① messages를 빈 리스트로 둠
    #         ② system_prompt가 있으면 {"role": "system", "content": system_prompt}를 append
    #         ③ history_messages가 있으면 그 안의 메시지를 하나씩 append
    #         ④ {"role": "user", "content": prompt}를 append
    #         ⑤ answers에 rag.llm_chat(STATE["llm"], [messages], LLM_TOKENS, "lightrag")의 결과를 넣음
    #            ← 대화 1건을 리스트에 담아 보냄 → 답도 1개짜리 리스트
    #         ⑥ answers[0]을 return
    #   힌트: system_prompt, history_messages는 None일 수 있음
    #         → if system_prompt: 처럼 값이 있을 때만 넣음
    #   힌트: 실행하면 구축 줄의 'LLM n회'가 문서 수 이상
    messages = []
    if system_prompt:   # None일 수 있으니 값이 있을 때만
        messages.append({"role": "system", "content": system_prompt})
    if history_messages:
        for message in history_messages:
            messages.append(message)
    messages.append({"role": "user", "content": prompt})
    answers = rag.llm_chat(STATE["llm"], [messages], LLM_TOKENS, "lightrag")   # 대화 1건 → 답 1개
    return answers[0]


async def lightrag_embed(texts):   # async def: LightRAG가 await로 부름
    """LightRAG가 부르는 임베딩 함수: bge-m3로 글 리스트를 벡터로 바꿈.

    입력: texts: 글 리스트
    반환: 임베딩 행렬(글 수 × 1,024)
    """
    return rag.embed(list(texts))


def run_queries(light, golden):
    """모드마다 질문을 보내 답을 받고 채점.

    입력
      light: LightRAG 객체
      golden: 질문 리스트
    반환: {"accuracy": 모드 → 정답률, "rows": 질문마다 행}
    - 행 = {"mode", "qid", "type", "ok", "answer"(앞 300자)}
    """
    # TODO(2): 모드마다 질문을 보내 답을 받고 정답 문자열이 모두 들어 있는지 채점
    #   힌트: golden = 질문 dict의 리스트
    #         item["q"] = 질문
    #         item["answer_all"] = 답에 모두 들어 있어야 할 문자열 리스트
    #         item["qid"], item["type"] = 문항 번호, 질문 유형
    #   힌트: 쓰는 도구
    #         query_param(mode) = 그 모드의 질의 설정
    #         light.query(질문, param=설정) = LightRAG의 답
    #         rag.contains_all(답, 문자열 리스트) = 모두 들어 있으면 True
    #   힌트: ① accuracy를 빈 dict로, rows를 빈 리스트로 둠
    #         ② 바깥 루프: for mode in MODES:
    #         ③ 바깥 루프 안: correct를 0으로 둠
    #         ④ 안쪽 루프: for item in golden:
    #         ⑤ 안쪽 루프 안: param에 query_param(mode)를 넣음
    #                         answer에 str(light.query(item["q"], param=param))을 넣음
    #                         ok에 rag.contains_all(answer, item["answer_all"])을 넣음
    #                         ok이면 correct에 1을 더함
    #                         rows에 키가 mode, qid, type, ok, answer인 dict를 append
    #                           answer 값은 answer[:300]                 ← 슬라이스: 앞 300자만 저장
    #         ⑥ 안쪽 루프가 끝나면 accuracy[mode]에 round(correct / len(golden), 3)을 넣음
    #            print(f"  {mode:7s} 정답률 {accuracy[mode]}")           ← {mode:7s}: 7칸에 맞춤
    #         ⑦ 바깥 루프가 끝나면 {"accuracy": accuracy, "rows": rows}를 return
    #   힌트: 실행하면 모드 4개의 정답률이 모드마다 나옴
    accuracy = {}
    rows = []
    for mode in MODES:
        correct = 0
        for item in golden:
            param = query_param(mode)
            answer = str(light.query(item["q"], param=param))
            ok = rag.contains_all(answer, item["answer_all"])
            if ok:
                correct = correct + 1
            rows.append({"mode": mode, "qid": item["qid"], "type": item["type"],
                         "ok": ok, "answer": answer[:300]})
        accuracy[mode] = round(correct / len(golden), 3)
        print(f"  {mode:7s} 정답률 {accuracy[mode]}")
    return {"accuracy": accuracy, "rows": rows}


def query_param(mode):
    """질의 설정: 모드와 컨텍스트 상한(요청 하나가 서버 컨텍스트 8,192토큰을 넘지 않게).

    입력: mode: 질의 모드
    반환: QueryParam 객체
    """
    return QueryParam(mode=mode, top_k=20, chunk_top_k=5, max_entity_tokens=1500,
                      max_relation_tokens=1500, max_total_tokens=5000, enable_rerank=False)


def make_lightrag():
    """작업 폴더를 새로 만들고 LightRAG를 준비함.

    입력: 없음
    반환: LightRAG 객체
    """
    shutil.rmtree(WORK, ignore_errors=True)   # 이전 작업 폴더를 지움
    os.makedirs(WORK)
    embedding = EmbeddingFunc(embedding_dim=1024, max_token_size=8192, func=lightrag_embed)
    light = LightRAG(working_dir=WORK, llm_model_func=lightrag_llm, llm_model_max_async=1,
                     embedding_func=embedding, summary_context_size=4000,
                     summary_max_tokens=500, addon_params={"language": "Korean"})
    asyncio.run(light.initialize_storages())  # 저장소 준비(라이브러리가 비동기 함수만 줌)
    return light


def find_graph_file():
    """작업 폴더에서 LightRAG가 저장한 그래프 파일(graphml)을 찾음.

    입력: 없음
    반환: 파일 경로, 없으면 ""
    """
    for folder_info in os.walk(WORK):          # 하위 폴더까지 차례로 봄
        folder = folder_info[0]
        files = folder_info[2]
        if "graph_chunk_entity_relation.graphml" in files:
            return os.path.join(folder, "graph_chunk_entity_relation.graphml")
    return ""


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
    """LLM 켜기 → LightRAG 준비 → 문서 넣기 → 모드별 질의 → 저장 → 검증.

    입력: 없음
    반환: 없음
    """
    args = setup_args()
    llm = rag.start_llm("ex08_llm.log")
    STATE["llm"] = llm
    light = make_lightrag()
    build = run_insert(light, args.docs)          # TODO(1)
    golden = setup_golden(args.questions)
    result = run_queries(light, golden)           # TODO(1), TODO(2)
    asyncio.run(light.finalize_storages())        # 저장소 닫기
    rag.stop_llm(llm)
    report = {"docs": build["docs"], "build_sec": build["seconds"],
              "build_llm_calls": build["calls"], "nodes": build["nodes"], "edges": build["edges"],
              "n_questions": len(golden), "accuracy": result["accuracy"],
              "ledger": llm["ledger"], "rows": result["rows"]}
    log_compare(report)
    ax.save_json(report, ax.result_path("ex08_lightrag.json"))
    debug_check(report)


def setup_args():
    """실행 인자를 읽음.

    입력: 없음
    반환: 인자 묶음(docs: 앞 문서 N건만, 0이면 전체, questions: 질문 수)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", type=int, default=0)
    parser.add_argument("--questions", type=int, default=20)
    return parser.parse_args()


def setup_golden(count):
    """단일 홉을 뺀 질문 가운데 앞에서 count개(골든셋 순서상 다중 홉 질문).

    입력: count: 질문 수
    반환: 질문 리스트
    """
    golden = []
    for item in ax.load_json(ax.data_path("golden_m8.json")):
        if item["type"] != "single":
            golden.append(item)
    return golden[:count]


def run_insert(light, n_docs):
    """문서를 LightRAG에 넣어 인덱싱(추출, 병합, 저장)하고 그래프 크기를 셈.

    입력: light: LightRAG 객체, n_docs: 문서 수(0이면 전체)
    반환: {"docs", "seconds", "calls", "nodes", "edges"}
    """
    docs = rag.load_corpus()
    if n_docs > 0:
        docs = docs[:n_docs]
    texts = []
    ids = []
    for doc in docs:                          # 문서 본문과 번호를 같은 순서로
        texts.append("[" + doc["title"] + "] " + doc["text"])
        ids.append(doc["doc_id"])
    start = time.time()
    light.insert(texts, ids=ids)              # TODO(1)
    seconds = time.time() - start
    calls = STATE["llm"]["ledger"]["calls"]
    # LightRAG는 생성 함수의 오류를 잡아 로그로만 남기고 진행함 → 호출 0회면 여기서 멈춤
    assert calls > 0, "LLM 호출 0회: lightrag_llm(TODO(1))의 오류를 위 로그에서 확인"
    path = find_graph_file()
    nodes = 0
    edges = 0
    if path != "":
        graph = nx.read_graphml(path)
        nodes = graph.number_of_nodes()
        edges = graph.number_of_edges()
    print(f"LightRAG 구축: 문서 {len(docs)}건, {seconds:.0f}초, LLM {calls}회, "
          f"노드 {nodes}, 간선 {edges}")   # {x:.0f}: 소수점 없이
    return {"docs": len(docs), "seconds": round(seconds, 1), "calls": calls,
            "nodes": nodes, "edges": edges}


def log_compare(report):
    """ex07 직접 구현의 결과가 있으면 나란히 출력.

    입력: report: 이 실습의 결과
    반환: 없음
    """
    path = ax.result_path("ex07_kg_metrics.json")
    if not os.path.exists(path):
        return
    mine = ax.load_json(path)
    if "ledger" not in mine:                  # ex07을 --prebuilt로 돌렸으면 비용 기록이 없음
        return
    print(f"ex07 직접 구현: 문서 {mine['docs']}건, {mine['graph_build_sec']}초, "
          f"LLM {mine['ledger']['calls']}회, 노드 {mine['nodes_after_merge']}, 간선 {mine['edges']}")


def debug_check(report):
    """구축과 질의가 끝까지 돌았는지 확인 → [PASS].

    입력: report: 결과 dict
    반환: 없음
    """
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert report["build_llm_calls"] >= report["docs"], "문서마다 추출 호출이 1회 이상"
    assert report["nodes"] > 0, "그래프 노드가 있어야 함"
    assert len(report["rows"]) == len(MODES) * report["n_questions"], "모드마다 모든 질문에 답"
    print("[PASS] ex08")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
