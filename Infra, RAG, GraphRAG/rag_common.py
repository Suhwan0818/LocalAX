"""수업 5 M7, M8 실습 검색 부품: 코퍼스, 청킹, 임베딩, 벡터 검색, BM25, RRF, 리랭커, 지표, LLM 답 생성, 그래프 글꼴

- 실습 파일은 이 모듈을 rag라는 이름으로 불러 씀: import rag_common as rag
- 실습 파일(ex04~ex10)은 이 모듈의 부품을 조립해 쓰고, 그 실습의 핵심만 TODO로 비움
- 모델은 모두 로컬(HF 캐시)
    임베딩   BAAI/bge-m3 (GPU, 16비트 실수로 올려 메모리를 아낌)
    리랭커   BAAI/bge-reranker-v2-m3 (GPU, 16비트 실수)
    생성     llama-server로 켠 Qwen3.5-4B (serving_utils.py) — HTTP로 부름
- 환경 변수(선택)
    AX_EMBED    임베딩 모델 이름
    AX_RERANK   리랭커 모델 이름
    AX_DEVICE   cpu로 주면 GPU가 있어도 CPU에서 계산
    AX_FP16     0으로 주면 임베딩, 리랭커를 32비트 실수로 올림(메모리 약 2배)
- BM25는 덱 'BM25 ① 희귀도(IDF)' ~ 'BM25 ⑤ 토큰 점수 결론'의 식으로 직접 계산, rank_bm25는 대조용
- 약속
  - 색인(벡터, BM25)과 LLM은 dict 하나로 다룸: build_…, start_…가 만들고 다른 함수에 넘김
  - 검색 결과는 hit의 리스트, hit = {"index": 청크 번호, "score": 점수} (점수 큰 순)
  - 청크 번호 = build_chunks가 돌려준 리스트에서의 순번(0부터)

기호
  코퍼스: 검색 대상 문서 전체
  청크: 문서를 잘라 만든 검색 단위
  임베딩: 글을 숫자 벡터로 바꾼 것
  d: 임베딩 차원(bge-m3는 1,024)
  N: 청크 수
  코사인: 두 벡터의 방향이 같은 정도(−1 ~ 1), 길이 1로 맞춘 벡터끼리는 내적과 같음
  BM25: 낱말이 겹치는 정도로 점수를 매기는 검색
  IDF: 희귀도(드문 낱말일수록 큼)
  tf: 청크 안에서 그 토큰이 나온 횟수
  n(t): 토큰 t가 든 청크 수
  |d|: 청크의 토큰 수
  avgdl: 청크 평균 토큰 수
  k1: 빈도 포화 손잡이
  b: 길이 보정 손잡이
  K: 길이 보정이 들어간 포화 기준
  RRF: 여러 검색 결과를 순위만으로 합치는 방법(Reciprocal Rank Fusion)
  c: RRF 식의 상수(기본 60)
  리랭커: (질문, 청크) 쌍을 함께 읽고 관련도를 다시 매기는 모델(교차 인코더)
  recall@k: 정답 문서 중 상위 k 안에 든 비율
  MRR: 첫 정답 문서 순위의 역수
  장부(ledger): LLM 호출 수, 토큰 수, 걸린 시간 기록
자가 점검: pyc rag_common.py   (덱 BM25 손계산 표를 다시 계산, GPU 불필요)
"""

import json
import math
import os
import re
import sys
import time
import warnings

import numpy
import torch

import axlab_common as ax   # HF 캐시 위치를 먼저 정함 → 모델 라이브러리보다 앞에서 불러옴
import serving_utils

# bge-m3 저장소에는 가중치가 pytorch_model.bin뿐이라, 그대로 두면 transformers가 모델을 올린 뒤
# 같은 가중치의 safetensors판(2.27GB)을 백그라운드로 또 받음 → 받지 않게 끔 (모델은 지금처럼 bin으로 올림)
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

from kiwipiepy import Kiwi
from matplotlib import font_manager
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from sentence_transformers import SentenceTransformer

EMBED_MODEL = ax.env_or_default("AX_EMBED", "BAAI/bge-m3")                  # 임베딩 모델
RERANK_MODEL = ax.env_or_default("AX_RERANK", "BAAI/bge-reranker-v2-m3")    # 리랭커 모델
NO_ANSWER = "문서에 근거 없음"       # 근거가 없을 때 모델이 내야 하는 답
BM25_K1 = 1.2    # tf가 아주 커지면 TF항은 k1 + 1 = 2.2에 가까워짐 (덱 'BM25 ② 빈도 포화(TF)'의 상한)
BM25_B = 0.75    # 0이면 길이 무시, 1이면 완전 보정 (덱 'BM25 ④ 손잡이 b 변형')
# 형태소 분석에서 남길 품사(내용어)의 앞 글자: 명사, 수사, 대명사, 외국어, 숫자, 한자, 동사, 형용사, 어근, 관형사
KEEP_TAGS = ["NN", "NR", "NP", "SL", "SN", "SH", "VV", "VA", "XR", "MM"]
# 그래프에 쓸 한글 글꼴 후보(앞에서부터 있는 것을 씀)
KOREAN_FONTS = [
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",            # Linux: fonts-nanum
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",     # Linux: fonts-noto-cjk
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/malgun.ttf",                                # Windows: 맑은 고딕
]
# 한 번 올린 모델을 담아 두고 다시 씀(같은 모델을 두 번 올리지 않게)
STATE = {"embedder": None, "reranker": None, "kiwi": None}


# ---------- 장치 ----------
def device():
    """모델을 올릴 장치를 정함.

    입력: 없음
    반환: "cuda"(GPU) 또는 "cpu"
    - GPU가 있고 환경 변수 AX_DEVICE가 cpu가 아니면 "cuda"
    """
    if torch.cuda.is_available() and ax.env_or_default("AX_DEVICE", "cuda") == "cuda":
        return "cuda"
    return "cpu"


def model_dtype():
    """임베딩, 리랭커 가중치를 올릴 실수 형식을 정함.

    입력: 없음
    반환: torch.float16(16비트 실수) 또는 torch.float32(32비트 실수)
    - 16비트 실수: 숫자 하나를 2바이트로 저장 → GPU 메모리가 32비트 실수의 절반
    - GPU이고 환경 변수 AX_FP16이 0이 아니면 16비트 실수
    """
    if device() == "cuda" and ax.env_or_default("AX_FP16", "1") != "0":
        return torch.float16
    return torch.float32


# ---------- 그래프 글꼴 ----------
def set_korean_font(plt):
    """matplotlib 그래프에서 한글이 깨지지 않게 글꼴을 정함.

    입력: plt: matplotlib.pyplot 모듈
    반환: 쓴 글꼴 파일 경로(문자열), 한글 글꼴이 없으면 ""
    - 글꼴이 없으면 그래프의 한글만 네모로 나옴(계산 결과에는 영향 없음)
    - 글꼴이 없을 때 matplotlib이 글자마다 내는 경고(수백 줄)는 숨기고 안내 한 줄만 남김
    """
    plt.rcParams["axes.unicode_minus"] = False   # 음수 부호가 네모로 나오지 않게
    for path in KOREAN_FONTS:
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
            properties = font_manager.FontProperties(fname=path)
            name = properties.get_name()
            plt.rcParams["font.family"] = name
            # networkx 그림(nx.draw_networkx)은 글꼴을 "sans-serif"로 찾음 → 그 목록 맨 앞에도 넣음
            sans = list(plt.rcParams["font.sans-serif"])
            if name not in sans:
                plt.rcParams["font.sans-serif"] = [name] + sans
            return path
    warnings.filterwarnings("ignore", message="Glyph .* missing from font")   # 글자마다 나오는 경고를 숨김
    print("[안내] 한글 글꼴 없음 → 그래프의 한글이 네모로 나옴: "
          "apt-get update && apt-get install -y fonts-nanum", flush=True)
    return ""


# ---------- 코퍼스 ----------
def load_corpus():
    """data/corpus.jsonl을 읽어 문서 리스트로 만듦.

    입력: 없음
    반환: 문서 dict의 리스트
      문서 = {"doc_id": 문서 번호, "kind": 종류, "title": 제목, "text": 본문}
    """
    path = ax.data_path("corpus.jsonl")
    if not os.path.exists(path):
        print("data/corpus.jsonl 없음 → 교재 zip을 다시 풀 것, README_LINUX.md 0절")
        sys.exit(1)
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip() != "":              # 빈 줄 건너뜀
                docs.append(json.loads(line))   # 한 줄 = 문서 1건
    return docs


def load_corpus_m7():
    """M7 실습(ex04, ex05)용: data/corpus.jsonl에 data/corpus_m7_extra.jsonl을 더해 읽음.

    입력: 없음
    반환: 문서 dict의 리스트 (corpus.jsonl 문서 다음에 추가 문서)
    - 추가 문서: 부품 설명(P001~, 부품 번호 질문용)과 긴 운영 지침(M01~, 청킹 비교용)
    """
    docs = load_corpus()
    path = ax.data_path("corpus_m7_extra.jsonl")
    if not os.path.exists(path):
        print("data/corpus_m7_extra.jsonl 없음 → 교재 zip을 다시 풀 것, README_LINUX.md 0절")
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip() != "":              # 빈 줄 건너뜀
                docs.append(json.loads(line))   # 한 줄 = 문서 1건
    return docs


# ---------- 청킹 ----------
def chunk_fixed(text, size, overlap=0):
    """글자 수 고정 청킹: 문장 중간에서도 자름(가장 단순한 기준선).

    입력
      text: 자를 글
      size: 조각 하나의 글자 수
      overlap: 이웃 조각끼리 겹칠 글자 수
    반환: 조각 문자열의 리스트
    """
    step = max(1, size - overlap)           # 시작 위치를 옮기는 간격
    pieces = []
    for start in range(0, len(text), step):
        piece = text[start:start + size]    # 슬라이스 [a:b] = a번째부터 b번째 앞까지
        if piece.strip() != "":             # 공백뿐인 조각 제외
            pieces.append(piece)
    return pieces


def split_sentences(text):
    """글을 문장으로 나눔('.' 뒤 공백에서 나눔).

    입력: text: 글
    반환: 문장 문자열의 리스트
    - '분기마다'처럼 낱말 속 '다'에서는 나누지 않음
    """
    sentences = []
    parts = re.split(r"(?<=\.)\s+", text)   # 정규식: 마침표 바로 뒤에 오는 공백 자리에서 자름
    for part in parts:
        if part.strip() != "":
            sentences.append(part.strip())
    return sentences


def chunk_sentences(text, max_chars, overlap_sents=0):
    """문장 경계를 지키며 max_chars 안에서 문장을 묶음.

    입력
      text: 자를 글
      max_chars: 조각 하나의 최대 글자 수
      overlap_sents: 다음 조각으로 넘겨 겹칠 문장 수
    반환: 조각 문자열의 리스트
    """
    sentences = split_sentences(text)
    pieces = []
    buffer = []                                 # 지금 조각에 담은 문장들
    for sentence in sentences:
        joined = " ".join(buffer + [sentence])  # 이 문장까지 담았을 때의 글
        if len(buffer) > 0 and len(joined) > max_chars:   # 넘치면 지금까지를 조각 하나로 확정
            pieces.append(" ".join(buffer))
            if overlap_sents > 0:               # 겹칠 문장 수만큼 다음 조각으로 넘김
                buffer = buffer[-overlap_sents:]   # 슬라이스 [-n:] = 끝에서 n개
            else:
                buffer = []
        buffer.append(sentence)
    if len(buffer) > 0:
        pieces.append(" ".join(buffer))
    return pieces


def build_chunks(docs, strategy="sent200"):
    """문서 리스트를 청크 리스트로 만듦.

    입력
      docs: load_corpus()가 돌려준 문서 리스트
      strategy: 청킹 방식
        "doc"       문서 통째
        "fixed80"   글자 수 80 고정(겹침은 글자 수의 15%), fixed150 등 숫자를 바꿀 수 있음
        "sent200"   문장 경계를 지키며 200자 이내, sent120 등 숫자를 바꿀 수 있음
    반환: 청크 dict의 리스트
      청크 = {"cid": 청크 이름("D01-0"), "doc_id": 문서 번호, "title": 제목, "text": 청크 글}
    - 청크 글 맨 앞에 "[제목] "을 붙임
    """
    chunks = []
    for doc in docs:
        body = f"[{doc['title']}] {doc['text']}"
        if strategy == "doc":
            parts = [body]
        elif strategy.startswith("fixed"):
            size = int(strategy[5:])            # "fixed80"의 5번째 글자부터 = "80"
            parts = chunk_fixed(body, size, int(size * 0.15))
        elif strategy.startswith("sent"):
            max_chars = int(strategy[4:])       # "sent200"의 4번째 글자부터 = "200"
            parts = chunk_sentences(body, max_chars, 0)
        else:
            raise ValueError(strategy)
        for j in range(len(parts)):
            chunks.append({"cid": f"{doc['doc_id']}-{j}", "doc_id": doc["doc_id"],
                           "title": doc["title"], "text": parts[j]})
    return chunks


# ---------- 순위 ----------
def top_hits(scores, k):
    """점수 목록에서 점수가 큰 순으로 k개를 고름.

    입력
      scores: 청크마다 점수(리스트 또는 numpy 배열)
      k: 고를 개수
    반환: hit의 리스트, hit = {"index": 청크 번호, "score": 점수}
    """
    array = numpy.asarray(scores)       # 리스트를 numpy 배열로(이미 배열이면 그대로)
    order = numpy.argsort(-array)       # 점수에 −를 붙여 작은 순 정렬 = 점수 큰 순의 청크 번호
    hits = []
    for position in range(min(k, len(order))):
        index = int(order[position])
        hits.append({"index": index, "score": float(array[index])})
    return hits


def hit_indexes(hits):
    """hit 리스트에서 청크 번호만 꺼냄.

    입력: hits: hit의 리스트
    반환: 청크 번호(정수)의 리스트(같은 순서)
    """
    indexes = []
    for hit in hits:
        indexes.append(hit["index"])
    return indexes


# ---------- 임베딩과 벡터 검색 ----------
def load_embedder():
    """임베딩 모델(bge-m3)을 올림, 이미 올렸으면 그것을 다시 씀.

    입력: 없음
    반환: SentenceTransformer 모델
    """
    if STATE["embedder"] is None:
        options = {"dtype": model_dtype()}      # 가중치를 올릴 실수 형식
        model = SentenceTransformer(EMBED_MODEL, device=device(), model_kwargs=options)
        STATE["embedder"] = model
    return STATE["embedder"]


def embed(texts, batch_size=32):
    """글 리스트를 임베딩 행렬로 바꿈(행마다 길이 1로 맞춤).

    입력
      texts: 글 리스트(N개)
      batch_size: 한 번에 계산할 글 수
    반환: numpy 배열, 모양 (N, d) — 글마다 한 행, d는 임베딩 차원(bge-m3는 1,024)
    """
    model = load_embedder()
    vectors = model.encode(texts, batch_size=batch_size, convert_to_numpy=True)   # (N, d)
    matrix = vectors.astype(numpy.float32)                        # 32비트 실수로 맞춤
    norms = numpy.linalg.norm(matrix, axis=1, keepdims=True)      # 행마다 벡터 길이, 모양 (N, 1)
    matrix = matrix / norms                                       # 길이 1로 맞춤 → 내적 = 코사인
    return matrix


def build_vector_index(chunks):
    """청크 리스트로 벡터 색인을 만듦(청크마다 임베딩 한 행).

    입력: chunks: build_chunks가 돌려준 청크 리스트
    반환: 벡터 색인 dict
      chunks: 받은 청크 리스트
      matrix: 임베딩 행렬, 모양 (N, d)
    - 규모가 작아 전수(Flat) 탐색으로 충분
    """
    texts = []
    for chunk in chunks:
        texts.append(chunk["text"])
    matrix = embed(texts)
    return {"chunks": chunks, "matrix": matrix}


def vector_search(index, query, k=10):
    """질문과 코사인이 큰 청크 k개를 찾음.

    입력
      index: build_vector_index가 돌려준 벡터 색인
      query: 질문 문자열
      k: 찾을 개수
    반환: hit의 리스트(점수 큰 순), 점수 = 코사인
    """
    query_matrix = embed([query])               # (1, d)
    query_vector = query_matrix[0]              # (1, d) → (d,)
    scores = index["matrix"] @ query_vector     # @ = 행렬 곱: 행마다 내적 → (N,) 코사인 점수
    return top_hits(scores, k)


# ---------- BM25 ----------
def tok_whitespace(text):
    """띄어쓰기 토큰화: 소문자로 바꾸고 기호를 지운 뒤 공백에서 나눔.

    입력: text: 글
    반환: 토큰 문자열의 리스트 — '보안팀의'는 '보안팀의' 그대로(조사가 붙은 채)
    """
    lowered = text.lower()
    cleaned = re.sub(r"[^\w\s-]", " ", lowered)   # 정규식: 글자, 숫자, 공백, '-'가 아닌 것을 공백으로
    return cleaned.split()


def is_content_tag(tag):
    """형태소 품사가 내용어(KEEP_TAGS)인지 확인.

    입력: tag: 품사 이름(예: "NNG")
    반환: True / False
    """
    for prefix in KEEP_TAGS:
        if tag.startswith(prefix):
            return True
    return False


def tok_kiwi(text):
    """형태소 토큰화: 형태소 분석 후 내용어만 남김.

    입력: text: 글
    반환: 토큰 문자열의 리스트 — '보안팀의'는 '보안', '팀' (조사 제거)
    """
    if STATE["kiwi"] is None:
        STATE["kiwi"] = Kiwi()      # 형태소 분석기(처음 한 번만 만듦)
    kiwi = STATE["kiwi"]
    tokens = []
    for token in kiwi.tokenize(text):
        if is_content_tag(token.tag):           # 내용어 품사만
            tokens.append(token.form.lower())
    return tokens


# BM25 식 (덱 'BM25 ① 희귀도(IDF)' ~ 'BM25 ⑤ 토큰 점수 결론'과 같음)
#   토큰 점수 = IDF(t) × tf × (k1 + 1) ÷ (tf + K)
#   K = k1 × (1 − b + b × |d| ÷ avgdl)
#   문서 점수 = 질의 토큰 점수의 합
def bm25_idf(n_t, n_docs):
    """희귀도 IDF = ln((N − n + 0.5) ÷ (n + 0.5) + 1).

    입력
      n_t: 토큰 t가 든 청크 수 n(t)
      n_docs: 청크 수 N
    반환: IDF(실수) — +1 덕분에 모든 청크에 나오는 토큰도 0보다 큼
    """
    return math.log((n_docs - n_t + 0.5) / (n_t + 0.5) + 1)


def bm25_tf(tf, doc_len, avgdl, k1=BM25_K1, b=BM25_B):
    """빈도 포화 + 길이 보정 = tf × (k1 + 1) ÷ (tf + K).

    입력
      tf: 청크 안 등장 횟수
      doc_len: 청크 토큰 수 |d|
      avgdl: 청크 평균 토큰 수
      k1, b: 손잡이
    반환: TF항(실수)
    """
    K = k1 * (1 - b + b * doc_len / avgdl)      # 평균보다 긴 청크 → K가 커짐 → 점수가 내려감
    return tf * (k1 + 1) / (tf + K)


def build_bm25_index(chunks, tokenizer=tok_kiwi):
    """청크 리스트로 BM25 색인을 만듦(청크마다 토큰 빈도표).

    입력
      chunks: build_chunks가 돌려준 청크 리스트
      tokenizer: 토큰화 함수(괄호 없이 함수 자체를 넘김: rag.tok_kiwi 또는 rag.tok_whitespace)
    반환: BM25 색인 dict
      chunks: 받은 청크 리스트
      tokenizer: 토큰화 함수
      n_docs: 청크 수 N
      doc_len: 청크마다 토큰 수 |d| 의 리스트
      doc_tf: 청크마다 {토큰: tf} dict의 리스트
      avgdl: 청크 평균 토큰 수
      idf: {토큰: IDF} dict
      library: rank_bm25 라이브러리의 색인(대조용, 검색에는 안 씀)
    """
    corpus_tokens = []
    for chunk in chunks:
        corpus_tokens.append(tokenizer(chunk["text"]))   # 청크마다 토큰 목록
    doc_len = []
    doc_tf = []
    df = {}                                              # 토큰 → n(t)
    for tokens in corpus_tokens:
        doc_len.append(len(tokens))
        tf = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1             # get(키, 0) = 키가 없으면 0
        doc_tf.append(tf)
        for token in tf:                                 # 한 청크 안에서는 한 번만 셈
            df[token] = df.get(token, 0) + 1
    n_docs = len(corpus_tokens)
    avgdl = sum(doc_len) / n_docs
    idf = {}
    for token in df:
        idf[token] = bm25_idf(df[token], n_docs)
    return {"chunks": chunks, "tokenizer": tokenizer, "n_docs": n_docs, "doc_len": doc_len,
            "doc_tf": doc_tf, "avgdl": avgdl, "idf": idf, "library": BM25Okapi(corpus_tokens)}


def bm25_scores(index, query):
    """청크마다 BM25 점수 = 질의 토큰마다 IDF × 빈도 포화(길이 보정 포함)의 합.

    입력
      index: build_bm25_index가 돌려준 BM25 색인
      query: 질문 문자열
    반환: 점수(실수)의 리스트, 길이 N(청크 번호 순)
    """
    tokenizer = index["tokenizer"]
    query_tokens = tokenizer(query)                      # ① 질의 토큰화
    scores = []
    for j in range(index["n_docs"]):
        total = 0.0
        for token in query_tokens:                       # ② 토큰 점수(같은 토큰이 두 번이면 두 번 더함)
            tf = index["doc_tf"][j].get(token, 0)
            if tf > 0:                                   #    청크에 없는 토큰은 0점
                tf_part = bm25_tf(tf, index["doc_len"][j], index["avgdl"])
                total = total + index["idf"][token] * tf_part
        scores.append(total)                             # ③ 문서 점수 = 토큰 점수의 합
    return scores


def bm25_library_scores(index, query):
    """대조용: rank_bm25 라이브러리(BM25Okapi 기본값)의 점수.

    입력: index, query: bm25_scores와 같음
    반환: 점수(실수)의 리스트, 길이 N
    - 기본값이 달라(k1 1.5, IDF에 +1 없음, 음수 IDF 보정) 값과 순위가 다를 수 있음
    """
    tokenizer = index["tokenizer"]
    scores = index["library"].get_scores(tokenizer(query))
    return scores.tolist()      # numpy 배열 → 파이썬 리스트


def bm25_search(index, query, k=10):
    """BM25 점수가 큰 청크 k개를 찾음.

    입력
      index: build_bm25_index가 돌려준 BM25 색인
      query: 질문 문자열
      k: 찾을 개수
    반환: hit의 리스트(점수 큰 순), 점수 = BM25 점수
    """
    scores = bm25_scores(index, query)
    return top_hits(scores, k)


# ---------- RRF ----------
def rrf(rankings, c=60, k=10):
    """여러 순위 목록을 순위만으로 합침: 점수(청크) = 목록마다 1 ÷ (c + 순위)의 합.

    입력
      rankings: 순위 목록의 리스트, 순위 목록 = 청크 번호의 리스트(1위부터)
                예: [rag.hit_indexes(dense_hits), rag.hit_indexes(bm25_hits)]
      c: 상수(클수록 순위 차이의 영향이 작아짐)
      k: 돌려줄 개수
    반환: hit의 리스트(점수 큰 순), 점수 = RRF 점수
    - 점수 척도가 달라도(코사인, BM25) 순위만 쓰므로 합칠 수 있음
    - 동률이면 먼저 누적된 청크가 앞
    """
    scores = {}         # 청크 번호 → 누적 점수
    first_seen = []     # 처음 나온 순서대로 적은 청크 번호
    for ranking in rankings:                    # 검색기 목록마다(예: dense → BM25 순서)
        for position in range(len(ranking)):
            index = ranking[position]
            rank = position + 1                 # 순위는 1부터
            if index not in scores:
                scores[index] = 0.0
                first_seen.append(index)
            scores[index] = scores[index] + 1.0 / (c + rank)
    hits = []
    remaining = []
    for index in first_seen:
        remaining.append(index)
    while len(hits) < k and len(remaining) > 0:   # 남은 것 중 점수가 가장 큰 것을 하나씩 뽑음
        best = remaining[0]
        for index in remaining:
            if scores[index] > scores[best]:    # 더 클 때만 바꿈 → 동률이면 먼저 나온 것 유지
                best = index
        hits.append({"index": best, "score": scores[best]})
        remaining.remove(best)
    return hits


# ---------- 리랭커(교차 인코더) ----------
def load_reranker():
    """리랭커 모델(bge-reranker-v2-m3)을 올림, 이미 올렸으면 그것을 다시 씀.

    입력: 없음
    반환: CrossEncoder 모델
    """
    if STATE["reranker"] is None:
        options = {"dtype": model_dtype()}      # 가중치를 올릴 실수 형식
        model = CrossEncoder(RERANK_MODEL, device=device(), max_length=512,
                             model_kwargs=options)
        STATE["reranker"] = model
    return STATE["reranker"]


def rerank(query, candidates, chunks, k=10):
    """후보 청크를 리랭커 점수로 다시 정렬.

    입력
      query: 질문 문자열
      candidates: 후보 청크 번호의 리스트(예: rag.hit_indexes(hits))
      chunks: 청크 리스트
      k: 돌려줄 개수
    반환: hit의 리스트(점수 큰 순), 점수 = 리랭커 관련도(0 ~ 1)
    """
    if len(candidates) == 0:
        return []
    pairs = []
    for index in candidates:
        pairs.append([query, chunks[index]["text"]])    # (질문, 후보 청크) 쌍
    model = load_reranker()
    # activation_fn에 Identity를 주면 모델의 원점수(logit)를 그대로 받음
    logits = model.predict(pairs, batch_size=32, activation_fn=torch.nn.Identity(),
                           convert_to_numpy=True)
    logits = numpy.asarray(logits).astype(numpy.float64)   # 64비트 실수로 맞춤
    scores = 1.0 / (1.0 + numpy.exp(-logits))              # 시그모이드: 원점수 → 0 ~ 1
    top = top_hits(scores, k)       # 후보 목록 안에서의 순번 기준
    hits = []
    for hit in top:
        hits.append({"index": candidates[hit["index"]], "score": hit["score"]})
    return hits


# ---------- 지표 ----------
def doc_ranking(indexes, chunks):
    """청크 순위를 문서 순위로 접음(같은 문서의 두 번째 청크는 건너뜀).

    입력
      indexes: 청크 번호의 리스트(1위부터)
      chunks: 청크 리스트
    반환: 문서 번호(doc_id)의 리스트(1위부터, 중복 없음)
    """
    ranked_docs = []
    for index in indexes:
        doc_id = chunks[index]["doc_id"]
        if doc_id not in ranked_docs:
            ranked_docs.append(doc_id)
    return ranked_docs


def recall_at_k(ranked_docs, gold, k):
    """recall@k = 상위 k 안에 든 정답 문서 수 ÷ 정답 문서 수.

    입력
      ranked_docs: 문서 번호의 리스트(1위부터)
      gold: 정답 문서 번호의 리스트
      k: 상위 몇 개까지 볼지
    반환: 0 ~ 1 사이 실수(정답이 없으면 NaN)
    """
    if len(gold) == 0:
        return math.nan
    top_k = ranked_docs[:k]                     # ① 상위 k개
    hit = 0
    counted = []
    for doc_id in gold:                         # ② 정답 문서마다 상위 k 안에 있나
        if doc_id in top_k and doc_id not in counted:   # 같은 번호가 두 번 있어도 한 번만 셈
            hit = hit + 1
            counted.append(doc_id)
    return hit / len(gold)                      # ③ 정답 문서 수로 나눔


def mrr(ranked_docs, gold):
    """MRR 한 건 = 1 ÷ (첫 정답 문서의 순위), 정답이 순위에 없으면 0.

    입력
      ranked_docs: 문서 번호의 리스트(1위부터)
      gold: 정답 문서 번호의 리스트
    반환: 0 ~ 1 사이 실수
    """
    for position in range(len(ranked_docs)):
        if ranked_docs[position] in gold:
            return 1.0 / (position + 1)
    return 0.0


def squeeze(text):
    """글에서 공백을 모두 지우고 소문자로 바꿈(답 비교용).

    입력: text: 글(None이면 빈 문자열로 봄)
    반환: 문자열
    """
    if not text:
        text = ""
    return re.sub(r"\s+", "", text).lower()     # 정규식: 공백 문자가 이어진 곳을 모두 지움


def contains_all(answer, needles):
    """답 안에 정답 문자열이 모두 들어 있는지 확인(공백, 대소문자 무시).

    입력
      answer: 모델의 답
      needles: 들어 있어야 할 문자열의 리스트
    반환: True(모두 있음) / False(하나라도 없음)
    """
    for needle in needles:
        if squeeze(needle) not in squeeze(answer):
            return False
    return True


def parse_json(text):
    """모델 출력에서 첫 '{'부터 마지막 '}'까지를 JSON으로 읽음.

    입력: text: 모델 출력
    반환: dict, 읽지 못하면 None(실패 건수를 세는 것이 실습 요점)
    """
    match = re.search(r"\{.*\}", text, re.S)    # 정규식: 중괄호로 싸인 부분(줄바꿈 포함)
    if match is None:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


# ---------- LLM 답 생성(llama-server) ----------
def start_llm(log_name="llm-server.log"):
    """생성 LLM 서버를 켜고 호출 장부를 준비함.

    입력: log_name: results/logs에 남길 서버 로그 파일 이름
    반환: LLM dict
      server: 서버 정보(serving_utils.start_llm_server의 반환값)
      base_url: 요청 주소
      parallel: 동시에 보낼 요청 수(서버 슬롯 수)
      ledger: 장부
        calls: 호출 수
        prompt_tokens: 프롬프트 토큰 수의 합
        gen_tokens: 생성 토큰 수의 합
        seconds: 걸린 시간의 합(초)
        by_stage: 단계 이름마다 {calls, gen_tokens, seconds}
    - 다 쓰면 stop_llm(반환값)으로 끔, 중간에 멈춰도 프로그램이 끝날 때 자동으로 끔
    """
    server = serving_utils.start_llm_server(log_name)
    ledger = {"calls": 0, "prompt_tokens": 0, "gen_tokens": 0, "seconds": 0.0, "by_stage": {}}
    return {"server": server, "base_url": server["base_url"],
            "parallel": server["parallel"], "ledger": ledger}


def stop_llm(llm):
    """start_llm으로 켠 서버를 끔.

    입력: llm: start_llm의 반환값
    반환: 없음
    """
    serving_utils.stop_server(llm["server"])


def llm_request(job):
    """채팅 요청 1건을 보냄(llm_chat이 스레드에서 부름).

    입력: job: {"base_url": 서버 주소, "messages": 메시지 리스트, "max_tokens": 최대 토큰 수}
    반환: serving_utils.chat의 결과 dict(text, prompt_tokens, completion_tokens, …)
    """
    return serving_utils.chat(job["base_url"], job["messages"], job["max_tokens"])


def llm_chat(llm, batch, max_tokens=256, stage="default"):
    """대화 여러 건을 LLM에 보내 답을 받음(서버 슬롯 수만큼 동시에 보냄).

    입력
      llm: start_llm의 반환값
      batch: 대화의 리스트, 대화 = 메시지 리스트
             예: [[{"role": "system", "content": "…"}, {"role": "user", "content": "…"}], …]
      max_tokens: 답 하나의 최대 토큰 수
      stage: 장부에 적을 단계 이름(예: "answer", "judge")
    반환: 답 문자열의 리스트(batch와 같은 순서)
    - temperature 0(가장 확률 높은 토큰만 고름), 생각 출력 끔
    - 호출 수, 토큰 수, 걸린 시간을 llm["ledger"]에 더함
    """
    jobs = []
    for messages in batch:
        jobs.append({"base_url": llm["base_url"], "messages": messages,
                     "max_tokens": max_tokens})
    start = time.time()
    results = serving_utils.run_in_threads(llm_request, jobs, llm["parallel"])
    seconds = time.time() - start
    texts = []
    prompt_tokens = 0
    gen_tokens = 0
    for result in results:
        texts.append(result["text"])
        prompt_tokens = prompt_tokens + result["prompt_tokens"]
        gen_tokens = gen_tokens + result["completion_tokens"]
    ledger = llm["ledger"]
    ledger["calls"] = ledger["calls"] + len(batch)
    ledger["prompt_tokens"] = ledger["prompt_tokens"] + prompt_tokens
    ledger["gen_tokens"] = ledger["gen_tokens"] + gen_tokens
    ledger["seconds"] = ledger["seconds"] + seconds
    if stage not in ledger["by_stage"]:
        ledger["by_stage"][stage] = {"calls": 0, "gen_tokens": 0, "seconds": 0.0}
    stage_row = ledger["by_stage"][stage]
    stage_row["calls"] = stage_row["calls"] + len(batch)
    stage_row["gen_tokens"] = stage_row["gen_tokens"] + gen_tokens
    stage_row["seconds"] = stage_row["seconds"] + seconds
    return texts


def llm_ask(llm, prompt, system=None, max_tokens=256, stage="default"):
    """질문 1건을 LLM에 보내 답을 받음.

    입력
      llm: start_llm의 반환값
      prompt: 사용자 메시지
      system: 시스템 메시지(없으면 None)
      max_tokens, stage: llm_chat과 같음
    반환: 답 문자열
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    texts = llm_chat(llm, [messages], max_tokens, stage)
    return texts[0]


# ---------- 덱 BM25 손계산 재현 ----------
def bm25_hand_check():
    """덱 'BM25 ① 희귀도(IDF)' ~ 'BM25 ⑤ 토큰 점수 결론' 표의 숫자를 bm25_idf, bm25_tf로 다시 계산.

    입력: 없음
    반환: True(모든 칸이 덱 표와 같음) / False
    - 예제 조건: N = 47, avgdl = 100, 청크 120토큰(③④는 60토큰도), k1 1.2, b 0.75
    """
    n_docs = 47
    avgdl = 100
    idf_sec = bm25_idf(1, n_docs)       # 'SEC-204': 1개 청크에만 나옴
    idf_team = bm25_idf(30, n_docs)     # '팀': 30개 청크에 나옴
    cases = [                           # [덱 표 칸, 계산값, 덱 값]
        ["① IDF, SEC-204", idf_sec, 3.47],
        ["① IDF, 팀", idf_team, 0.45],
        ["① IDF, (전부 47)", bm25_idf(47, n_docs), 0.01],
        ["② TF, tf 1", bm25_tf(1, 120, avgdl), 0.92],
        ["② TF, tf 2", bm25_tf(2, 120, avgdl), 1.30],
        ["② TF, tf 10", bm25_tf(10, 120, avgdl), 1.93],
        ["② TF, 상한 k1 + 1", BM25_K1 + 1, 2.20],
        ["③ 길이, 60토큰 tf 2", bm25_tf(2, 60, avgdl), 1.55],
        ["④ b = 0, 120토큰 tf 2", bm25_tf(2, 120, avgdl, BM25_K1, 0.0), 1.38],
        ["④ b = 0, 60토큰 tf 2", bm25_tf(2, 60, avgdl, BM25_K1, 0.0), 1.38],
        ["④ b = 1, 120토큰 tf 2", bm25_tf(2, 120, avgdl, BM25_K1, 1.0), 1.28],
        ["④ b = 1, 60토큰 tf 2", bm25_tf(2, 60, avgdl, BM25_K1, 1.0), 1.62],
        ["⑤ 토큰 점수, SEC-204 1번", idf_sec * bm25_tf(1, 120, avgdl), 3.20],
        ["⑤ 토큰 점수, SEC-204 2번", idf_sec * bm25_tf(2, 120, avgdl), 4.51],
        ["⑤ 토큰 점수, 팀 2번", idf_team * bm25_tf(2, 120, avgdl), 0.59],
        ["⑤ 토큰 점수, 팀 10번", idf_team * bm25_tf(10, 120, avgdl), 0.88],
    ]
    all_ok = True
    for case in cases:
        name = case[0]
        got = case[1]
        want = case[2]
        if abs(got - want) <= 0.005 + 10 ** -9:     # 덱 표는 소수 둘째 자리 반올림
            mark = "OK"
        else:
            mark = "X "
            all_ok = False
        # {got:.3f} = 소수 셋째 자리까지, {want:.2f} = 소수 둘째 자리까지 표시
        print(f"  [{mark}] {name}: {got:.3f} (덱 {want:.2f})")
    return all_ok


def self_check():
    """자가 점검: 덱 BM25 손계산 표 재현 (입력: 없음 / 반환: 없음, 다르면 종료 코드 1)."""
    print("덱 BM25 손계산 재현 (N 47, avgdl 100, k1 1.2, b 0.75)")
    if bm25_hand_check():
        print("결과: 덱 표와 같음")
        print("[PASS] rag_common")
    else:
        print("결과: 덱 표와 다른 칸 있음")
        sys.exit(1)


# 이 파일을 직접 실행했을 때만 자가 점검을 함 (다른 파일에서 import하면 실행하지 않음)
if __name__ == "__main__":
    self_check()
