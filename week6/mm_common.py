"""수업 6 실습 멀티모달 도우미: 이미지 메시지, PDF 쪽 그리기, 글자층, OCR, 쪽 검색(BM25), 양식 검증, 간이 채점

- 실습 파일은 이 모듈을 mm이라는 이름으로 불러 씀: import mm_common as mm
- 이미지가 든 질문은 mm.image_message로 메시지를 만들어 serving_utils.chat에 넘김
    image = mm.open_image(ax.data_path("img_table.png"))
    answer = serving_utils.chat(server["base_url"], mm.image_message(image, "질문"), 24)
- 문서(data/report.pdf, 20쪽)를 읽는 세 경로의 부품
    글자층: mm.text_layer(쪽)             PDF에 글자로 들어 있는 내용
    OCR: mm.ocr_lines(mm.render_page(쪽))  쪽을 그림으로 그린 뒤 글자를 읽음
    VLM: mm.image_message(mm.render_page(쪽), 질문)
- 쪽 번호는 1부터 셈
- 약속
  - 경로는 모두 문자열
  - 값을 여러 개 돌려줄 때는 dict 하나
  - 이미지는 PIL 이미지 객체(크기는 mm.image_size로 읽음)

기호
  VLM: 이미지와 글을 함께 읽는 언어 모델(Vision Language Model)
  OCR: 이미지 속 글자를 읽어 글로 바꾸는 기술
  글자층: PDF 안에 글자 그대로 저장된 내용(스캔한 쪽에는 없음)
  PIL: 파이썬 이미지 라이브러리(pillow)
  긴 변: 이미지의 가로와 세로 중 긴 쪽(픽셀)
  data URL: 파일 내용을 글자로 바꿔 주소처럼 적은 것(data:image/png;base64,…)
  base64: 바이트를 영문자와 숫자로 적는 방식
  BM25: 질문 단어가 문서에 얼마나 나오는지로 점수를 매기는 검색 방식
  JSON 스키마: JSON 값의 필드 이름과 자료형을 적은 명세
자가 점검: pyc mm_common.py   (글자층, OCR, 쪽 검색, 양식 검증, GPU 불필요)
"""

import base64
import io
import json
import os
import re

import numpy
import pydantic
import pypdfium2
from PIL import Image
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from rapidocr_onnxruntime import RapidOCR

import axlab_common as ax

REPORT = ax.data_path("report.pdf")     # 실습 문서(20쪽)
FIELD_TYPES = {"str": str, "int": int, "float": float}   # 양식 필드 자료형 이름 → 파이썬 자료형
STATE = {"ocr": None}                   # 한 번 만든 OCR 엔진을 담아 두고 다시 씀


# ---------- 이미지 ----------
def open_image(path):
    """이미지 파일을 열어 RGB 이미지로 만듦.

    입력: path: 이미지 파일 경로
    반환: PIL 이미지(RGB)
    """
    image = Image.open(path)
    return image.convert("RGB")


def blank_image(width, height):
    """흰색 빈 이미지를 만듦(모델을 처음 부를 때의 준비 호출용).

    입력
      width: 가로(픽셀)
      height: 세로(픽셀)
    반환: PIL 이미지(RGB)
    """
    return Image.new("RGB", (width, height), "white")


def image_size(image):
    """이미지의 가로, 세로 픽셀 수.

    입력: image: PIL 이미지
    반환: dict
      width: 가로(픽셀)
      height: 세로(픽셀)
    """
    size = image.size   # (가로, 세로)
    return {"width": size[0], "height": size[1]}


def resize_long_edge(image, edge):
    """긴 변이 edge 픽셀이 되게 이미지 크기를 바꿈(가로세로 비율 유지).

    입력
      image: PIL 이미지
      edge: 긴 변의 픽셀 수
    반환: 크기를 바꾼 PIL 이미지(각 변은 최소 28픽셀)
    """
    size = image_size(image)
    scale = edge / max(size["width"], size["height"])
    width = max(28, int(size["width"] * scale))
    height = max(28, int(size["height"] * scale))
    return image.resize((width, height), Image.BICUBIC)


def image_data_url(image):
    """이미지를 요청 본문에 실을 수 있는 글자(data URL)로 바꿈.

    입력: image: PIL 이미지
    반환: "data:image/png;base64,…" 문자열
    """
    buffer = io.BytesIO()               # 파일 대신 메모리에 PNG로 저장
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue())
    return "data:image/png;base64," + encoded.decode("ascii")


def image_message(image, question):
    """이미지 1장과 질문 1개를 담은 메시지 리스트를 만듦.

    입력
      image: PIL 이미지
      question: 질문 글
    반환: 메시지 리스트(serving_utils.chat의 messages 인자로 넘김)
    """
    picture = {"type": "image_url", "image_url": {"url": image_data_url(image)}}
    words = {"type": "text", "text": question}
    return [{"role": "user", "content": [picture, words]}]


def text_message(question):
    """이미지 없이 질문 1개만 담은 메시지 리스트를 만듦(글 몫의 토큰 수를 잴 때 씀).

    입력: question: 질문 글
    반환: 메시지 리스트
    """
    return [{"role": "user", "content": [{"type": "text", "text": question}]}]


# ---------- 간이 채점 ----------
def hit(answer, gold):
    """답 안에 정답 문자열이 들어 있는지 확인(공백과 대소문자는 무시).

    입력
      answer: 모델의 답(None이나 빈 문자열이면 틀림)
      gold: 정답 후보 문자열 리스트(하나라도 들어 있으면 맞음)
    반환: True(맞음) / False(틀림)
    """
    if not answer:
        return False
    text = str(answer).lower().replace(" ", "")
    for candidate in gold:
        if candidate.lower().replace(" ", "") in text:
            return True
    return False


def norm_text(text):
    """글에서 영문 소문자와 숫자만 남김(표기 차이를 무시하고 비교할 때 씀).

    입력: text: 글
    반환: 문자열(예: "R-58213 " → "r58213")
    """
    return re.sub(r"[^a-z0-9]", "", text.lower())   # 영문 소문자, 숫자가 아닌 글자를 지움


# ---------- 글에서 단어 꺼내기 ----------
def tokenize(text):
    """검색용 토큰으로 나눔: 영문 소문자나 숫자로 시작하는 단어.

    입력: text: 글
    반환: 토큰 리스트(예: "Atlas-L 19.8 GB" → ["atlas-l", "19.8", "gb"])
    """
    # 첫 글자는 영문자나 숫자, 뒤에는 - . : % $ ( ) 도 이어질 수 있음
    return re.findall(r"[a-z0-9][a-z0-9\-\.:%$()]*", text.lower())


def count_words(text):
    """글에 든 단어(영문자와 숫자가 이어진 덩어리) 수.

    입력: text: 글
    반환: 단어 수(정수) — 글자층이 거의 빈 쪽(스캔한 쪽)을 가릴 때 씀
    """
    return len(re.findall(r"[A-Za-z0-9]+", text))


def long_words(text):
    """글에서 영문자 3글자 이상인 단어만 꺼냄.

    입력: text: 글
    반환: 단어 리스트 — 문장이 거의 없는 쪽(차트, 스캔)을 가릴 때 씀
    """
    return re.findall(r"[A-Za-z]{3,}", text)


def query_terms(text):
    """질문을 소문자 단어로 나눔(영문자, 숫자, 붙임표가 이어진 덩어리).

    입력: text: 질문 글
    반환: 단어 리스트(예: "What is the VRAM of Atlas-L?" → ["what", "is", "the", "vram", "of", "atlas-l"])
    """
    return re.findall(r"[a-z0-9\-]+", text.lower())


def json_blob(text):
    """글에서 JSON 부분(첫 '{'부터 마지막 '}'까지)만 잘라 냄.

    입력: text: 모델의 답(앞뒤에 설명이나 코드 표시가 붙어 있을 수 있음)
    반환: JSON 부분 문자열(중괄호가 없으면 받은 글 그대로)
    """
    match = re.search(r"\{.*\}", text, re.S)   # re.S: 줄바꿈도 '아무 글자'에 포함
    if match:
        return match.group(0)
    return text


# ---------- PDF ----------
def n_pages(pdf_path=REPORT):
    """PDF의 쪽 수.

    입력: pdf_path: PDF 파일 경로(기본: data/report.pdf)
    반환: 쪽 수(정수)
    """
    reader = PdfReader(pdf_path)
    return len(reader.pages)


def render_page(page, edge=1024, pdf_path=REPORT):
    """PDF 한 쪽을 이미지로 그림.

    입력
      page: 쪽 번호(1부터)
      edge: 긴 변의 픽셀 수
      pdf_path: PDF 파일 경로(기본: data/report.pdf)
    반환: PIL 이미지(RGB)
    """
    document = pypdfium2.PdfDocument(pdf_path)
    pdf_page = document[page - 1]
    scale = edge / max(pdf_page.get_size())   # 쪽의 긴 변이 edge 픽셀이 되는 배율
    bitmap = pdf_page.render(scale=scale)
    image = bitmap.to_pil()
    image = image.convert("RGB")
    document.close()
    return image


def text_layer(page, pdf_path=REPORT):
    """PDF 한 쪽의 글자층을 읽음.

    입력
      page: 쪽 번호(1부터)
      pdf_path: PDF 파일 경로(기본: data/report.pdf)
    반환: 글(문자열) — 스캔한 쪽(그림만 있는 쪽)은 제목 몇 글자이거나 빈 문자열
    """
    reader = PdfReader(pdf_path)
    text = reader.pages[page - 1].extract_text()
    if not text:
        return ""
    return text


# ---------- OCR ----------
def ocr_lines(image):
    """이미지 속 글자를 OCR로 읽어 행과 칸으로 묶음.

    입력: image: PIL 이미지
    반환: 행 리스트, 행 = 칸 글자의 리스트(예: [["Region", "Units"], ["North", "1,240"]])
    - OCR은 글자 덩어리마다 상자(꼭짓점 4개)와 글자를 줌
    - 위에서 아래로 훑으며, 직전 행과 세로 중심 차이가 상자 높이의 절반보다 작으면 같은 행
    - 행 안에서는 왼쪽 칸부터
    """
    if STATE["ocr"] is None:
        STATE["ocr"] = RapidOCR()       # OCR 엔진은 처음 한 번만 만듦
    output = STATE["ocr"](numpy.array(image))
    found = output[0]                   # [상자, 글자, 점수]의 리스트(글자가 없으면 None)
    if not found:
        found = []
    boxes = []
    for item in found:
        corners = item[0]               # 꼭짓점 4개 [[x, y], …]
        text = item[1]
        xs = []
        ys = []
        for corner in corners:
            xs.append(corner[0])
            ys.append(corner[1])
        center_y = (min(ys) + max(ys)) / 2
        height = max(ys) - min(ys)
        boxes.append([center_y, height, min(xs), text])
    boxes = sorted(boxes)               # 세로 중심 순(위 → 아래)
    rows = []                           # 행 = [그 행의 세로 중심, [[왼쪽 x, 글자], …]]
    for box in boxes:
        center_y = box[0]
        height = box[1]
        same_row = False
        if len(rows) > 0:
            last = rows[-1]             # [-1] = 마지막 원소
            if abs(last[0] - center_y) < 0.5 * height:
                same_row = True
        if same_row:
            rows[-1][1].append([box[2], box[3]])
        else:
            rows.append([center_y, [[box[2], box[3]]]])
    lines = []
    for row in rows:
        cells = sorted(row[1])          # 왼쪽 x 순
        line = []
        for cell in cells:
            line.append(cell[1])
        lines.append(line)
    return lines


# ---------- 표에서 값 찾기 ----------
def lookup_cell(rows, question):
    """행과 칸으로 묶은 표에서 질문이 묻는 칸의 값을 찾음.

    입력
      rows: 행 리스트, 행 = 칸 글자의 리스트(글자층을 공백으로 나눈 것, 또는 ocr_lines의 결과)
      question: 질문 글(예: "What is the Margin(%) of the South region?")
    반환: 칸의 글자(문자열), 못 찾으면 None
    - 열: 머리 행의 칸 이름(괄호 안은 뺌, 3글자 이상)이 질문에 단어로 나오는 열
    - 행: 첫 칸의 글자가 질문에 단어로 나오는 행(칸 수가 머리 행과 같은 행만)
    """
    lowered = question.lower()
    header = None
    column = None
    for row in rows:
        for index in range(1, len(row)):    # 0번 칸은 행 이름(Region 등)이라 값 열이 아님
            name = re.sub(r"\(.*?\)", "", row[index])   # 'Price($)' → 'Price'
            name = name.strip().lower()
            if len(name) < 3 or len(row) < 3:
                continue
            # \b = 단어의 경계: 질문에 그 이름이 단어로 나오는지
            if re.search(r"\b" + re.escape(name) + r"\b", lowered):
                header = row
                column = index
                break
        if header is not None:
            break
    if header is None:
        return None
    for row in rows:
        if row is header or len(row) != len(header):
            continue
        key = row[0].lower()
        # 앞뒤에 글자나 붙임표가 이어지지 않는 자리에서만 맞음(예: atlas-l이 atlas-xl에 걸리지 않게)
        if re.search(r"(?<![\w-])" + re.escape(key) + r"(?![\w-])", lowered):
            return row[column]
    return None


# ---------- 쪽 검색(BM25) ----------
def build_page_index(texts):
    """쪽 글 리스트로 BM25 색인을 만듦.

    입력: texts: 쪽 글 리스트(0번이 1쪽)
    반환: 색인 dict
      texts: 받은 쪽 글 리스트
      bm25: rank_bm25의 BM25Okapi 객체
    - 토큰이 하나도 없는 쪽은 "_empty_" 한 단어로 둠
    """
    token_lists = []
    for text in texts:
        tokens = tokenize(text)
        if len(tokens) == 0:
            tokens = ["_empty_"]
        token_lists.append(tokens)
    return {"texts": texts, "bm25": BM25Okapi(token_lists)}


def search_pages(index, query, k=3):
    """질문과 가장 관련 있는 쪽을 BM25 점수 순으로 k개 찾음.

    입력
      index: build_page_index가 만든 색인
      query: 질문 글
      k: 돌려줄 쪽 수
    반환: 결과 dict의 리스트(점수 높은 순, 점수가 같으면 앞 쪽 먼저)
      page: 쪽 번호(1부터)
      score: BM25 점수
      text: 그 쪽의 글
    """
    scores = index["bm25"].get_scores(tokenize(query))
    left = []
    for number in range(len(scores)):
        left.append(number)
    order = []
    while len(left) > 0:                # 남은 쪽 가운데 점수가 가장 높은 쪽을 하나씩 뽑음
        best = left[0]
        for number in left:
            if scores[number] > scores[best]:   # '>' 라서 점수가 같으면 앞 쪽이 남음
                best = number
        order.append(best)
        left.remove(best)
    results = []
    for number in order[:k]:            # 슬라이스 [:k] = 앞에서 k개
        results.append({"page": number + 1, "score": float(scores[number]),
                        "text": index["texts"][number]})
    return results


def page_texts(use_cache=True):
    """검색에 쓸 쪽 글 리스트를 준비.

    입력: use_cache: True면 앞 실습이 저장한 파일을 먼저 찾음
    반환: 쪽 글 리스트(0번이 1쪽)
    - 찾는 순서
        results/ex03_page_index.json (ex03이 저장, 글자층 + OCR + VLM 요약)
        results/ex02_page_texts.json (ex02가 저장, 글자층 + OCR)
        둘 다 없으면 지금 계산: 글자층을 읽고, 토큰이 8개보다 적은 쪽은 OCR 결과를 덧붙임
    """
    if use_cache:
        for name in ["ex03_page_index.json", "ex02_page_texts.json"]:
            path = ax.result_path(name)
            if os.path.exists(path):
                saved = ax.load_json(path)
                texts = []
                for row in saved["pages"]:
                    texts.append(row["index_text"])
                return texts
    texts = []
    for page in range(1, n_pages() + 1):
        text = text_layer(page)
        if len(tokenize(text)) < 8:     # 글자층이 거의 빈 쪽 → OCR로 보충
            ocr_text = []
            for line in ocr_lines(render_page(page)):
                ocr_text.append(" ".join(line))
            text = text + "\n" + "\n".join(ocr_text)
        texts.append(text.strip())
    return texts


# ---------- 양식 검증 ----------
def make_form_model(name, fields):
    """양식의 필드 목록으로 검증 모델을 만듦(pydantic 모델 class를 직접 쓰는 대신).

    입력
      name: 양식 이름(예: "Receipt")
      fields: 필드 dict(적은 순서가 필드 순서)
        필드 이름 → "str", "int", "float" 중 하나: 그 자료형이거나 null
        필드 이름 → [행 모델]: 행의 리스트(행 모델은 이 함수로 먼저 만든 것)
    반환: pydantic 검증 모델(form_schema, parse_form에 넘김)
    - 모든 필드는 꼭 있어야 하고, 읽지 못한 값은 null로 적음
    예
      item = mm.make_form_model("Item", {"name": "str", "qty": "int", "amount": "float"})
      receipt = mm.make_form_model("Receipt", {"store": "str", "items": [item], "total": "float"})
    """
    definitions = {}
    for field in fields:
        kind = fields[field]
        if isinstance(kind, list):      # [행 모델] → 그 모델의 리스트
            field_type = list[kind[0]]
        else:                           # 자료형 이름 → 그 자료형 또는 null
            field_type = FIELD_TYPES[kind] | None
        definitions[field] = (field_type, ...)   # ... = 기본값 없음(꼭 있어야 하는 필드)
    # **definitions: dict의 (필드 이름 → 값)을 "필드 이름=값" 인자들로 풀어 넘김(라이브러리가 요구하는 꼴)
    return pydantic.create_model(name, **definitions)


def form_schema(model):
    """검증 모델의 JSON 스키마(모델에 보여 줄 필드 명세).

    입력: model: make_form_model이 만든 모델
    반환: JSON 스키마 dict
    """
    return model.model_json_schema()


def parse_form(model, json_text):
    """JSON 글을 검증 모델에 맞춰 읽음.

    입력
      model: make_form_model이 만든 모델
      json_text: JSON 글(모델의 답에서 json_blob으로 잘라 낸 것)
    반환: 결과 dict
      ok: True(스키마에 맞음) / False(JSON이 아니거나 필드, 자료형이 어긋남)
      value: 읽은 값 dict(ok가 False면 None)
      error: 어긋난 이유(ok가 True면 "")
    """
    try:
        parsed = model.model_validate_json(json_text)
    except (pydantic.ValidationError, ValueError) as error:
        return {"ok": False, "value": None, "error": str(error)}
    return {"ok": True, "value": parsed.model_dump(), "error": ""}


# ---------- 자가 점검 ----------
def self_check():
    """글자층, OCR, 표에서 값 찾기, 쪽 검색, 양식 검증을 차례로 해 보고 값을 화면에 냄.

    입력: 없음
    반환: 없음
    """
    pages = n_pages()
    print("쪽 수:", pages)
    table_text = text_layer(1)
    table_rows = []
    for line in table_text.split("\n"):
        if line.strip() != "":
            table_rows.append(line.split())
    from_text = lookup_cell(table_rows, "What is the Margin(%) of the South region?")
    print("글자층에서 찾은 값:", from_text)
    scan = render_page(2, 1024)
    print("2쪽 이미지 크기:", image_size(scan))
    scan_rows = ocr_lines(scan)
    print("OCR 행 수:", len(scan_rows), "첫 세 행:", scan_rows[:3])
    from_ocr = lookup_cell(scan_rows, "What is the VRAM(GB) of Atlas-L?")
    print("OCR에서 찾은 값:", from_ocr)
    index = build_page_index(page_texts(False))
    found = search_pages(index, "How long is the battery warranty?", 3)
    ranked = []
    for item in found:
        ranked.append(item["page"])
    print("검색 순위(쪽):", ranked)
    item_model = make_form_model("Item", {"name": "str", "qty": "int", "amount": "float"})
    receipt_model = make_form_model("Receipt", {"store": "str", "items": [item_model],
                                                "total": "float"})
    good = parse_form(receipt_model, json_blob(
        'JSON: {"store": "CAFE", "items": [{"name": "Bagel", "qty": 1, "amount": 3.5}], '
        '"total": null}'))
    bad = parse_form(receipt_model, '{"store": "CAFE", "items": "none"}')
    print("양식 검증:", good["ok"], good["value"], "| 어긋난 답:", bad["ok"])
    url = image_data_url(blank_image(64, 64))
    n_golden = len(ax.load_json(ax.data_path("golden.json"))["pages"])
    assert pages == n_golden, "report.pdf 쪽 수가 golden.json의 pages 수와 다름"
    assert hit(from_text, ["18.4"]), "글자층 표에서 값을 찾지 못함"
    assert hit(from_ocr, ["19.8"]), "OCR 표에서 값을 찾지 못함"
    assert ranked[0] == 5, "쪽 검색 1위가 5쪽이 아님"
    assert good["ok"] and good["value"]["total"] is None, "맞는 양식을 통과시키지 못함"
    assert not bad["ok"], "어긋난 양식을 통과시킴"
    assert url.startswith("data:image/png;base64,"), "data URL 꼴이 다름"
    print("[PASS] mm_common")


# 이 파일을 직접 실행했을 때만 자가 점검을 함 (다른 파일에서 import하면 실행하지 않음)
if __name__ == "__main__":
    self_check()
