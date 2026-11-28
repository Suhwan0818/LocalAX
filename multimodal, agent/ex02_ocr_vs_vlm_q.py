"""ex02 OCR 파싱과 VLM 판독 비교: 같은 PDF(20쪽)를 세 경로로 읽기, 라우팅, 양식 추출 (M9 실습 2)

학습 목표
- 같은 report.pdf를 세 경로로 읽고 doc_qa 20문항의 쪽 유형(kind)별 정확도 표를 만듦
  - A: 글자층 (PDF에 글자로 들어 있는 내용)
  - B: 쪽을 이미지로 그린 뒤 OCR, 글자 상자를 행과 칸으로 묶음
  - C: 쪽 이미지를 VLM에 보여 주고 바로 판독
- 경로별 비용(초/쪽, 토큰/문항)과 'A 실패 → C' 라우팅의 정확도, VLM 호출 수를 같은 표에 둠
- 추가 문항: 양식 이미지 4장(영수증 2, 신청서 2)에서 스키마에 맞춘 필드 추출
  - 필드 목록을 먼저 고정, 표는 행 단위 리스트, 읽을 수 없는 값은 null
  - 채점은 필드 단위 일치율이고, 맞게 낸 null도 정답
- 덱 '파싱 라우팅 규칙', '실습2의 OCR 경로와 전처리', '실습2의 VLM 경로'와 맞춰 봄

TODO (q에서 비우는 함수 3개, 세 경로로 읽기, 표에서 값 찾기, 양식 추출, 저장은 제공)
- TODO(1) route_row: 'A 실패 → C' 라우팅 규칙으로 문항의 경로와 정답 여부를 정함
- TODO(2) accuracy_by_kind: 쪽 유형별, 경로별 정확도 표
- TODO(3) score_fields: 양식 필드 단위 채점 (맞게 낸 null도 정답)
- --self-test는 TODO(1)~(3)만 씀 → GPU 없이 손계산과 먼저 대조

- 기호
  글자층: PDF 안에 글자 그대로 저장된 내용 (스캔한 쪽에는 없음)
  OCR: 이미지 속 글자를 읽어 글로 바꾸는 기술 (RapidOCR, CPU)
  VLM: 이미지와 글을 함께 읽는 언어 모델 (Qwen3.5-4B, llama-server)
  kind: 문항이 묻는 쪽의 유형
  text_table: 글자층에 표가 있는 쪽
  scan_table: 표를 그림으로만 넣은 쪽 (스캔)
  chart: 값이 그래프에만 있는 쪽
  AC: A가 값을 못 내면 C로 넘기는 라우팅 결과
  route: 그 문항의 답을 낸 경로 (A 또는 C)
  hit: 정답 후보 문자열이 답 안에 있으면 맞음
  정확도: 맞힌 문항 수 ÷ 문항 수
  s_per_page: 쪽 하나를 읽는 데 걸린 시간 (초)
  스키마: 필드 이름과 자료형을 적은 명세 (JSON 스키마)
  null: 값 없음 (가려졌거나 비었거나 읽을 수 없는 칸)
  field_acc: 맞은 필드 수 ÷ 전체 필드 수
실행: pyc ex02_ocr_vs_vlm_q.py   (llama-server를 켜서 GPU 사용)
      pyc ex02_ocr_vs_vlm_q.py --self-test   (GPU 없이 손계산 대조)
산출: results/ex02_compare.json, results/ex02_form_fields.json,
      results/ex02_page_texts.json (쪽별 글, ex03 검색 색인과 M10 검색 도구의 입력)
"""

import argparse
import json
import time

import axlab_common as ax
import mm_common as mm
import serving_utils

RENDER_EDGE = 1024      # 쪽을 이미지로 그릴 때의 긴 변 (px)
VLM_MAX_TOKENS = 16     # C 경로 답의 최대 토큰 수
MIN_TEXT_TOKENS = 8     # 글자층 단어가 이보다 적으면 스캔한 쪽으로 봄
FORM_MAX_TOKENS = 384   # 양식 JSON 답의 최대 토큰 수
ANSWER_SUFFIX = " Answer briefly."   # "값만"이라고 하면 "어느 분기" 질문에도 숫자를 냄
FORM_PROMPT_HEAD = ("Extract the fields of this form as JSON that matches "
                    "this JSON Schema exactly:\n")
FORM_PROMPT_TAIL = ("\nRules: output only JSON. Use null for any field that is blank, covered, "
                    "or unreadable - never guess. Dates as YYYY-MM-DD.")


def route_row(row):
    """'A 실패 → C' 라우팅: A가 값을 냈으면 A의 답, 못 냈으면(None) C(VLM)의 답을 씀.

    입력: row: 문항 하나의 기록 dict (키 A, A_hit, C_hit)
    반환: 없음 (row에 route, AC_hit 키를 채움)
    - A가 틀린 값을 낸 경우는 이 규칙이 잡지 못함 → 그대로 기록
    """
    # TODO(1): 'A 실패 → C' 라우팅 규칙
    #   힌트: row = 문항 하나의 기록 dict
    #         row["A"] = A 경로(글자층)가 낸 값, 값을 못 냈으면 None
    #         row["A_hit"] = A 경로의 답이 맞았는지 (True, False)
    #         row["C_hit"] = C 경로(VLM)의 답이 맞았는지 (True, False)
    #         예) {"kind": "chart", "A": None, "A_hit": False, "B_hit": False, "C_hit": True}
    #   힌트: ① A가 값을 냈으면(None이 아니면) 싼 경로의 답을 그대로 씀
    #            row의 route 키에 "A"를 기록함 (글자 그대로)
    #            row의 AC_hit 키에 A 경로의 채점(A_hit)을 기록함
    #         ② A가 값을 못 냈으면 VLM(C)의 답으로 넘김
    #            route 키에 "C"를 기록함 (글자 그대로)
    #            AC_hit 키에 C 경로의 채점(C_hit)을 기록함
    #         ③ 따로 return하지 않음 (row를 직접 고침)
    #            다 채운 뒤 아래 raise 줄을 지움 (return이 없어 남기면 다 채워도 TODO(1) 오류로 멈춤)
    #   힌트: A가 틀린 값을 낸 경우는 이 규칙이 잡지 못함 → A의 채점(A_hit)을 그대로 기록
    #   힌트: pyc ex02_ocr_vs_vlm_q.py --self-test가 route ['A', 'A', 'C', 'C']를 출력
    if row["A"] is not None:   # A가 값을 냈으면 싼 경로 그대로
        row["route"] = "A"
        row["AC_hit"] = row["A_hit"]
    else:                      # 못 냈으면 VLM(C)으로 넘김
        row["route"] = "C"
        row["AC_hit"] = row["C_hit"]


def accuracy_by_kind(rows, paths):
    """쪽 유형(kind)별, 경로별 정확도 표를 만듦.

    입력
      rows: 문항 기록 dict의 리스트 (키 kind, 경로마다 '<경로>_hit')
      paths: 경로 이름 리스트 (예: ["A", "B"] 또는 ["A", "B", "C", "AC"])
    반환: dict, kind → {경로 이름: 정확도(소수 둘째 자리), "n": 그 kind의 문항 수}
    - 정확도 = 그 kind에서 맞힌 문항 수 ÷ 그 kind의 문항 수
    """
    # TODO(2): kind별 정확도 = 맞힌 문항 수 ÷ 그 kind의 문항 수
    #   힌트: rows = 문항 기록 dict의 리스트
    #         row["kind"] = 쪽 유형 (text_table, scan_table, chart)
    #         row[path + "_hit"] = 그 경로가 맞혔는지 (path가 "A"면 row["A_hit"])
    #         paths = 경로 이름 리스트 (예: ["A", "B"] 또는 ["A", "B", "C", "AC"])
    #         만들 표 예) {"chart": {"A": 0.0, "B": 0.0, "C": 0.5, "AC": 0.5, "n": 2}, "text_table": {…}}
    #   힌트: ① kind 목록 — rows를 돌며 나온 kind를 중복 없이 리스트에 모음
    #            다 모으면 이름 순으로 정렬함 (표 순서를 고정)
    #   힌트: ② 표의 틀 — 결과를 담을 빈 dict를 만들고, 정렬한 kind를 하나씩 돌며 ③, ④를 함
    #   힌트: ③ 문항 수 — rows에서 그 kind인 행의 수를 셈
    #            표에 그 kind 자리로 빈 dict를 만들어 둠
    #   힌트: ④ 경로별 정확도 — paths의 경로를 하나씩 돌며 아래를 함
    #            rows에서 그 kind이면서 그 경로가 맞힌 행의 수를 셈
    #            그 kind 자리에 경로 이름을 키로, 맞힌 수 ÷ 문항 수를 기록함 (소수 둘째 자리까지)
    #            경로를 다 돌면 그 kind 자리의 "n" 키에 문항 수를 기록함
    #   힌트: ⑤ kind를 다 돌면 표 dict를 return
    #   힌트: 정확도 = 그 kind에서 맞힌 문항 수 ÷ 그 kind의 문항 수
    #   힌트: --self-test에서 text_table A 0.5, B 1.0, chart C 0.5가 나옴
    #         pyc ex02_ocr_vs_vlm_q.py 기본 실행에서 text_table A 1.00, chart A 0.00이 나옴
    kinds = []
    for row in rows:
        if row["kind"] not in kinds:
            kinds.append(row["kind"])
    kinds.sort()   # 표 순서 고정

    table = {}
    for kind in kinds:
        n = 0
        for row in rows:
            if row["kind"] == kind:
                n = n + 1
        table[kind] = {}
        for path in paths:
            hits = 0
            for row in rows:
                if row["kind"] == kind and row[path + "_hit"]:
                    hits = hits + 1
            table[kind][path] = round(hits / n, 2)
        table[kind]["n"] = n
    return table


def score_fields(pairs):
    """양식 필드 단위 채점: 필드마다 예측과 정답이 같으면 1점, 맞게 낸 null도 정답.

    입력: pairs: flatten_fields가 만든 리스트, 원소 = {"field", "gold", "pred"}
    반환: dict
      ok: 맞은 필드 수
      total: 전체 필드 수
      null_correct: 정답이 null인 필드 가운데 맞게 null로 낸 수
      null_total: 정답이 null인 필드 수
      detail: pairs의 원소마다 "ok"(True / False)를 더한 리스트
    - 값 비교는 제공 함수 same_value(pred, gold)를 씀
    """
    # TODO(3): 필드 단위 채점, 맞게 낸 null도 정답
    #   힌트: pairs = 필드마다 정답과 예측을 짝지은 리스트 (flatten_fields가 만듦)
    #         pair["field"] = 필드 이름 (예: "store", "items[0].qty")
    #         pair["gold"] = 정답 값 (null은 None)
    #         pair["pred"] = 예측 값 (null은 None)
    #         same_value(pred, gold) = 두 값이 같으면 True (제공 함수)
    #           숫자는 값으로, 글은 표기 차이를 무시하고 비교
    #           둘 중 하나가 None이면 둘 다 None일 때만 True
    #   힌트: ① 맞은 수, null 정답 수, 정답이 null인 칸 수를 0에서 셈
    #            칸별 기록을 담을 빈 리스트를 만듦
    #         ② pairs의 짝을 하나씩 돌며 아래를 함
    #            same_value로 예측과 정답을 비교함
    #            같으면 맞은 수에 1을 더함
    #            정답이 None이면 정답이 null인 칸 수에 1을 더함
    #              그 칸을 맞혔으면 null 정답 수에도 1을 더함 (추측하지 않고 null로 냄)
    #            기록 리스트에 키가 field, gold, pred, ok인 dict를 덧붙임
    #              field, gold, pred는 짝의 같은 키 값, ok는 위 비교 결과
    #         ③ 다 돌면 키가 ok, total, null_correct, null_total, detail인 dict를 return (키 이름은 글자 그대로)
    #            ok는 맞은 수, total은 전체 짝 수
    #            null_correct, null_total은 위에서 센 null 정답 수와 null 칸 수, detail은 기록 리스트
    #   힌트: 맞게 낸 null도 정답으로 셈
    #         가려진 카드 번호, 빈 결재란처럼 정답이 null인 칸은 추측하지 않고 null로 내야 맞음
    #   힌트: --self-test가 4/6, null 0/1을 출력
    #         store(대소문자 무시), name, amount, total은 맞은 칸
    #         qty, card_last4(null 대신 추측)는 틀린 칸
    ok_count = 0
    null_correct = 0
    null_total = 0
    detail = []
    for pair in pairs:
        ok = same_value(pair["pred"], pair["gold"])
        if ok:
            ok_count = ok_count + 1
        if pair["gold"] is None:   # 정답이 null인 칸
            null_total = null_total + 1
            if ok:                 # 추측하지 않고 null로 냄
                null_correct = null_correct + 1
        detail.append({"field": pair["field"], "gold": pair["gold"],
                       "pred": pair["pred"], "ok": ok})
    return {"ok": ok_count, "total": len(pairs), "null_correct": null_correct,
            "null_total": null_total, "detail": detail}


# ---------- 제공: 세 경로로 읽기 ----------
def path_a_rows(page):
    """A 경로: 글자층을 읽어 한 줄 = 한 행, 공백으로 칸을 나눔.

    입력: page: 쪽 번호 (1부터)
    반환: 행 리스트, 행 = 칸 글자의 리스트
    """
    rows = []
    for line in mm.text_layer(page).split("\n"):
        if line.strip() != "":          # 빈 줄은 건너뜀
            rows.append(line.split())
    return rows


def path_b_rows(page):
    """B 경로: 쪽을 이미지로 그린 뒤 OCR, 글자 상자를 행과 칸으로 묶음.

    입력: page: 쪽 번호 (1부터)
    반환: 행 리스트, 행 = 칸 글자의 리스트
    """
    return mm.ocr_lines(mm.render_page(page, RENDER_EDGE))


def vlm_read(base_url, page, question):
    """C 경로: 쪽 이미지와 질문을 VLM에 보내 값을 바로 읽게 함.

    입력
      base_url: 서버 주소
      page: 쪽 번호 (1부터)
      question: 질문 글
    반환: serving_utils.chat의 결과 dict
    """
    image = mm.render_page(page, RENDER_EDGE)
    messages = mm.image_message(image, question + ANSWER_SUFFIX)
    return serving_utils.chat(base_url, messages, VLM_MAX_TOKENS, 0.0)


def average(values):
    """평균(소수 셋째 자리).

    입력: values: 숫자 리스트
    반환: 평균
    """
    return round(sum(values) / len(values), 3)


def mark(row, path):
    """화면 출력용 표시: row의 '<경로>_hit'가 참이면 O, 거짓이면 X.

    입력
      row: 문항 기록 dict
      path: 경로 이름
    반환: "O" 또는 "X"
    """
    key = path + "_hit"
    if row[key]:
        return "O"
    return "X"


def read_pages(pages):
    """문항이 묻는 쪽마다 A, B 경로로 미리 읽고 쪽당 시간을 잼.

    입력: pages: 쪽 번호 리스트
    반환: dict
      A: 쪽 번호 → A 경로 행 리스트
      B: 쪽 번호 → B 경로 행 리스트
      cost_A, cost_B: 쪽마다 걸린 시간(초) 리스트
    """
    result = {"A": {}, "B": {}, "cost_A": [], "cost_B": []}
    for page in pages:
        start = time.perf_counter()             # perf_counter: 짧은 시간을 재는 시계 (초)
        result["A"][page] = path_a_rows(page)
        result["cost_A"].append(time.perf_counter() - start)
        start = time.perf_counter()
        result["B"][page] = path_b_rows(page)
        result["cost_B"].append(time.perf_counter() - start)
    return result


def run_doc_qa(base_url, golden):
    """doc_qa 문항을 모두 A, B, C, AC 경로로 풀고 kind별 정확도와 비용을 냄.

    입력
      base_url: 서버 주소
      golden: data/golden.json 내용
    반환: dict (by_kind, overall, cost, rows)
    """
    pages = []
    for item in golden["doc_qa"]:                   # 문항이 묻는 쪽 (중복 없이)
        if item["page"] not in pages:
            pages.append(item["page"])
    cache = read_pages(sorted(pages))
    rows = []
    c_seconds = []
    c_tokens = []
    for item in golden["doc_qa"]:
        page = item["page"]
        a_value = mm.lookup_cell(cache["A"][page], item["q"])   # 못 찾으면 None
        b_value = mm.lookup_cell(cache["B"][page], item["q"])
        row = {"page": page, "kind": item["kind"], "q": item["q"], "gold": item["a"],
               "A": a_value, "B": b_value,
               "A_hit": mm.hit(a_value, item["a"]), "B_hit": mm.hit(b_value, item["a"])}
        reply = vlm_read(base_url, page, item["q"])
        c_seconds.append(reply["seconds"])
        c_tokens.append(reply["prompt_tokens"] + reply["completion_tokens"])
        row["C"] = reply["text"]
        row["C_hit"] = mm.hit(reply["text"], item["a"])
        route_row(row)                              # TODO(1)
        c_text = reply["text"][:16]                 # [:16] = 앞에서 16글자만
        rows.append(row)
        # :<2 = 왼쪽 맞춤 2칸, :10s와 :46s = 10칸, 46칸에 맞춰 글자를 찍음, [:46] = 앞에서 46글자만
        print(f"  p{page:<2} {item['kind']:10s} A:{mark(row, 'A')} B:{mark(row, 'B')} "
              f"C:{mark(row, 'C')} | {item['q'][:46]:46s} A={a_value} B={b_value} C={c_text}")
    paths = ["A", "B", "C", "AC"]
    overall = {}
    for path in paths:                              # 전체 정확도 (모든 문항)
        n_hit = 0
        for row in rows:
            if row[path + "_hit"]:
                n_hit = n_hit + 1
        overall[path] = round(n_hit / len(rows), 2)
    cost = {"A_s_per_page": average(cache["cost_A"]), "B_s_per_page": average(cache["cost_B"]),
            "C_s_per_question": average(c_seconds), "C_tokens_per_question": average(c_tokens)}
    n_c = 0
    for row in rows:                                # 라우팅에서 VLM을 부른 문항 수
        if row["route"] == "C":
            n_c = n_c + 1
    cost["AC_vlm_calls"] = n_c
    by_kind = accuracy_by_kind(rows, paths)         # TODO(2)
    return {"by_kind": by_kind, "overall": overall, "cost": cost, "rows": rows}


# ---------- 제공: 양식 필드 추출 ----------
def setup_form_models():
    """양식 2종의 검증 모델을 만듦 (필드 목록을 먼저 고정).

    입력: 없음
    반환: dict, 양식 이름 → 검증 모델 (Receipt, Application)
    - "str", "int", "float": 그 자료형이거나 null
    - [item]: 표는 행 단위 리스트
    """
    item = mm.make_form_model("Item", {"name": "str", "qty": "int", "amount": "float"})
    receipt = mm.make_form_model("Receipt", {
        "store": "str", "date": "str", "receipt_no": "str", "items": [item],
        "total": "float", "card_last4": "str"})
    application = mm.make_form_model("Application", {
        "applicant": "str", "department": "str", "item": "str", "quantity": "int",
        "needed_by": "str", "approver": "str"})
    return {"Receipt": receipt, "Application": application}


def extract_form(base_url, image_name, model):
    """양식 이미지에서 스키마에 맞춘 JSON을 받아 검사.

    입력
      base_url: 서버 주소
      image_name: data/ 안의 양식 이미지 파일 이름
      model: setup_form_models가 만든 검증 모델
    반환: dict
      parsed: 검사를 통과한 값 dict (검사에 실패하면 None)
    """
    image = mm.open_image(ax.data_path(image_name))
    schema_text = json.dumps(mm.form_schema(model))          # 모델에 보여 줄 필드 명세
    messages = mm.image_message(image, FORM_PROMPT_HEAD + schema_text + FORM_PROMPT_TAIL)
    reply = serving_utils.chat(base_url, messages, FORM_MAX_TOKENS, 0.0)
    raw = reply["text"]
    parsed = mm.parse_form(model, mm.json_blob(raw))         # JSON 부분만 잘라 검사
    if parsed["ok"]:
        return {"parsed": parsed["value"]}
    return {"parsed": None}


def same_value(pred, gold):
    """예측 값과 정답 값이 같은지 비교.

    입력
      pred: 예측 값 (None 가능)
      gold: 정답 값 (None 가능)
    반환: True / False
    - 둘 중 하나가 None이면 둘 다 None일 때만 같음 (맞게 낸 null)
    - 정답이 숫자면 숫자 차이가 아주 작을 때 같음
    - 글은 영문 소문자와 숫자만 남겨 비교 (예: "R-58213" = "r58213")
    """
    if pred is None or gold is None:
        return pred is None and gold is None
    # isinstance(값, 자료형): 값이 그 자료형이면 True
    gold_is_number = isinstance(gold, int) or isinstance(gold, float)
    pred_is_number = isinstance(pred, int) or isinstance(pred, float)
    if gold_is_number and pred_is_number:
        return abs(pred - gold) < 10 ** -6
    return mm.norm_text(str(pred)) == mm.norm_text(str(gold))


def field_value(values, key):
    """dict에서 키의 값을 꺼냄, dict가 아니거나 키가 없으면 None.

    입력
      values: dict 또는 None
      key: 필드 이름
    반환: 값 또는 None
    """
    if isinstance(values, dict) and key in values:
        return values[key]
    return None


def flatten_fields(pred, gold):
    """정답 양식의 필드를 하나씩 펼쳐 예측과 짝지음 (표는 행, 필드마다 한 칸).

    입력
      pred: 예측 양식 dict (추출에 실패했으면 None)
      gold: 정답 양식 dict
    반환: 리스트, 원소 = {"field": 이름, "gold": 정답 값, "pred": 예측 값}
      예: "store", "items[0].qty"
    """
    pairs = []
    for key in gold:                                 # gold의 키를 하나씩 꺼냄, gold[key] = 그 키의 값
        gold_value = gold[key]
        pred_value = field_value(pred, key)
        if not isinstance(gold_value, list):
            pairs.append({"field": key, "gold": gold_value, "pred": pred_value})
            continue
        for i in range(len(gold_value)):             # 표: 행마다
            pred_row = None
            if isinstance(pred_value, list) and i < len(pred_value):
                pred_row = pred_value[i]
            for sub in gold_value[i]:                 # 행 안의 필드마다
                pairs.append({"field": f"{key}[{i}].{sub}", "gold": gold_value[i][sub],
                              "pred": field_value(pred_row, sub)})
    return pairs


def run_forms(base_url, golden):
    """양식 이미지마다 필드를 추출하고 필드 단위로 채점.

    입력
      base_url: 서버 주소
      golden: data/golden.json 내용 (forms)
    반환: dict (forms: 양식마다 결과 dict)
    """
    models = setup_form_models()
    results = []
    for form in golden["forms"]:
        extracted = extract_form(base_url, form["image"], models[form["schema"]])
        pairs = flatten_fields(extracted["parsed"], form["answer"])
        score = score_fields(pairs)                   # TODO(3)
        result = {"image": form["image"], "schema": form["schema"],
                  "field_acc": round(score["ok"] / score["total"], 2),
                  "ok": score["ok"], "total": score["total"],
                  "null_correct": score["null_correct"], "null_total": score["null_total"],
                  "detail": score["detail"]}
        results.append(result)
        print(f"  {form['image']:22s} field_acc={score['ok']}/{score['total']}  "
              f"null 정답 {score['null_correct']}/{score['null_total']}")
    return {"forms": results}


def save_page_texts():
    """쪽별 글을 저장 (글자층 우선, 단어가 거의 없는 쪽은 OCR 글을 덧붙임).

    입력: 없음
    반환: 없음 (results/ex02_page_texts.json에 쪽 dict의 리스트 저장, 키 page, index_text)
    - ex03 검색 색인과 M10 검색 도구가 이 파일을 읽음 (VLM 요약은 ex03에서 덧붙임)
    """
    pages = []
    for page in range(1, mm.n_pages() + 1):
        text = mm.text_layer(page)
        if mm.count_words(text) < MIN_TEXT_TOKENS:   # 스캔한 쪽 → OCR 글로 보충
            ocr_text = []
            for line in path_b_rows(page):            # OCR 행마다 칸을 공백으로 이어 한 줄
                ocr_text.append(" ".join(line))
            text = text + "\n" + "\n".join(ocr_text)
            text = text.strip()
        pages.append({"page": page, "index_text": text})
    ax.save_json({"pages": pages}, ax.result_path("ex02_page_texts.json"))


# ---------- --self-test: 손계산과 대조 (GPU 없이) ----------
def self_test():
    """TODO(1)~(3)을 작은 예와 손계산으로 대조.

    입력: 없음
    반환: 없음 (값이 다르면 assert에서 멈춤)
    """
    # 문항 4개: A가 값을 냄(맞음), A가 값을 냄(틀림), A 실패 + C 맞음, A 실패 + C 틀림
    rows = [
        {"kind": "text_table", "A": "18.4", "A_hit": True, "B_hit": True, "C_hit": False},
        {"kind": "text_table", "A": "9.9", "A_hit": False, "B_hit": True, "C_hit": True},
        {"kind": "chart", "A": None, "A_hit": False, "B_hit": False, "C_hit": True},
        {"kind": "chart", "A": None, "A_hit": False, "B_hit": False, "C_hit": False}]
    for row in rows:
        route_row(row)                              # TODO(1)
    routes = []
    for row in rows:
        routes.append(row["route"])
    print(f"[self-test] TODO(1) route {routes}")
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert routes == ["A", "A", "C", "C"], "A가 값을 내면 A, None이면 C"
    assert rows[0]["AC_hit"], "A가 낸 값은 맞든 틀리든 A의 채점 (첫째 문항은 A가 맞혀 AC도 맞음)"
    assert not rows[1]["AC_hit"], "A가 낸 값은 맞든 틀리든 A의 채점 (둘째 문항은 A가 틀려 AC도 틀림)"
    assert rows[2]["AC_hit"], "A 실패 문항은 C의 채점 (셋째 문항은 C가 맞혀 AC도 맞음)"
    assert not rows[3]["AC_hit"], "A 실패 문항은 C의 채점 (넷째 문항은 C가 틀려 AC도 틀림)"
    table = accuracy_by_kind(rows, ["A", "B", "C", "AC"])   # TODO(2)
    print(f"[self-test] TODO(2) {table}")
    assert table["text_table"]["A"] == 0.5, "text_table A: 1 ÷ 2 = 0.5"
    assert table["text_table"]["B"] == 1.0, "text_table B: 2 ÷ 2 = 1.0"
    assert table["chart"]["C"] == 0.5, "chart C: 1 ÷ 2 = 0.5"
    assert table["chart"]["AC"] == 0.5, "chart AC: 1 ÷ 2 = 0.5"
    assert table["chart"]["n"] == 2, "chart 문항 2개"
    gold = {"store": "CAFE NORTHWIND", "items": [{"name": "Bagel", "qty": 1, "amount": 3.5}],
            "total": 16.75, "card_last4": None}
    pred = {"store": "Cafe Northwind", "items": [{"name": "Bagel", "qty": 2, "amount": 3.5}],
            "total": 16.75, "card_last4": "****"}
    score = score_fields(flatten_fields(pred, gold))      # TODO(3)
    print(f"[self-test] TODO(3) {score['ok']}/{score['total']}, "
          f"null {score['null_correct']}/{score['null_total']}")
    # 맞음: store(대소문자 무시), name, amount, total → 4, 틀림: qty, card_last4(null 대신 추측)
    assert score["total"] == 6, "필드 6칸 (store, 표 1행 × 3, total, card_last4)"
    assert score["ok"] == 4, "맞은 칸 4"
    assert score["null_total"] == 1, "null 칸 1개를 추측으로 채움 (정답이 null인 칸은 1개여야 함)"
    assert score["null_correct"] == 0, "null 칸 1개를 추측으로 채움 (맞게 낸 null은 0개여야 함)"
    empty = score_fields(flatten_fields(None, gold))       # 추출 실패: null 칸만 맞음
    assert empty["ok"] == 1, "추출에 실패하면 정답이 null인 칸만 맞음"
    print("[PASS] ex02 self-test")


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
    server = setup_server()
    base_url = server["base_url"]
    print("[0] 쪽별 글 저장 (ex03 입력)")
    save_page_texts()
    print(f"[1] doc_qa {len(golden['doc_qa'])}문항 × 경로 A, B, C, AC")
    result = run_doc_qa(base_url, golden)                   # TODO(1), (2)
    print("[2] 양식 필드 추출 (스키마)")
    forms = run_forms(base_url, golden)                     # TODO(3)
    serving_utils.stop_server(server)
    save_results(result, forms)
    log_report(result)
    debug_check(result, forms)


def setup_args():
    """실행 인자 읽기.

    입력: 없음
    반환: 실행 인자
      args.self_test: GPU 없이 손계산 대조만
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def setup_server():
    """VLM 서버를 켜고 첫 호출로 준비시킴.

    입력: 없음
    반환: 서버 정보 dict
    """
    server = serving_utils.start_llm_server("ex02_llm.log")
    print(f"[서버] 준비 {server['startup_sec']:.1f}초, 모델 {server['model']}")
    blank = mm.image_message(mm.blank_image(64, 64), "hi")   # 첫 호출 준비
    serving_utils.chat(server["base_url"], blank, 2, 0.0)
    return server


def save_results(result, forms):
    """비교 결과와 양식 추출 결과를 저장.

    입력
      result: run_doc_qa의 반환값
      forms: run_forms의 반환값
    반환: 없음
    """
    ax.save_json(result, ax.result_path("ex02_compare.json"))
    print(f"산출: {ax.result_path('ex02_compare.json')}")
    ax.save_json(forms, ax.result_path("ex02_form_fields.json"))
    print(f"산출: {ax.result_path('ex02_form_fields.json')}")


def log_report(result):
    """kind별 정확도와 비용을 출력.

    입력: result: run_doc_qa의 반환값
    반환: 없음
    """
    print("=" * 72)
    print("kind별 정확도 (A 글자층, B OCR, C VLM, AC = 'A 실패 → C' 라우팅)")
    for kind in result["by_kind"]:
        values = result["by_kind"][kind]
        parts = []
        for path in values:                     # 경로별 정확도 (문항 수 n은 앞에 따로)
            if path != "n":
                parts.append(f"{path}={values[path]:.2f}")
        print(f"  {kind:11s} n={values['n']}  " + "  ".join(parts))
    parts = []
    for path in result["overall"]:
        parts.append(f"{path}={result['overall'][path]:.2f}")
    print("  overall          " + "  ".join(parts))
    print("비용:", result["cost"])
    print("=" * 72)


def debug_check(result, forms):
    """결과 확인 → [PASS] 출력.

    입력
      result: run_doc_qa의 반환값
      forms: run_forms의 반환값
    반환: 없음 (기준에 못 미치면 assert에서 멈춤)

    - 문항 수 = golden.json의 doc_qa 수, chart는 A로 못 읽음, text_table은 A로 모두 읽음, scan_table은 B가 절반 이상
    - 라우팅(AC) 정확도가 A보다 낮지 않음, C 전체 정확도 0.5 이상
    - 양식: 필드 정확도 0.5 이상
    """
    by_kind = result["by_kind"]
    n_questions = len(ax.load_json(ax.data_path("golden.json"))["doc_qa"])
    assert len(result["rows"]) == n_questions, "doc_qa 문항 수와 결과 행 수가 다름"
    assert by_kind["chart"]["A"] == 0.0, "chart 값은 글자층에 없어야 함 (재료 확인)"
    assert by_kind["text_table"]["A"] == 1.0, "글자층 표는 A로 읽혀야 함 (lookup 확인)"
    assert by_kind["scan_table"]["B"] >= 0.5, "스캔 표는 OCR로 절반 이상 읽혀야 함"
    assert result["overall"]["AC"] >= result["overall"]["A"], "라우팅은 A보다 낮을 수 없음"
    assert result["overall"]["C"] >= 0.5, "VLM 판독 정확도가 0.5 미만 (서버, 해상도 확인)"
    for form in forms["forms"]:
        assert form["field_acc"] >= 0.5, f"{form['image']} 필드 정확도 0.5 미만"
    print("[PASS] ex02")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
