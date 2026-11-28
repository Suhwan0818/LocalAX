"""ex07 응답 증류: 교사 생성 → 검수 → 학생 SFT → 교사, 기저, 학생 비교 (M14 실습 1)

학습 목표
- 교사(큰 모델)가 학습 티켓마다 답을 여러 개 만들고, 정해 둔 검수 규칙을 통과한 답만 학생 학습 데이터로 씀
  - 검수 규칙 (순서대로): 잘림 → 정해진 값의 JSON으로 읽힘 → 교사 다수결과 같음 → 중복
  - 증류는 정답 라벨이 없을 때 쓰는 방법이라 검수에도 정답 라벨을 쓰지 않음
    (교사 자기 일관성: 같은 티켓의 답 K개 가운데 MIN_VOTES개 이상이 같은 답일 때만 믿음)
  - 검수 통과율 = 남은 건수 ÷ 생성 건수
- 학생(작은 모델)을 검수 데이터로 LoRA 학습 → 교사, 기저, 학생을 같은 평가 티켓으로 비교
  - 점수 차 = 학생 점수 − 기저 점수
  - 같은 티켓에 정답 라벨을 그대로 붙여 학습한 학생(라벨 SFT)도 함께 견줌
- 교사는 분류 규칙 글을 시스템 프롬프트에 덧붙여 받고, 학생은 규칙 글 없이 티켓만 받음
  - 학생은 규칙을 글로 읽지 않고 교사의 답에서 배움
  - 교사가 틀린 답도 다수결을 통과하면 학생에게 그대로 전해짐 → 학생은 교사에 가까워지되 보통 교사 이하
- 덱 상세본의 장: '증류 파이프라인 5단계', '검수 깔때기 · 1,600 → 700건', '교사 선택과 약관 확인'

TODO (q에서 비우는 함수 2개, 교사 생성, 학습, 평가, 저장은 제공)
- TODO(1) filter_rows: 검수 규칙을 차례로 적용하고 단계별 탈락 건수와 통과율 세기
- TODO(2) score_gaps: 모델마다 점수 차(모델 − 기저) 표 만들기
- --self-test는 TODO(1), (2)를 작은 예로 먼저 확인 (GPU 불필요)

- 기호
  교사: 답을 만들어 주는 큰 모델 (Qwen3.5-4B, 4비트 GGUF, llama-server)
  학생: 교사의 답으로 학습하는 작은 모델 (Qwen3.5-0.8B + LoRA)
  기저: 학습 전 학생 모델
  라벨 SFT: 같은 티켓에 정답 라벨을 붙여 학습한 학생 (outputs/adapter_label)
  n: 교사에 넣는 학습 티켓 수 (200)
  K: 티켓 하나에 교사가 만드는 답의 수 (4)
  MIN_VOTES: 다수결로 믿는 최소 표 수 (K개 가운데 3개)
  temperature: 답을 뽑을 때의 무작위 정도 (0.7, 0이면 늘 같은 답)
  잘림(cut): 답이 끝나기 전에 최대 토큰 수(64)에 닿음
  통과율: 남은 건수 ÷ 생성 건수
  덮은 티켓(prompts_covered): 남은 답이 하나 이상인 티켓 수
  kept_correct: 남은 답 가운데 정답 라벨과 같은 비율 (검수에는 쓰지 않고 확인용으로만 셈)
  exact_acc: 범주와 우선순위가 둘 다 맞은 비율
  점수 차(gain): 모델 점수 − 기저 점수
실행: pyc ex07_distill_gen_q.py --self-test        (검수 규칙과 점수 차 대조, GPU 불필요)
      pyc ex07_distill_gen_q.py                    (네 단계 차례로)
      pyc ex07_distill_gen_q.py --stage gen        (교사 생성만, 이어서 filter, train, compare)
      pyc ex07_distill_gen_q.py --stage filter     (받은 교사 답에서 시작, 교사 서버 불필요)
산출: data/teacher_raw.jsonl, data/teacher_score.json, data/distill_sft.jsonl,
      results/ex07_distill_yield.json, results/ex07_distill_compare.json,
      outputs/adapter_distill, outputs/adapter_label
"""

import argparse
import os

import axlab_common as ax
import serving_utils
import ticket_common as tickets
import train_common as train

N_PROMPTS = 200       # 교사에 넣을 학습 티켓 수
K = 4                 # 티켓 하나에 교사가 만드는 답의 수
TEMPERATURE = 0.7     # 교사의 답을 뽑을 때의 temperature
MAX_NEW = 64          # 교사 답의 최대 토큰 수
WORKERS = 4           # 교사 서버에 함께 보내는 요청 수 (서버 슬롯 4)
EPOCHS = 2            # 학생 학습 epoch
RAW_PATH = ax.data_path("teacher_raw.jsonl")              # 교사의 답 (gen 단계가 만듦)
TEACHER_SCORE_PATH = ax.data_path("teacher_score.json")   # 그 교사의 평가 점수 (gen 단계가 함께 저장)
SFT_PATH = ax.data_path("distill_sft.jsonl")
FEWSHOT = 12          # 교사 프롬프트에 넣는 예시 수 (학습 티켓의 끝 12건)
MIN_VOTES = 3         # 다수결로 믿는 최소 표 수 (K개 가운데)
STEPS = ["cut", "parse_fail", "no_consensus", "duplicate"]   # 검수에서 떨어지는 이유 (순서대로)


def filter_rows(raw):
    """교사의 답에 검수 규칙을 차례로 적용.

    입력: raw: 교사 답 dict의 리스트 (ticket, response, cut, 그리고 쓰지 않는 정답 열)
    반환: {"rows": 남은 학습 행 리스트, "log": 수율 dict}
      남은 학습 행: {"ticket", "category", "priority", "messages"} (모두 교사의 답 기준)
      수율 dict: raw, cut, parse_fail, no_consensus, duplicate, kept, pass_rate, prompts_covered
    - 규칙 (위에서부터, 걸리면 그 이유로 세고 다음 답으로)
      1) cut이 참 → cut
      2) read_answer(response)가 None → parse_fail
      3) 읽은 답이 그 티켓의 다수결 답 votes[티켓]과 다름 (다수결이 없으면 늘 다름) → no_consensus
      4) 같은 (티켓, 답 글)이 이미 남았음 → duplicate
    - 정답 라벨(row의 category, priority)은 쓰지 않음
    - 통과율 pass_rate = kept ÷ raw (소수 셋째 자리)
    """
    votes = vote_answers(raw)                    # 티켓 글 → 다수결 답 (제공 함수)
    # TODO(1): 규칙 1~4를 차례로 적용하고, 이유별 건수와 통과율을 셈
    #   힌트: raw = 교사 답 dict의 리스트
    #         row["ticket"] = 티켓 글
    #         row["response"] = 교사의 답 글
    #         row["cut"] = 답이 끝나기 전에 최대 토큰 수에 닿았으면 True (잘림)
    #         votes = 티켓 글 → 다수결 답 "범주|우선순위" (TODO 바로 위에서 만들어 둠, 다수결이 없으면 None)
    #   힌트: 쓰는 도구
    #         read_answer(답 글) = "범주|우선순위" 글, 읽히지 않거나 값이 정해진 목록에 없으면 None
    #         make_train_row(교사 답 dict, 읽은 답) = 검수를 통과한 교사의 답으로 만든 학습 행
    #   힌트: ① 준비 — 이유별 건수를 셀 log dict를 만듦 (키는 글자 그대로 씀)
    #              "raw"는 raw의 건수, "cut", "parse_fail", "no_consensus", "duplicate", "kept"는 0에서 시작
    #            이미 남긴 (티켓, 답 글)을 기억할 빈 dict를 만듦
    #            남은 답이 있는 티켓을 기억할 빈 dict를 만듦
    #            남길 학습 행을 담을 빈 리스트를 만듦
    #   힌트: ② 검수 — raw의 답을 하나씩 돌며 아래 규칙을 차례로 검사함
    #            규칙에 걸리면 log의 그 이유 칸에 1을 더하고 다음 답으로 넘어감
    #            규칙 1) 잘린 답이면 이유는 "cut"
    #            규칙 2) read_answer로 답 글을 읽고, 결과가 None이면 이유는 "parse_fail"
    #            규칙 3) 읽은 답이 votes에 있는 그 티켓의 다수결 답과 다르면 이유는 "no_consensus"
    #            규칙 4) 티켓 글 + "|" + 답 글로 중복 판정용 키를 만듦 (꼴은 글자 그대로)
    #                    그 키가 이미 남긴 목록에 있으면 이유는 "duplicate"
    #            네 규칙을 모두 통과하면
    #              그 키를 이미 남긴 목록에 기록함
    #              그 티켓을 남은 답이 있는 티켓 목록에 기록함
    #              make_train_row로 학습 행을 만들어 리스트에 추가함
    #   힌트: ③ 집계 — 다 돌면
    #            log["kept"]에 남긴 학습 행 수를 넣음
    #            log["pass_rate"]에 통과율 = kept ÷ raw를 넣음 (소수 셋째 자리까지, raw가 0이면 1로 나눔)
    #            log["prompts_covered"]에 남은 답이 있는 티켓 수를 넣음
    #            {"rows": 남긴 학습 행 리스트, "log": log}를 return (키는 글자 그대로)
    #   힌트: 규칙은 위에서부터 차례로 검사하고, 답 하나는 먼저 걸린 이유로만 셈
    #         정답 라벨(row의 category, priority)은 쓰지 않음
    #         다수결이 없는 티켓은 votes 값이 None이라 규칙 3에서 늘 걸림
    #   힌트: --self-test가 9건 가운데 3건이 남는지 확인 → 통과율 3 ÷ 9 = 0.333
    #         덱 '검수 깔때기' 장(1,600 → 700건)의 예: 700 ÷ 1,600 ≈ 0.44
    log = {"raw": len(raw), "cut": 0, "parse_fail": 0, "no_consensus": 0,
           "duplicate": 0, "kept": 0}
    seen = {}      # 이미 남긴 (티켓, 답 글)
    covered = {}   # 남은 답이 있는 티켓
    rows = []
    for row in raw:
        if row["cut"]:   # 규칙 1) 잘린 답
            log["cut"] = log["cut"] + 1
            continue
        answer = read_answer(row["response"])
        if answer is None:   # 규칙 2) 못 읽음
            log["parse_fail"] = log["parse_fail"] + 1
            continue
        if answer != votes.get(row["ticket"]):   # 규칙 3) 다수결과 다름 (다수결 없으면 늘 다름)
            log["no_consensus"] = log["no_consensus"] + 1
            continue
        key = row["ticket"] + "|" + row["response"]
        if key in seen:   # 규칙 4) 중복
            log["duplicate"] = log["duplicate"] + 1
            continue
        seen[key] = True
        covered[row["ticket"]] = True
        rows.append(make_train_row(row, answer))

    log["kept"] = len(rows)
    log["pass_rate"] = round(len(rows) / max(len(raw), 1), 3)   # raw가 0이면 1로 나눔
    log["prompts_covered"] = len(covered)
    return {"rows": rows, "log": log}


def score_gaps(scores, base_name):
    """모델마다 기저 대비 점수 차를 계산.

    입력
      scores: {모델 이름: 지표 dict(exact_acc, category_acc, priority_acc …)}
      base_name: 기저 모델의 이름 (scores의 키)
    반환: 행 dict의 리스트 (scores의 순서)
      {"model": 이름, "exact_acc": 점수, "gain": 점수 − 기저 점수} (소수 넷째 자리)
    """
    # TODO(2): 이름마다 exact_acc와 점수 차(그 모델 − 기저)를 한 행으로
    #   힌트: scores = 모델 이름 → 지표 dict
    #         예) {"base": {"exact_acc": 0.55}, "student": {"exact_acc": 0.8},
    #              "teacher": {"exact_acc": 0.9}}
    #         base_name = 기저 모델의 이름 (scores의 키, 예: "base")
    #   힌트: ① scores에서 기저 모델의 exact_acc를 꺼내 기저 점수로 둠
    #         ② 결과 행을 담을 빈 리스트를 만듦
    #         ③ scores의 모델 이름(dict의 키)을 하나씩 돌며 아래를 함
    #            그 모델의 exact_acc를 꺼냄
    #            키가 model, exact_acc, gain인 dict를 리스트에 추가함 (키는 글자 그대로)
    #              "model"은 모델 이름
    #              "exact_acc"는 그 점수 (소수 넷째 자리까지)
    #              "gain"은 그 점수 − 기저 점수 (소수 넷째 자리까지)
    #         ④ 다 돌면 그 리스트를 return
    #   힌트: 기저 자신의 점수 차는 0
    #   힌트: --self-test가 학생 0.80 − 기저 0.55 = +0.25와 대조
    base_score = scores[base_name]["exact_acc"]
    rows = []
    for name in scores:
        score = scores[name]["exact_acc"]
        rows.append({"model": name, "exact_acc": round(score, 4),
                     "gain": round(score - base_score, 4)})   # 기저 자신은 0
    return rows


# ---------- --self-test: 작은 예와 대조 (GPU 없이) ----------
def self_test():
    """TODO(1), (2)를 작은 예로 확인.

    입력: 없음
    반환: 없음 (값이 다르면 assert에서 멈춤)
    """
    row = {"ticket": "VPN이 끊깁니다", "category": "네트워크", "priority": "보통"}
    other = {"ticket": "모니터가 깜빡입니다", "category": "하드웨어", "priority": "낮음"}
    good = tickets.label_json(row)
    wrong = '{"category": "하드웨어", "priority": "보통"}'    # other의 정답(낮음)과 다른 답
    raw = [make_raw(row, good, False),
           make_raw(row, good, False),                                       # 중복
           make_raw(row, '{"category": "보안", "priority": "보통"}', False),  # 다수결과 다름
           make_raw(row, '답: {"category": "네트워크", "priority": "보통"}', False),
           make_raw(row, '설명입니다 {"category": "네트워', True),            # 잘림
           make_raw(other, wrong, False),          # other: 읽히는 답 3개가 모두 같은 (틀린) 답
           make_raw(other, wrong, False),                                    # 중복
           make_raw(other, wrong, False),                                    # 중복
           make_raw(other, '{"category": "하드웨어", "priority": "급함"}', False)]  # 정해진 값 아님
    filtered = filter_rows(raw)                                               # TODO(1)
    kept_rows = filtered["rows"]
    log = filtered["log"]
    print("[self-test] TODO(1)", log)
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert log["raw"] == 9, "생성 9건"
    assert log["kept"] == 3, "9건 가운데 3건이 남아야 함"
    assert log["cut"] == 1, "잘림 1"
    assert log["parse_fail"] == 1, "읽히지 않음 1"
    assert log["no_consensus"] == 1, "다수결과 다름 1"
    assert log["duplicate"] == 3, "중복 3"
    assert log["pass_rate"] == 0.333, "통과율 3 ÷ 9 = 0.333"
    assert log["prompts_covered"] == 2, "두 티켓 모두 남은 답이 있음"
    assert kept_rows[0]["messages"][-1]["content"] == good, "교사의 답이 학습 대상"
    assert kept_rows[1]["messages"][-1]["content"] == good, "앞말이 붙은 답은 JSON만 남김"
    assert kept_rows[2]["priority"] == "보통", "교사가 틀린 답도 다수결이면 남음 (정답은 낮음)"
    scores = {"base": {"exact_acc": 0.55}, "student": {"exact_acc": 0.8},
              "teacher": {"exact_acc": 0.9}}
    gaps = score_gaps(scores, "base")                                        # TODO(2)
    print("[self-test] TODO(2)", gaps)
    assert len(gaps) == 3, "모델마다 한 행이어야 함 (3행)"
    assert gaps[0]["gain"] == 0.0, "기저의 점수 차는 0"
    assert gaps[1]["gain"] == 0.25, "학생 0.80 − 기저 0.55 = +0.25"
    print("[PASS] ex07 self-test")


# ---------- 제공 함수 ----------
def read_answer(text):
    """교사의 답 글을 "범주|우선순위" 글로 읽음.

    입력: text: 교사의 답 글
    반환: "범주|우선순위", JSON으로 읽히지 않거나 값이 정해진 목록에 없으면 None
    """
    predicted = tickets.parse_pred(text)
    if predicted is None:
        return None
    category = predicted.get("category")         # dict.get(키) = 키가 없으면 None
    priority = predicted.get("priority")
    if category not in tickets.CATEGORIES or priority not in tickets.PRIORITIES:
        return None
    return category + "|" + priority


def vote_answers(raw):
    """티켓마다 교사 답 K개의 다수결 (교사 자기 일관성, 정답 라벨 없이).

    입력: raw: 교사 답 dict의 리스트
    반환: {티켓 글: 다수결 답 "범주|우선순위" 또는 None}
    - 잘리지 않고 읽히는 답 가운데 같은 답이 MIN_VOTES개 이상이면 그 답, 아니면 None (교사도 헷갈림)
    """
    counts = {}
    # 티켓마다 답별 표 수를 셀 칸을 만듦
    for row in raw:
        if row["ticket"] not in counts:
            counts[row["ticket"]] = {}
        # 잘린 답과 읽히지 않는 답은 표에서 뺌
        if row["cut"]:
            continue
        answer = read_answer(row["response"])
        if answer is None:
            continue
        box = counts[row["ticket"]]            # 그 티켓의 안쪽 dict (답 → 표 수)
        box[answer] = box.get(answer, 0) + 1   # dict.get(키, 0) = 키가 없으면 0
    votes = {}
    # 표 수가 MIN_VOTES 이상인 답만 다수결 답으로 둠
    for ticket in counts:
        votes[ticket] = None
        for answer in counts[ticket]:
            if counts[ticket][answer] >= MIN_VOTES:
                votes[ticket] = answer
    return votes


def make_train_row(row, answer):
    """검수를 통과한 교사의 답으로 학습 행 하나를 만듦.

    입력: row: 교사 답 dict (ticket, response), answer: 읽은 답 "범주|우선순위"
    반환: {"ticket", "category", "priority", "messages"} (category, priority는 교사의 답)
    - 답이 '{'로 시작하면 교사의 글 그대로(응답 증류), 앞말이 붙어 있으면 JSON 한 줄만 남김
    """
    parts = answer.split("|")
    taught = {"ticket": row["ticket"], "category": parts[0], "priority": parts[1]}
    text = row["response"]
    if not text.startswith("{"):
        text = tickets.label_json(taught)
    taught["messages"] = tickets.to_messages(taught, text)
    return taught


def kept_correct(kept_rows, train_rows):
    """검수를 통과한 답 가운데 정답 라벨과 같은 비율 (확인용, 검수에는 쓰지 않음).

    입력: kept_rows: 남은 학습 행, train_rows: 정답이 있는 학습 티켓
    반환: 비율 (소수 셋째 자리)
    """
    truth = {}
    for row in train_rows:
        truth[row["ticket"]] = row["category"] + "|" + row["priority"]
    hits = 0
    for row in kept_rows:
        if truth.get(row["ticket"]) == row["category"] + "|" + row["priority"]:
            hits = hits + 1
    return round(hits / max(1, len(kept_rows)), 3)


def make_raw(row, response, cut):
    """self-test용 교사 답 한 건.

    입력: row: 티켓 dict, response: 답 글, cut: 잘림 여부
    반환: 교사 답 dict
    """
    return {"ticket": row["ticket"], "category": row["category"], "priority": row["priority"],
            "response": response, "cut": cut}


def teacher_messages(row):
    """교사에 보낼 메시지: 분류 규칙 글을 덧붙인 시스템 프롬프트 + 예시(few-shot) + 티켓.

    입력: row: 티켓 dict
    반환: 메시지 리스트 [system, (user, assistant) × 예시 수, user]
    - 예시는 학습 티켓의 끝 FEWSHOT건 (사람이 라벨을 붙여 둔 소수의 예, 교사에 넣는 앞 n건과 겹치지 않음)
    - 예시를 보여 주면 교사가 더 정확해지고, 학생은 그 교사의 답을 배움
    """
    system = tickets.SYSTEM_PROMPT + " " + tickets.GUIDELINE
    messages = [{"role": "system", "content": system}]
    all_train_rows = tickets.load_split("train")     # 학습 티켓 전체
    examples = all_train_rows[-FEWSHOT:]             # [-n:] = 끝에서 n개
    for example in examples:
        messages.append({"role": "user", "content": example["ticket"]})
        messages.append({"role": "assistant", "content": tickets.label_json(example)})
    messages.append({"role": "user", "content": row["ticket"]})
    return messages


def count_errors(replies):
    """서버 응답 가운데 오류가 난 건수.

    입력: replies: serving_utils.chat_many의 결과
    반환: 오류 건수
    """
    errors = 0
    for reply in replies:
        if reply["error"] != "":
            errors = errors + 1
    return errors


def teacher_score(base_url, test_rows):
    """교사를 평가 티켓으로 채점 (temperature 0, 학생과 같은 채점 함수).

    입력: base_url: 교사 서버 주소, test_rows: 평가 티켓 리스트
    반환: 지표 dict
    """
    lists = []
    for row in test_rows:
        lists.append(teacher_messages(row))
    replies = serving_utils.chat_many(base_url, lists, MAX_NEW, 0.0, None, WORKERS)
    assert count_errors(replies) == 0, "교사 서버 요청에 오류가 있음"
    preds = []
    for reply in replies:
        preds.append(reply["text"])
    result = tickets.score_predictions(test_rows, preds)
    return result


def evaluate(rows, adapter):
    """학생 모델 하나를 올려 평가 티켓으로 채점 → 내림.

    입력: rows: 평가 티켓 리스트, adapter: 어댑터 폴더 (""이면 기저)
    반환: 지표 dict
    """
    tokenizer = train.load_tokenizer()
    model = train.load_model(train.BASE_MODEL, False, adapter)
    result = train.eval_domain(model, tokenizer, rows)
    model = None
    train.free_gpu()
    return result


# ---------- wrapper 이름표 ----------
# 실제 동작
#   setup_: 준비
#   run_: 실행
#   save_: 저장
# 디버깅, 로그
#   debug_: 검증
#   log_: 화면 출력
def main():
    """실행 인자에 따라 self-test만 하거나 단계(gen, filter, train, compare)를 실행.

    입력: 없음 (실행 인자는 setup_args가 읽음)
    반환: 없음
    """
    args = setup_args()
    self_test()                                 # 모델을 올리기 전에 TODO(1), (2)부터 확인
    if args.self_test:
        return
    all_train_rows = tickets.load_split("train")     # 학습 티켓 전체
    train_rows = all_train_rows[:N_PROMPTS]          # [:n] = 앞에서 n개
    val_rows = tickets.load_split("val")
    test_rows = tickets.load_split("test")
    if args.stage == "gen" or args.stage == "all":
        run_gen(train_rows, test_rows)
    if args.stage == "filter" or args.stage == "all":
        if not run_filter(train_rows):                    # 앞 단계의 파일이 없으면 안내만 보이고 끝
            return
    if args.stage == "train" or args.stage == "all":
        if not run_train(train_rows, val_rows):
            return
    if args.stage == "compare" or args.stage == "all":
        if not run_compare(test_rows):
            return
    print("[PASS] ex07")


def setup_args():
    """실행 인자 읽기: --stage, --self-test.

    입력: 없음
    반환: 실행 인자
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all",
                        choices=["gen", "filter", "train", "compare", "all"])
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def run_gen(train_rows, test_rows):
    """교사 서버를 켜고 평가 티켓 채점, 학습 티켓 n × K개 생성 → data/teacher_raw.jsonl.

    입력: train_rows: 교사에 넣을 학습 티켓, test_rows: 평가 티켓
    반환: 없음
    - 교사 점수는 교사 답 파일과 짝으로 data 폴더에 저장 (compare 단계가 읽음)
    - 같은 티켓의 답 K개는 seed를 다르게 줌 (티켓 번호 × 10 + 답 번호)
    - 서버를 끈 뒤에 다음 단계(학습)로 감 (GPU 작업은 한 번에 하나)
    """
    print(f"[gen] 교사 서버 켜기 (슬롯 {WORKERS})")
    server = serving_utils.start_llm_server("ex07_teacher.log", WORKERS)
    base_url = server["base_url"]
    print(f"[gen] 교사 채점: 평가 {len(test_rows)}건 (temperature 0)")
    score = teacher_score(base_url, test_rows)
    ax.save_json(score, TEACHER_SCORE_PATH)
    lists = []
    seeds = []
    owners = []
    for index in range(len(train_rows)):
        for copy in range(K):
            lists.append(teacher_messages(train_rows[index]))
            seeds.append(index * 10 + copy)
            owners.append(index)
    print(f"[gen] 교사 생성: 티켓 {len(train_rows)}건 × {K}개 = {len(lists)}건")
    replies = serving_utils.chat_many(base_url, lists, MAX_NEW, TEMPERATURE, seeds, WORKERS)
    serving_utils.stop_server(server)
    assert count_errors(replies) == 0, "교사 서버 요청에 오류가 있음"
    raw = []
    for position in range(len(replies)):
        row = train_rows[owners[position]]
        reply = replies[position]
        raw.append({"ticket": row["ticket"],
                    "category": row["category"], "priority": row["priority"],
                    "response": reply["text"], "cut": reply["finish_reason"] != "stop"})
    ax.save_jsonl(raw, RAW_PATH)
    print(f"[gen] {len(raw)}건 → {RAW_PATH}")


def run_filter(train_rows):
    """data/teacher_raw.jsonl에 검수 규칙 적용 → data/distill_sft.jsonl, 수율 저장.

    입력: train_rows: 교사에 넣은 학습 티켓 (정답은 검수 뒤 확인용 kept_correct에만 씀)
    반환: 끝까지 했으면 True (교사 답 파일이 없으면 안내 뒤 False)
    """
    if not os.path.exists(RAW_PATH):
        print(f"[안내] 교사 답 파일이 없음: {RAW_PATH}")
        print("조치: --stage gen 을 먼저 실행")
        return False
    raw = ax.load_jsonl(RAW_PATH)
    filtered = filter_rows(raw)                  # TODO(1)
    kept_rows = filtered["rows"]
    log = filtered["log"]
    log["kept_correct"] = kept_correct(kept_rows, train_rows)
    ax.save_jsonl(kept_rows, SFT_PATH)
    ax.save_json(log, ax.result_path("ex07_distill_yield.json"))
    log_yield(log)
    return True


def run_train(train_rows, val_rows):
    """두 학생을 같은 설정으로 학습: 증류(교사 답) → outputs/adapter_distill,
    라벨 SFT(같은 티켓 + 정답 라벨) → outputs/adapter_label.

    입력: train_rows: 교사에 넣은 학습 티켓, val_rows: 검증 티켓
    반환: 끝까지 했으면 True (증류 데이터가 없으면 안내 뒤 False)
    """
    if not os.path.exists(SFT_PATH):
        print(f"[안내] 증류 데이터가 없음: {SFT_PATH}")
        print("조치: --stage filter 를 먼저 실행")
        return False
    val_messages = []
    for row in val_rows:
        val_messages.append(row["messages"])
    distill_messages = []
    for row in ax.load_jsonl(SFT_PATH):
        distill_messages.append(row["messages"])
    label_messages = []
    for row in train_rows:
        label_messages.append(row["messages"])
    print(f"[train] 증류 학생: {len(distill_messages)}건, {EPOCHS} epoch")
    # True = 4비트로 올려 학습(QLoRA), 16 = LoRA 랭크 r, 32 = alpha, 0.0002 = 학습률 (두 학생에 같은 설정을 씀)
    train.train_sft(distill_messages, val_messages, ax.output_path("adapter_distill"),
                    True, 16, 32, 0.0002, EPOCHS)
    print(f"[train] 라벨 SFT 학생: {len(label_messages)}건, {EPOCHS} epoch")
    train.train_sft(label_messages, val_messages, ax.output_path("adapter_label"),
                    True, 16, 32, 0.0002, EPOCHS)
    return True


def run_compare(test_rows):
    """교사(gen 단계에서 잰 값), 기저, 증류 학생, 라벨 SFT 학생을 같은 평가 티켓으로 비교.

    입력: test_rows: 평가 티켓
    반환: 끝까지 했으면 True (증류 어댑터가 없으면 안내 뒤 False)
    - 학생은 하나씩 올려 재고 내림 (두 모델을 함께 올리지 않음)
    - 교사 점수는 data/teacher_score.json에서 읽음 (교사 서버를 다시 켜지 않음), 없으면 교사 줄을 뺌
    """
    if not os.path.exists(ax.output_path("adapter_distill")):
        print("[안내] 증류 어댑터가 없음")
        print("조치: --stage train 을 먼저 실행")
        return False
    scores = {"base": evaluate(test_rows, "")}
    candidates = [["student_distill", "adapter_distill"], ["student_label", "adapter_label"]]
    for pair in candidates:
        folder = ax.output_path(pair[1])
        if os.path.exists(folder):
            print(f"[compare] {pair[0]}")
            scores[pair[0]] = evaluate(test_rows, folder)
    if os.path.exists(TEACHER_SCORE_PATH):
        scores["teacher"] = ax.load_json(TEACHER_SCORE_PATH)
    else:
        print(f"[안내] 교사 점수 파일이 없어 교사 줄을 빼고 비교: {TEACHER_SCORE_PATH}")
    gaps = score_gaps(scores, "base")            # TODO(2)
    leak = count_leak(test_rows)
    save_compare(scores, gaps, leak)
    log_compare(scores, gaps, leak)
    debug_check(scores, gaps)
    return True


def count_leak(test_rows):
    """증류 데이터의 티켓과 평가 티켓이 글자까지 같은 건수.

    입력: test_rows: 평가 티켓
    반환: 겹친 건수
    """
    train_tickets = {}
    for row in ax.load_jsonl(SFT_PATH):
        train_tickets[row["ticket"]] = True
    leak = 0
    for row in test_rows:
        if row["ticket"] in train_tickets:
            leak = leak + 1
    return leak


def save_compare(scores, gaps, leak):
    """비교 결과를 results/ex07_distill_compare.json에 저장.

    입력: scores, gaps, leak: 앞 단계의 결과
    반환: 없음
    """
    result = {"leak_overlap": leak, "gaps": gaps, "results": scores}
    ax.save_json(result, ax.result_path("ex07_distill_compare.json"))


def log_yield(log):
    """검수 깔때기를 화면에 보임.

    입력: log: 수율 dict
    반환: 없음
    """
    print("\n검수 단계       | 탈락 | 남은 건수")
    left = log["raw"]
    # {:<14} = 왼쪽 맞춤 14칸, {:4d} = 정수를 오른쪽 맞춤 4칸
    print(f"{'생성':<14} |      | {left}")
    for name in STEPS:
        left = left - log[name]
        print(f"{name:<14} | {log[name]:4d} | {left}")
    print(f"통과율 {log['pass_rate']}, 덮은 티켓 {log['prompts_covered']}건")
    print(f"남은 답 가운데 정답과 같은 비율(확인용): {log['kept_correct']}")


def log_compare(scores, gaps, leak):
    """비교 표를 화면에 보임.

    입력: scores, gaps, leak: 앞 단계의 결과
    반환: 없음
    """
    print("\n모델             | exact | 점수 차")
    for row in gaps:
        score = scores[row["model"]]
        # {:<16} = 왼쪽 맞춤 16칸, {:.3f} = 소수 셋째 자리, {:+.3f} = 부호를 붙여 소수 셋째 자리
        print(f"{row['model']:<16} | {score['exact_acc']:.3f} | {row['gain']:+.3f}")
    print(f"증류 데이터와 평가 티켓이 글자까지 같은 건수: {leak}")


def debug_check(scores, gaps):
    """비교 결과 확인 → 단계 끝 표시.

    입력: scores, gaps: 앞 단계의 결과
    반환: 없음 (기준에 맞지 않으면 assert에서 멈춤)
    - 꼴: 기저와 증류 학생이 있음 (교사 줄은 교사 점수 파일이 있을 때만)
    - 실측에서 성립한 방향만 판정: 증류 학생이 기저보다 노이즈 폭(0.05)보다 크게 높음
    """
    assert "base" in scores, "기저 점수가 있어야 함"
    assert "student_distill" in scores, "증류 학생 점수가 있어야 함"
    distill_gain = 0.0
    for row in gaps:
        if row["model"] == "student_distill":
            distill_gain = row["gain"]
    assert distill_gain > 0.05, "증류 학생이 기저보다 오르지 않음"
    print(f"산출: {ax.result_path('ex07_distill_compare.json')}")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
