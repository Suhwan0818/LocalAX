"""수업 7 실습 티켓 도우미: 헬프데스크 티켓 데이터 만들기와 읽기, 챗 메시지, 예측 읽기, 채점

- 실습 파일은 이 모듈을 tickets라는 이름으로 불러 씀: import ticket_common as tickets
- 과제: 사내 IT 헬프데스크 티켓 한 건을 읽고 분류 결과를 JSON 한 줄로 답함
    입력 예: [재무팀] 사내망에서 외부 사이트 접속이 느립니다. 오늘 중으로 확인 부탁드립니다.
    정답 예: {"category": "네트워크", "priority": "보통"}
- 데이터(data/ 폴더, 한 줄에 티켓 하나)
    tickets_train.jsonl  학습용 600건
    tickets_val.jsonl    검증용 74건(학습 도중 손실을 재는 데 씀)
    tickets_test.jsonl   평가용 160건(학습에 쓰지 않음)
    raft_samples.jsonl   RAFT 꼴 샘플 50건
- 티켓 한 건(행 dict)의 키
    ticket: 티켓 글, category: 범주, priority: 우선순위
    messages: 챗 메시지 3개(system, user, assistant)
- 이 모듈은 모델을 올리지 않음(GPU 불필요) → 모델 올리기, 학습, 생성은 train_common.py
- 약속
  - 값을 여러 개 돌려줄 때는 dict 하나
  - 표는 행 dict의 리스트

기호
  SFT: 지도 미세조정(Supervised Fine-Tuning), 질문과 정답 쌍으로 학습
  RAFT: 검색 문서를 함께 주고 근거를 인용해 답하게 학습하는 데이터 꼴
        (Retrieval-Augmented Fine-Tuning)
  oracle 문서: 정답의 근거가 든 문서
  방해 문서: 정답과 무관한 문서
  JSON: 중괄호와 대괄호로 값을 적는 글 형식
  JSONL: 한 줄에 JSON 값 하나씩 적는 파일 형식
  seed: 난수의 출발값(같은 seed면 같은 순서로 뽑음)
  rng: 난수 생성기(random.Random)
  json_valid: 답이 JSON 객체로 읽힌 비율
  category_acc, priority_acc: 범주, 우선순위가 맞은 비율
  exact_acc: 범주와 우선순위가 둘 다 맞은 비율
  p50, p95: 값을 크기 순으로 세웠을 때 50%, 95% 자리의 값
자가 점검: pyc ticket_common.py   (데이터 생성, 예측 읽기, 채점 확인, GPU 불필요)
"""

import json
import random
import re

import axlab_common as ax

CATEGORIES = ["계정", "네트워크", "하드웨어", "소프트웨어", "보안"]   # 범주 5개
PRIORITIES = ["높음", "보통", "낮음"]                               # 우선순위 3개
# 분류기에 주는 시스템 프롬프트(모든 티켓에 같음)
SYSTEM_PROMPT = (
    "너는 사내 IT 헬프데스크 티켓 분류기다. 티켓을 읽고 JSON 한 줄만 출력한다. "
    '형식: {"category": "계정|네트워크|하드웨어|소프트웨어|보안", "priority": "높음|보통|낮음"}'
)
# 분류 규칙을 글로 풀어 쓴 것(교사 모델의 프롬프트에 덧붙일 때 씀)
GUIDELINE = (
    "분류 규칙: 로그인·비밀번호·권한·계정 잠금=계정 / VPN·와이파이·인터넷·사내망=네트워크 / "
    "노트북·모니터·프린터·키보드 등 장비=하드웨어 / 프로그램 설치·오류·업데이트·라이선스=소프트웨어 / "
    "피싱·악성코드·유출·의심 메일=보안. 우선순위: 여러 명·전사·업무 중단·고객 영향이 언급되면 높음, "
    "단순 문의·요청·여유 있음이면 낮음, 그 외 보통."
)
# 범주마다 티켓 본문 후보 9개
SUBJECTS = {
    "계정": ["사내 포털 로그인이 안 됩니다", "비밀번호를 5회 틀려 계정이 잠겼습니다",
             "ERP 결재 권한이 사라졌습니다", "신규 입사자 계정 생성이 필요합니다",
             "그룹웨어 비밀번호 변경 화면이 뜨지 않습니다", "퇴사자 계정 권한 회수가 필요합니다",
             "메일 2단계 인증 기기를 바꾸고 싶습니다", "공용 계정 접근 권한을 요청합니다",
             "로그인할 때 계정 정보가 맞지 않다고 나옵니다"],
    "네트워크": ["VPN 접속이 계속 끊깁니다", "3층 와이파이가 잡히지 않습니다",
               "사내망에서 외부 사이트 접속이 느립니다", "회의실 유선 랜이 연결되지 않습니다",
               "재택 중 VPN 인증서 오류가 납니다", "공유 드라이브 연결이 끊어집니다",
               "와이파이에 연결돼도 인터넷이 되지 않습니다", "사내망 IP 충돌 경고가 뜹니다",
               "VPN 연결 속도가 매우 느립니다"],
    "하드웨어": ["노트북 배터리가 30분도 못 갑니다", "모니터 화면이 깜빡입니다",
               "프린터에서 용지 걸림이 반복됩니다", "키보드 일부 키가 눌리지 않습니다",
               "도킹 스테이션 인식이 안 됩니다", "노트북 팬 소음이 심합니다",
               "모니터 한 대가 인식되지 않습니다", "프린터 토너 교체가 필요합니다",
               "노트북 전원이 갑자기 꺼집니다"],
    "소프트웨어": ["엑셀이 실행 직후 종료됩니다", "디자인 툴 라이선스가 만료되었습니다",
                "보안 업데이트 후 메신저가 실행되지 않습니다", "통계 프로그램 설치를 요청합니다",
                "브라우저 확장 프로그램 설치 승인이 필요합니다",
                "회계 프로그램에서 오류 코드 0x80이 뜹니다",
                "문서 편집기 업데이트 후 파일이 열리지 않습니다", "화상회의 프로그램 설치가 필요합니다",
                "사내 메신저가 업데이트 후 자꾸 멈춥니다"],
    "보안": ["대표 명의로 의심 메일을 받았습니다", "첨부 파일 실행 후 바탕화면 파일이 암호화되었습니다",
             "고객 자료가 외부 메일로 발송된 것 같습니다", "출처 불명 USB를 꽂았습니다",
             "피싱 링크를 클릭해 로그인 정보를 입력했습니다", "백신에서 악성코드 탐지 알림이 떴습니다",
             "업무 PC에서 알 수 없는 프로그램이 저절로 실행됩니다",
             "의심스러운 첨부 파일이 든 메일을 열었습니다",
             "외부인이 사내 자료를 요청하는 전화를 받았습니다"],
}
# 우선순위마다 티켓 끝 문장 후보 6개(우선순위는 이 문장으로 정해짐)
TAILS = {
    "높음": ["팀 전체가 같은 증상입니다.", "전사 공지 직후부터 업무가 중단되었습니다.",
             "고객 응대가 멈춘 상태입니다.", "여러 명이 동시에 겪고 있습니다.",
             "전사 결재가 모두 막혀 있습니다.", "고객 주문 처리가 중단되었습니다."],
    "보통": ["오늘 중으로 확인 부탁드립니다.", "어제부터 이런 증상이 있습니다.", "재부팅해도 같습니다.",
             "업무에 약간 불편이 있습니다.", "오후까지 봐 주시면 좋겠습니다.",
             "가끔 같은 증상이 반복됩니다."],
    "낮음": ["급하지 않으니 시간 날 때 봐 주세요.", "단순 문의입니다.", "다음 주까지만 처리되면 됩니다.",
             "방법만 알려 주시면 됩니다.", "여유 있을 때 처리해 주세요.", "참고로 여쭤봅니다."],
}
TEAMS = ["영업팀", "재무팀", "인사팀", "연구소", "생산관리팀", "마케팅팀", "법무팀", "고객지원팀",
         "총무팀", "구매팀", "품질팀", "전략기획팀"]
# 열 건 가운데 세 건꼴로 덧붙는 문장(분류와 무관한 잡음)
EXTRAS = ["사번은 메일로 드리겠습니다.", "자리 번호는 B-12입니다.", "윈도우 11 사용 중입니다."]
# 일반 지식 20문항(학습 뒤에 원래 알던 것을 잊었는지 볼 때 씀): 질문, 허용 답 목록
GENERAL_QA = [
    {"question": "대한민국의 수도는? 한 단어로 답하라.", "answers": ["서울"]},
    {"question": "일본의 수도는? 한 단어로 답하라.", "answers": ["도쿄", "Tokyo"]},
    {"question": "프랑스의 수도는? 한 단어로 답하라.", "answers": ["파리", "Paris"]},
    {"question": "17 + 25 = ? 숫자만 답하라.", "answers": ["42"]},
    {"question": "9 × 8 = ? 숫자만 답하라.", "answers": ["72"]},
    {"question": "100 - 37 = ? 숫자만 답하라.", "answers": ["63"]},
    {"question": "물의 화학식은? 기호만 답하라.", "answers": ["H2O", "H₂O"]},
    {"question": "1년은 몇 개월? 숫자만 답하라.", "answers": ["12"]},
    {"question": "빛의 삼원색 중 R은 무슨 색? 한 단어로.",
     "answers": ["빨강", "빨간", "적색", "red", "Red"]},
    {"question": "What is the capital of Germany? One word.", "answers": ["Berlin"]},
    {"question": "What is 6 squared? Number only.", "answers": ["36"]},
    {"question": "Opposite of 'hot'? One word.", "answers": ["cold", "Cold"]},
    {"question": "How many days are in a week? Number only.", "answers": ["7"]},
    {"question": "태양계에서 가장 큰 행성은? 한 단어로.", "answers": ["목성", "Jupiter"]},
    {"question": "Python에서 리스트 길이를 구하는 내장 함수 이름은? 함수명만.",
     "answers": ["len"]},
    {"question": "한글을 창제한 조선의 왕은? 이름만.", "answers": ["세종"]},
    {"question": "144의 제곱근은? 숫자만.", "answers": ["12"]},
    {"question": "Which planet is known as the Red Planet? One word.", "answers": ["Mars"]},
    {"question": "HTTP 기본 포트 번호는? 숫자만.", "answers": ["80"]},
    {"question": "2의 10제곱은? 숫자만.", "answers": ["1024"]},
]
# 일반 글 한 단락(학습 전후로 이 글의 PPL을 재서 비교)
GENERAL_TEXT = (
    "인공지능 모델은 대량의 텍스트에서 다음 토큰을 예측하도록 학습된다. 이렇게 사전학습된 모델은 "
    "번역, 요약, 질의응답처럼 다양한 작업에 응용된다. The quick brown fox jumps over the lazy dog. "
    "Large language models are trained on diverse corpora and can follow instructions "
    "after alignment. "
    "서울은 대한민국의 수도이며 한강이 도시를 가로질러 흐른다. 물은 섭씨 100도에서 끓는다."
)


# ---------- 티켓 만들기 ----------
def make_rng(seed):
    """난수 생성기를 만듦(같은 seed면 늘 같은 순서로 뽑음).

    입력: seed: 난수의 출발값(정수)
    반환: 난수 생성기(make_ticket, make_raft_sample에 넘김)
    """
    return random.Random(seed)


def make_ticket(rng):
    """티켓 한 건을 무작위로 만듦.

    입력: rng: 난수 생성기(make_rng)
    반환: 티켓 dict
      ticket: "[팀] 본문. 끝 문장" 꼴의 글(열 건 가운데 세 건꼴로 잡음 문장이 더 붙음)
      category: 범주(본문을 고른 범주)
      priority: 우선순위(끝 문장을 고른 우선순위)
    - 뽑는 순서: 범주 → 우선순위(높음 3, 보통 4, 낮음 3의 비율) → 팀 → 본문 → 끝 문장 → 잡음 여부
    """
    category = rng.choice(CATEGORIES)
    picked = rng.choices(PRIORITIES, weights=[3, 4, 3])   # weights: 뽑힐 비율, 결과는 리스트
    priority = picked[0]
    team = rng.choice(TEAMS)
    subject = rng.choice(SUBJECTS[category])
    tail = rng.choice(TAILS[priority])
    text = f"[{team}] {subject}. {tail}"
    if rng.random() < 0.3:                                # 0 이상 1 미만의 수를 뽑아 0.3보다 작을 때만
        text = text + " " + rng.choice(EXTRAS)
    return {"ticket": text, "category": category, "priority": priority}


def make_split(count, seed):
    """티켓을 count건 만듦.

    입력
      count: 만들 건수
      seed: 난수의 출발값(같은 seed면 같은 티켓들, count를 늘리면 앞부분은 그대로이고 뒤에 더 붙음)
    반환: 티켓 dict의 리스트
    """
    rng = make_rng(seed)
    rows = []
    for number in range(count):
        rows.append(make_ticket(rng))
    return rows


def make_splits(n_train=600, n_val=75, n_test=200, n_test_keep=160):
    """학습, 검증, 평가 데이터를 한꺼번에 만듦(평가 티켓이 학습 데이터에 새지 않게 걸러 냄).

    입력
      n_train: 학습 티켓 수(seed 1)
      n_val: 검증 티켓 후보 수(seed 2)
      n_test: 평가 티켓 후보 수(seed 3)
      n_test_keep: 걸러 낸 뒤 남길 평가 티켓 수(앞에서부터)
    반환: dict {"train": 리스트, "val": 리스트, "test": 리스트}
      행마다 ticket, category, priority, messages(system, user, assistant)
    - 학습 데이터에 글자까지 같은 티켓이 있으면 검증, 평가에서 뺌(누수 방지)
    - 기본값으로 부르면 data/ 폴더의 세 파일과 같은 내용(학습 600, 검증 74, 평가 160)
    - 규모를 키울 때는 네 수를 같은 배수로 늘림(예: 2배 = 1200, 150, 400, 320)
      → 학습 데이터의 앞 600건은 그대로이고 뒤에 더 붙음
    """
    train = make_split(n_train, 1)
    val_all = make_split(n_val, 2)
    test_all = make_split(n_test, 3)
    train_texts = {}                       # 학습 티켓 글 → True (있는지 빨리 찾으려고 dict에 담음)
    for row in train:
        train_texts[row["ticket"]] = True
    test = []
    for row in test_all:
        if row["ticket"] not in train_texts:
            test.append(row)
    test = test[:n_test_keep]              # 슬라이스 [:n] = 앞에서 n개
    val = []
    for row in val_all:
        if row["ticket"] not in train_texts:
            val.append(row)
    splits = {"train": train, "val": val, "test": test}
    for name in splits:                    # for 키 in dict: 키를 하나씩 꺼냄
        for row in splits[name]:
            row["messages"] = to_messages(row, label_json(row))
    return splits


def save_splits(splits, suffix=""):
    """make_splits가 만든 데이터를 data/ 폴더에 JSONL 파일로 저장.

    입력
      splits: {"train", "val", "test"} dict
      suffix: 파일 이름 끝에 붙일 글(예: "_x2" → tickets_train_x2.jsonl, 기본 ""은 원래 이름)
    반환: 저장한 경로 dict {"train", "val", "test"}
    """
    paths = {}
    for name in splits:
        path = ax.data_path(f"tickets_{name}{suffix}.jsonl")
        ax.save_jsonl(splits[name], path)
        paths[name] = path
    return paths


def load_split(name, suffix=""):
    """data/ 폴더의 티켓 파일 하나를 읽음.

    입력
      name: "train", "val", "test" 가운데 하나
      suffix: 파일 이름 끝에 붙은 글(기본 "")
    반환: 티켓 dict의 리스트(ticket, category, priority, messages)
    예: test_rows = tickets.load_split("test")
    """
    return ax.load_jsonl(ax.data_path(f"tickets_{name}{suffix}.jsonl"))


def label_counts(rows):
    """티켓들의 범주별, 우선순위별 건수를 셈.

    입력: rows: 티켓 dict의 리스트
    반환: dict {"category": {범주: 건수}, "priority": {우선순위: 건수}} (CATEGORIES, PRIORITIES 순)
    """
    by_category = {}
    for name in CATEGORIES:
        by_category[name] = 0
    by_priority = {}
    for name in PRIORITIES:
        by_priority[name] = 0
    for row in rows:
        by_category[row["category"]] = by_category[row["category"]] + 1
        by_priority[row["priority"]] = by_priority[row["priority"]] + 1
    return {"category": by_category, "priority": by_priority}


# ---------- 정답 글, 챗 메시지 ----------
def label_json(row):
    """티켓의 정답을 JSON 한 줄로 적음.

    입력: row: 티켓 dict(category, priority)
    반환: 문자열(예: '{"category": "네트워크", "priority": "보통"}')
    """
    label = {"category": row["category"], "priority": row["priority"]}
    return json.dumps(label, ensure_ascii=False)   # ensure_ascii=False: 한글을 그대로 적음


def to_messages(row, answer=None):
    """티켓 한 건을 챗 메시지 리스트로 바꿈.

    입력
      row: 티켓 dict(ticket)
      answer: assistant가 할 답 글(None이면 넣지 않음 → 모델에 물어볼 때)
    반환: 메시지 리스트
      [system(분류기 지시), user(티켓 글)] 또는 [system, user, assistant(answer)]
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": row["ticket"]}]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages


# ---------- 예측 읽기, 채점 ----------
def parse_pred(text):
    """모델의 답 글에서 첫 JSON 객체({ … })를 찾아 dict로 읽음.

    입력: text: 모델의 답 글
    반환: dict, 못 읽으면 None
      None인 경우: 중괄호가 없음, JSON으로 읽히지 않음, 객체가 아님
    예: parse_pred('답: {"category": "계정", "priority": "높음"}') → {"category": "계정", …}
    """
    # 정규식 \\{.*?\\} = 첫 '{'부터 가장 가까운 '}'까지, re.S = 줄바꿈도 '아무 글자'에 포함
    found = re.search(r"\{.*?\}", text, re.S)
    if not found:
        return None
    try:
        value = json.loads(found.group(0))   # group(0) = 찾은 글 전체
    except Exception:
        return None
    if isinstance(value, dict):              # JSON 객체({ … })만 예측으로 인정
        return value
    return None


def score_predictions(rows, preds):
    """예측 글들을 정답과 견주어 네 지표를 냄.

    입력
      rows: 티켓 dict의 리스트(정답 category, priority)
      preds: 모델의 답 글 리스트(rows와 같은 순서)
    반환: 지표 dict
      n: 문항 수
      json_valid: JSON 객체로 읽힌 답의 비율(형식)
      category_acc: 범주가 맞은 비율(내용)
      priority_acc: 우선순위가 맞은 비율(내용)
      exact_acc: 범주와 우선순위가 둘 다 맞은 비율
      sample_pred: 첫 답의 앞 120자
    - JSON으로 읽히지 않은 답은 세 정확도에서 모두 틀린 것으로 셈
    """
    valid = 0
    category_hits = 0
    priority_hits = 0
    both_hits = 0
    for index in range(len(rows)):
        row = rows[index]
        predicted = parse_pred(preds[index])
        if predicted is None:
            continue
        valid = valid + 1
        category_ok = predicted.get("category") == row["category"]
        priority_ok = predicted.get("priority") == row["priority"]
        if category_ok:
            category_hits = category_hits + 1
        if priority_ok:
            priority_hits = priority_hits + 1
        if category_ok and priority_ok:
            both_hits = both_hits + 1
    count = len(rows)
    return {"n": count, "json_valid": valid / count, "category_acc": category_hits / count,
            "priority_acc": priority_hits / count, "exact_acc": both_hits / count,
            "sample_pred": preds[0].strip()[:120]}


def general_questions():
    """일반 지식 20문항의 질문만 모음.

    입력: 없음
    반환: 질문 글 리스트(GENERAL_QA 순)
    """
    questions = []
    for item in GENERAL_QA:
        questions.append(item["question"])
    return questions


def score_general(preds):
    """일반 지식 20문항의 정답률을 냄.

    입력: preds: 모델의 답 글 리스트(GENERAL_QA와 같은 순서)
    반환: 정답률(0~1) — 허용 답 가운데 하나라도 답 글에 들어 있으면 정답
    """
    hits = 0
    for index in range(len(GENERAL_QA)):
        correct = False
        for answer in GENERAL_QA[index]["answers"]:
            if answer in preds[index]:
                correct = True
                break
        if correct:
            hits = hits + 1
    return hits / len(GENERAL_QA)


def percentile(values, q):
    """값들의 백분위(가장 가까운 자리의 값을 그대로 고름).

    입력
      values: 숫자 리스트
      q: 0~100 사이의 자리(50 = p50, 95 = p95)
    반환: 그 자리의 값
    - 자리 = round(q ÷ 100 × (개수 − 1)), 크기 순으로 세운 뒤 그 자리의 값
    예: percentile([0.1, 0.2, 0.3, 0.4, 0.5], 50) → 0.3
    """
    ordered = sorted(values)
    position = int(round(q / 100 * (len(ordered) - 1)))
    if position > len(ordered) - 1:
        position = len(ordered) - 1
    return ordered[position]


# ---------- RAFT 샘플 ----------
def rule_document(category):
    """범주 하나의 배정 규정 문서를 만듦(make_raft_sample이 부름).

    입력: category: 범주 이름
    반환: 문서 글(예: "[규정-계정] 계정 유형 티켓은 계정 담당 큐로 배정한다.")
    """
    return f"[규정-{category}] {category} 유형 티켓은 {category} 담당 큐로 배정한다."


def make_raft_sample(rng, row):
    """티켓 한 건으로 RAFT 샘플을 만듦: 정답 문서 1개와 방해 문서 3개를 섞고, 답에 근거를 인용.

    입력
      rng: 난수 생성기(make_rng)
      row: 티켓 dict(ticket, category, priority)
    반환: 샘플 dict
      question: 티켓 글
      documents: 문서 글 리스트(방해 문서 3개 + 열에 여덟은 oracle 문서, 순서를 섞음)
      answer: "##근거: (인용한 문서 또는 '제공 문서에 직접 근거 없음')\\n##답: (정답 JSON)"
    - oracle 문서를 일부러 뺀 샘플(열에 둘): 문서에 근거가 없을 때 없다고 답하는 법을 배우게 함
    """
    oracle = rule_document(row["category"])
    distractors = []
    for category in CATEGORIES:            # 정답 범주를 뺀 나머지 4개 = 방해 문서 후보
        if category != row["category"]:
            distractors.append(rule_document(category))
    documents = rng.sample(distractors, 3)   # 방해 문서 3개를 뽑음
    if rng.random() < 0.8:                   # 열에 여덟은 oracle 문서를 넣음
        documents.append(oracle)
    rng.shuffle(documents)                   # 순서를 섞음(자리로 정답을 맞히지 못하게)
    evidence = "제공 문서에 직접 근거 없음"
    if oracle in documents:
        evidence = oracle
    answer = f"##근거: {evidence}\n##답: {label_json(row)}"
    return {"question": row["ticket"], "documents": documents, "answer": answer}


# ---------- 자가 점검 ----------
def self_check():
    """데이터 생성, 예측 읽기, 채점을 모델 없이 확인하고 값을 화면에 냄.

    입력: 없음
    반환: 없음
    """
    splits = make_splits()
    saved_train = load_split("train")
    saved_test = load_split("test")
    print("만든 건수:", len(splits["train"]), len(splits["val"]), len(splits["test"]))
    print("첫 티켓:", splits["train"][0]["ticket"])
    print("범주 분포:", label_counts(splits["train"])["category"])
    row = saved_test[0]
    preds = [label_json(row), '{"category": "보안", "priority": "높음"}', "JSON 없음", "{}"]
    rows = [row, row, row, row]
    score = score_predictions(rows, preds)
    print("채점:", score)
    raft = make_raft_sample(make_rng(0), saved_train[0])
    print("RAFT 문서 수:", len(raft["documents"]))
    assert splits["train"] == saved_train, "다시 만든 학습 데이터가 data/의 파일과 다름"
    assert splits["test"] == saved_test, "다시 만든 평가 데이터가 data/의 파일과 다름"
    assert parse_pred("설명 {\"a\": 1} 끝") == {"a": 1}, "글 속의 JSON을 읽지 못함"
    assert parse_pred("JSON 없음") is None, "JSON이 없는데 값을 돌려줌"
    assert score["json_valid"] == 0.75, "json_valid가 다름"
    assert score["exact_acc"] == 0.25, "exact_acc가 다름"
    assert percentile([0.1, 0.2, 0.3, 0.4, 0.5], 50) == 0.3, "백분위가 다름"
    print("[PASS] ticket_common")


# 이 파일을 직접 실행했을 때만 자가 점검을 함 (다른 파일에서 import하면 실행하지 않음)
if __name__ == "__main__":
    self_check()
