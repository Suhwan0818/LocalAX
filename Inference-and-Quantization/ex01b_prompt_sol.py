"""ex01b 프롬프트 설계 3실험 (M3 실습 1b, 정답)

- 대응 슬라이드: M3 실습 1b · 'Zero-shot vs Few-shot' · '기법 1 · 역할 부여' · '기법 2 · 명세화' · 'CoT의 효과 영역과 형식'

학습 목표
- 같은 과제 · 같은 디코딩 설정(T=0.7 · seed 고정)에서 프롬프트만 바꿔 정확도와 토큰 비용을 같은 표에 기록
- ① 예시 · 규칙: 분류 16문항(쉬움 8 · 경계 8) × {0, 8}-shot × {사내 규칙 없음, 명시} → 정확도 · prompt_tokens
  경계 문항은 사내 분류 규칙을 알아야 맞힘 → 예시만 · 규칙만 · 둘 다 중 무엇이 규칙을 전달하는지 확인
- ② 패턴 A/B: 같은 요약 과제, '역할 · 명세 없음' vs '역할 + 명세 체크리스트' → 형식 준수율 · 재시도 수
- ③ CoT 유무: 단계 추론 5문항, '답만' vs '단계적으로 생각한 뒤 답' → 정확도 · completion_tokens 배수
- 공통: 문항당 3회 반복 후 다수결

서버: 실습 1과 같은 llama-server :8091(Qwen3.5-4B Q4_K_M). 떠 있으면 그대로 쓰고,
      없으면(ex01 정답 파일은 끝나면 서버를 닫음) 이 파일이 같은 설정으로 띄우고 닫음.

TODO (q에서 비우는 곳 6개 · 서버 · 호출 · 다수결 · 표 · 검증은 제공)
- TODO(1) format_ok: SPEC 형식 준수 판정
- TODO(2) cls_messages: few-shot 메시지 배열 (예시 k쌍)
- TODO(3) sum_messages: B안 = 역할 + 명세 체크리스트 프롬프트
- TODO(4) exp_pattern: 형식 위반 시 교정 지시를 붙여 재시도
- TODO(5) cot_messages: CoT 유무 지시 ('답: <숫자>' 형식)
- TODO(6) cls_system: 사내 분류 규칙(HOUSE_RULES)을 태그로 감싸 system 지시에 덧붙임
- --dry-run은 TODO(1) · (2) · (3) · (5) · (6)만 씀 → 서버 없이 먼저 확인

실행: pyc ex01b_prompt_sol.py
      pyc ex01b_prompt_sol.py --dry-run     # 서버 없이 프롬프트·문항만 출력
산출: results/ex01b_prompt.md (열 = 실험 · 조건 · 정확도 · prompt_tokens · completion_tokens · 비고)
"""

from __future__ import annotations

import argparse
import contextlib
import re

from openai import OpenAI

import axlab_common as ax

MODEL_KEY = "qwen35_4b_q4km"
PORT = 8091
TEMPERATURE = 0.7   # 세 실험 공통
SEED = 42
REPEAT = 3          # 문항당 3회 반복 후 다수결
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}
SHOT_CONDS = ((0, False), (8, False), (0, True), (8, True))  # 실험 ① (예시 수 k, 사내 규칙 명시 여부)

# ---------- 과제 ① 고객 문의 → 4개 카테고리 ----------
LABELS = ["배송", "환불", "계정", "제품문의"]
HOUSE_RULES = [  # 사내 분류 규칙: 라벨 이름만으로는 알 수 없음 → 예시(SHOTS)나 명시(TODO(6))로 전달
    "교환 요청은 환불 (교환 · 반품을 같은 팀이 처리)",                       # 규칙 1
    "결제 수단 · 포인트 · 쿠폰 · 영수증 문의는 계정",                        # 규칙 2
    "파손 · 오배송으로 도착한 건은 환불 (배송 아님)",                        # 규칙 3
    "주문 전 배송 가능 지역 · 배송비 · 도착 예정일 문의는 제품문의 (배송 = 주문 후 진행 건)",  # 규칙 4
]
SHOTS = [  # few-shot 예시(평가 문항과 겹치지 않음) · 라벨마다 2개 · 규칙마다 1개
    ("주문한 지 일주일인데 아직 출고가 안 됐어요.", "배송"),
    ("받은 셔츠를 한 치수 큰 걸로 교환해 주세요.", "환불"),        # 규칙 1
    ("기본 결제 수단을 계좌이체로 바꾸고 싶어요.", "계정"),        # 규칙 2
    ("아직 주문 전인데, 부산까지 배송비랑 도착일이 어떻게 되나요?", "제품문의"),  # 규칙 4
    ("택배사 송장번호가 조회가 안 됩니다.", "배송"),
    ("받은 화분이 깨져서 왔어요.", "환불"),                       # 규칙 3
    ("비밀번호를 바꿨는데 로그인이 안 돼요.", "계정"),
    ("이 청소기 배터리는 몇 분 가나요?", "제품문의"),
]
CLS_ITEMS = [  # (문의, 정답, 구분) · 쉬움 = 라벨 이름만으로 판별 · 경계 = 사내 규칙을 알아야 판별
    ("배송지 주소를 잘못 적었는데 바꿀 수 있나요?", "배송", "쉬움"),
    ("문 앞에 두라고 했는데 경비실에 맡겨졌다고 떠요.", "배송", "쉬움"),
    ("사이즈가 안 맞아서 반품하고 환불받고 싶어요.", "환불", "쉬움"),
    ("부분 환불은 며칠 걸리나요?", "환불", "쉬움"),
    ("회원 탈퇴는 어디서 하나요?", "계정", "쉬움"),
    ("이메일 인증 메일이 안 와요.", "계정", "쉬움"),
    ("이 노트북에 램 추가 슬롯이 있나요?", "제품문의", "쉬움"),
    ("방수 등급이 IP67인가요 IP68인가요?", "제품문의", "쉬움"),
    ("색상이 마음에 안 들어서 다른 색으로 교환하고 싶어요.", "환불", "경계"),      # 규칙 1
    ("선물 받은 머그컵을 다른 디자인으로 바꿀 수 있나요?", "환불", "경계"),        # 규칙 1
    ("적립 포인트 유효기간이 언제까지예요?", "계정", "경계"),                     # 규칙 2
    ("쿠폰함에 받은 쿠폰이 안 보여요.", "계정", "경계"),                         # 규칙 2
    ("상자가 찌그러져서 왔고 안에 컵이 깨져 있어요.", "환불", "경계"),            # 규칙 3
    ("주문한 것과 다른 상품이 왔어요.", "환불", "경계"),                         # 규칙 3
    ("제주도도 배송되나요? 주문하기 전에 물어봐요.", "제품문의", "경계"),         # 규칙 4
    ("지금 주문하면 언제쯤 받을 수 있어요?", "제품문의", "경계"),                # 규칙 4
]

# ---------- 과제 ② 요약 형식 ----------
SUM_DOCS = [
    "llama.cpp는 C/C++로 작성된 추론 엔진으로 GGUF 파일 하나에 가중치와 토크나이저, 챗 템플릿을 담는다. "
    "CPU와 GPU를 모두 지원하며 양자화된 모델을 적은 메모리로 돌릴 수 있다. llama-server는 OpenAI 호환 API를 제공한다.",
    "KV 캐시는 이전 토큰의 키와 값을 저장해 디코드 단계에서 다시 계산하지 않게 한다. "
    "컨텍스트가 길어질수록 메모리를 선형으로 더 쓰며 동시 사용자 수와 곱해져 VRAM 예산을 결정한다.",
    "샘플링은 temperature, top-k, top-p, min-p 같은 필터를 순서대로 적용해 다음 토큰을 고른다. "
    "temperature가 0이면 매번 확률이 가장 높은 토큰을 고르며 같은 입력에 같은 출력이 나온다.",
]
SPEC = "정확히 3줄, 각 줄은 '- '로 시작, 각 줄 40자 이하, 다른 문장 없음"
MAX_RETRY = 2  # 형식 위반 시 재시도 상한


def format_ok(text: str) -> bool:
    # TODO-BEGIN(1): SPEC(정확히 3줄 · 줄마다 '- '로 시작 · 40자 이하) 준수 여부를 True/False로
    lines = []
    for ln in text.strip().splitlines():  # 빈 줄은 빼고 모으기
        if ln.strip():
            lines.append(ln)
    if len(lines) != 3:  # 명세 ① 정확히 3줄
        return False
    for ln in lines:  # 명세 ② 줄마다 '- '로 시작 · 40자(+ '- ' 2자) 이하
        if not (ln.startswith("- ") and len(ln) <= 42):
            return False
    return True
    # TODO-END


# ---------- 과제 ③ 단계 추론 ----------
REASON_ITEMS = [
    ("사과 23개 중 7개를 먹고 남은 것을 4명이 똑같이 나누면 한 명당 몇 개인가?", "4"),
    ("기차가 시속 80km로 2시간 30분 달리면 몇 km를 가는가?", "200"),
    ("3개에 1,200원인 볼펜 12개는 얼마인가? 숫자만.", "4800"),
    ("철수는 영희보다 3살 많고 영희는 민수보다 5살 적다. 민수가 20살이면 철수는 몇 살인가?", "18"),
    ("토큰당 32KiB인 KV 캐시로 8,192토큰을 담으면 몇 MiB인가?", "256"),
]


def last_number(text: str) -> str:
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    if not nums:  # 숫자가 없으면 빈 답
        return ""
    return nums[-1].replace(",", "").rstrip(".")  # 마지막 숫자 · 천 단위 쉼표 · 끝 마침표 제거


def chat(client: OpenAI, messages: list[dict], seed: int) -> tuple[str, int, int]:
    r = client.chat.completions.create(model="local", messages=messages, temperature=TEMPERATURE,
                                       seed=seed, max_tokens=512, extra_body=NO_THINK)
    u = r.usage
    text = r.choices[0].message.content
    if not text:  # 내용이 없으면(None) 빈 문자열
        text = ""
    return text, u.prompt_tokens, u.completion_tokens


def majority(answers: list[str]) -> str:
    counts = {}
    for ans in answers:  # 답마다 나온 횟수 세기
        counts[ans] = counts.get(ans, 0) + 1
    best, best_n = None, 0
    for ans, n in counts.items():  # 최다 득표 답 ('>'라서 동률이면 먼저 나온 답 · most_common과 같음)
        if n > best_n:
            best, best_n = ans, n
    return best


# ---------- 실험 ① ----------
def cls_system(rules: bool) -> str:
    sys = f"고객 문의를 다음 중 하나로 분류하라: {', '.join(LABELS)}. 카테고리 이름만 출력."
    if not rules:  # 규칙 없음: 라벨 목록 · 출력 지시만
        return sys
    # TODO-BEGIN(6): 사내 분류 규칙 명시: HOUSE_RULES를 '- ' 목록으로 만들고 <사내 규칙> 태그로 감싸 sys 뒤에 덧붙임
    lines = []
    for rule in HOUSE_RULES:  # 규칙마다 한 줄
        lines.append(f"- {rule}")
    return sys + "\n<사내 규칙>\n" + "\n".join(lines) + "\n</사내 규칙>"
    # TODO-END


def cls_messages(query: str, k: int, rules: bool = False) -> list[dict]:
    # TODO-BEGIN(2): few-shot 메시지 배열: system 지시 → 예시 k쌍(user 문의 · assistant 정답) → 평가 문항
    msgs = [{"role": "system", "content": cls_system(rules)}]
    for q, a in SHOTS[:k]:
        msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    return msgs + [{"role": "user", "content": query}]
    # TODO-END


def parse_label(text: str) -> str:
    for lb in LABELS:
        if lb in text:
            return lb
    return text.strip()[:10]


def exp_shots(client: OpenAI) -> list[dict]:
    rows = []
    for k, rules in SHOT_CONDS:
        cond = f"{k}-shot + 사내 규칙" if rules else f"{k}-shot"
        correct = {"쉬움": 0, "경계": 0}
        total = {"쉬움": 0, "경계": 0}
        pt, ct = 0, 0
        for q, gold, kind in CLS_ITEMS:
            outs = []
            for r in range(REPEAT):
                t, p, c = chat(client, cls_messages(q, k, rules), SEED + r)
                outs.append(parse_label(t))
                pt += p
                ct += c
            total[kind] += 1
            if majority(outs) == gold:  # REPEAT회 다수결이 정답이면 1문항 정답
                correct[kind] += 1
            else:  # 오답 문항은 3회 답을 모두 출력 → 어느 라벨로 끌렸는지 확인
                print(f"[① {cond} 오답 · {kind}] {q} → {outs} (정답 {gold})")
        n = len(CLS_ITEMS) * REPEAT
        acc = (f"{correct['쉬움'] + correct['경계']}/{len(CLS_ITEMS)} "
               f"(쉬움 {correct['쉬움']}/{total['쉬움']} · 경계 {correct['경계']}/{total['경계']})")
        rows.append({"exp": "① 예시 · 규칙", "cond": cond, "acc": acc,
                     "pt": round(pt / n), "ct": round(ct / n), "note": ""})
    return rows


# ---------- 실험 ② ----------
def sum_messages(doc: str, with_spec: bool) -> list[dict]:
    if not with_spec:  # A: 역할 없음 · 명세 없음(분량만 '3줄'로 같게 줌), 채점은 같은 SPEC
        return [{"role": "user", "content": f"다음 글을 3줄로 요약해줘.\n\n{doc}"}]
    # TODO-BEGIN(3): B안 메시지: system에 역할(누가 · 누구에게) + SPEC 체크리스트, user에 경계를 표시한 글
    sys = ("너는 기술 문서 편집자다. 독자는 바쁜 엔지니어다.\n"
           f"<형식 체크리스트>\n{SPEC}\n</형식 체크리스트>\n출력 전에 체크리스트를 스스로 확인하라.")
    return [{"role": "system", "content": sys}, {"role": "user", "content": f"<글>\n{doc}\n</글>"}]
    # TODO-END


def exp_pattern(client: OpenAI) -> list[dict]:
    rows = []
    for with_spec, cond in ((False, "역할 · 명세 없음"), (True, "역할 + 명세 체크리스트")):
        ok_first, ok_final, retries, pt, ct, calls = 0, 0, 0, 0, 0, 0
        for doc in SUM_DOCS:
            for r in range(REPEAT):
                msgs = sum_messages(doc, with_spec)
                t, p, c = chat(client, msgs, SEED + r)
                pt += p
                ct += c
                calls += 1
                ok = format_ok(t)
                if ok:  # 첫 응답에서 형식 준수
                    ok_first += 1
                # TODO-BEGIN(4): 형식 위반이면 최대 MAX_RETRY회 재시도: 직전 답 + 교정 지시를 대화 뒤에 붙여 다시 호출
                tries = 0
                while not ok and tries < MAX_RETRY:
                    tries += 1
                    fix = msgs + [{"role": "assistant", "content": t},
                                  {"role": "user", "content": f"형식 위반. 다시: {SPEC}"}]
                    t, p, c = chat(client, fix, SEED + 100 + tries)
                    pt += p
                    ct += c
                    calls += 1
                    ok = format_ok(t)
                # TODO-END
                retries += tries
                if ok:  # 재시도까지 포함해 형식 준수
                    ok_final += 1
        n = len(SUM_DOCS) * REPEAT
        rows.append({"exp": "② 패턴 A/B", "cond": cond, "acc": f"형식 {ok_first}/{n} (재시도 후 {ok_final}/{n})",
                     "pt": round(pt / calls), "ct": round(ct / calls), "note": f"재시도 {retries}회"})
    return rows


# ---------- 실험 ③ ----------
def cot_messages(q: str, cot: bool) -> list[dict]:
    # TODO-BEGIN(5): CoT 유무 지시: cot면 단계적으로 생각한 뒤 마지막 줄에 '답: <숫자>', 아니면 '답: <숫자>' 한 줄만
    if cot:
        inst = "단계적으로 생각한 뒤 마지막 줄에 '답: <숫자>'로 답하라."
    else:
        inst = "풀이 없이 '답: <숫자>' 한 줄만 출력하라."
    return [{"role": "system", "content": inst}, {"role": "user", "content": q}]
    # TODO-END


def exp_cot(client: OpenAI) -> list[dict]:
    rows = []
    for cot in (False, True):
        correct, pt, ct = 0, 0, 0
        for q, gold in REASON_ITEMS:
            outs = []
            for r in range(REPEAT):
                t, p, c = chat(client, cot_messages(q, cot), SEED + r)
                outs.append(last_number(t))
                pt += p
                ct += c
            if majority(outs) == gold:  # REPEAT회 다수결이 정답이면 1문항 정답
                correct += 1
        n = len(REASON_ITEMS) * REPEAT
        rows.append({"exp": "③ CoT 유무", "cond": "단계적 사고 후 답" if cot else "답만",
                     "acc": f"{correct}/{len(REASON_ITEMS)}", "pt": round(pt / n), "ct": round(ct / n),
                     "note": ""})
    if rows[0]["ct"]:
        rows[1]["note"] = f"completion_tokens ×{rows[1]['ct'] / rows[0]['ct']:.1f}"
    return rows


def to_markdown(rows: list[dict]) -> str:
    out = ["# ex01b 프롬프트 설계 3실험", "",
           f"공통: temperature {TEMPERATURE} · seed {SEED} · 문항당 {REPEAT}회 다수결 · thinking off · "
           "토큰은 호출 1회 평균", "",
           "| 실험 | 조건 | 정확도 | prompt_tokens | completion_tokens | 비고 |",
           "|---|---|---|---|---|---|"]
    for r in rows:  # 측정 행마다 표 한 줄
        out.append(f"| {r['exp']} | {r['cond']} | {r['acc']} | {r['pt']} | {r['ct']} | {r['note']} |")
    out += ["", "읽는 법: 정확도 열만 보지 말고 prompt_tokens(few-shot 비용) · completion_tokens(CoT 비용)와 함께 볼 것.",
            "① 쉬움 = 라벨 이름만으로 판별 · 경계 = 사내 분류 규칙(HOUSE_RULES)이 필요한 문항.",
            "문항 수가 16·5개뿐이라 1문항 차이는 잡음 범위 — 우열을 단정하지 않음."]
    return "\n".join(out) + "\n"


@contextlib.contextmanager
def llama_server_ctx():
    # 재사용은 /health 본문이 llama-server 응답일 때만(nginx 등 HTML 200은 제외)
    if ax.is_llama_server(PORT):
        print(f"[OK] :{PORT} 서버 재사용")
        yield f"http://127.0.0.1:{PORT}"
        return
    print(f"[안내] :{PORT}에 llama-server 없음 → 실습 1과 같은 설정으로 기동(포트가 겹치면 빈 포트로 이동)")
    with ax.llama_server(ax.model_path(MODEL_KEY), port=PORT, ctx=8192,
                         log_name="ex01b_prompt.log") as srv:
        yield srv["base_url"]


# ---------- wrapper 이름표 ----------
# 실제 동작: setup_ 준비 · run_ 실행 · save_ 저장
# 디버깅·로그·시각화: debug_ 검증 · log_ 화면 출력 · viz_ 그래프
def main() -> None:
    args = setup_args()
    if args.dry_run:
        log_prompt_examples() #TODO(2,3,5,6)
        debug_check_dry_run() #TODO(1,6)
        return
    setup_dirs()
    rows = run_experiments() #TODO(1,2,3,4,5,6)
    md = run_build_markdown(rows)
    save_results(md)
    log_report(md)
    debug_check_results(rows)


def setup_args() -> argparse.Namespace:
    """실행 인자 읽기"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="서버 호출 없이 프롬프트 예시만 출력")
    args = ap.parse_args()
    return args


def log_prompt_examples() -> None:
    """실험 ① · ② · ③ 프롬프트 예시 출력"""
    print(cls_messages(CLS_ITEMS[0][0], 4, rules=True)) #TODO(2,6)
    print(sum_messages(SUM_DOCS[0], True)) #TODO(3)
    print(cot_messages(REASON_ITEMS[0][0], True)) #TODO(5)


def debug_check_dry_run() -> None:
    """format_ok · last_number 확인 → [DRY-RUN OK] · 문항 수 출력"""
    assert format_ok("- 가\n- 나\n- 다") and not format_ok("요약입니다") #TODO(1)
    assert last_number("따라서 답: 4,800원") == "4800"
    ruled = cls_system(True) #TODO(6)
    assert ruled.startswith(cls_system(False)), "TODO(6): 결과는 기본 지시(rules=False 결과)로 시작"
    tag = re.search(r"<([^<>/]+)>(.*)</\1>", ruled, re.S)  # 여는 태그와 같은 이름의 닫는 태그 (이름은 자유)
    assert tag and all(r in tag.group(2) for r in HOUSE_RULES), "TODO(6): 규칙 4개 모두 여는 · 닫는 태그 안에"
    print(f"[DRY-RUN OK] 분류 {len(CLS_ITEMS)} · 요약 {len(SUM_DOCS)} · 추론 {len(REASON_ITEMS)}문항")


def setup_dirs() -> None:
    """results · logs · work 폴더 준비"""
    ax.ensure_dirs()


def run_experiments() -> list:
    """서버 확보 → 실험 ① 예시 수 · ② 패턴 A/B · ③ CoT 유무 → 측정 행"""
    with llama_server_ctx() as base:
        client = OpenAI(base_url=f"{base}/v1", api_key="none")
        rows = exp_shots(client) + exp_pattern(client) + exp_cot(client) #TODO(1,2,3,4,5)
    return rows


def run_build_markdown(rows) -> str:
    """측정 행 → 마크다운 표"""
    md = to_markdown(rows)
    return md


def save_results(md) -> None:
    """마크다운 표 md 저장"""
    (ax.RESULTS / "ex01b_prompt.md").write_text(md, encoding="utf-8")


def log_report(md) -> None:
    """마크다운 표 출력"""
    print(md)


def debug_check_results(rows) -> None:
    """측정표 8행 · 예시 · 규칙을 더하면 prompt_tokens 증가 확인 → [PASS] 출력"""
    assert len(rows) == len(SHOT_CONDS) + 2 + 2, "측정표는 4 + 2 + 2 = 8행"
    pt = {}
    for (k, rules), r in zip(SHOT_CONDS, rows):  # 실험 ① 4행의 prompt_tokens
        pt[(k, rules)] = r["pt"]
    for rules in (False, True):  # 같은 규칙 조건에서 예시를 늘리면 증가
        assert pt[(0, rules)] < pt[(8, rules)], "예시가 늘면 prompt_tokens도 늘어야 함(구성상 단조)"
    for k in (0, 8):  # 같은 예시 수에서 규칙을 넣으면 증가
        assert pt[(k, False)] < pt[(k, True)], "규칙을 넣으면 prompt_tokens도 늘어야 함(구성상 단조)"
    print("[PASS] ex01b 통과 → results/ex01b_prompt.md")


if __name__ == "__main__":
    main()
