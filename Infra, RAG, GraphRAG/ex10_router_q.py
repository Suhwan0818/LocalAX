"""ex10 질문 유형별 검색 라우팅 (M8 실습 3)

학습 목표
- 라우터 2종이 질문을 single, multi_hop, global로 분류해 각각 vector, local, global 경로로 보냄
  - 규칙 라우터: 키워드와 패턴 규칙(LLM 호출 없음)
  - LLM 라우터: 생성 LLM이 질문을 세 유형 가운데 하나로 분류(질문마다 호출 1회 추가)
- 평가
  - 라우팅 정확도: 골든셋의 유형(type)과 같은 비율
  - 정책별 정답률과 질문당 시간: ex09가 구한 경로별 답을 다시 씀(같은 답 → 라우팅 효과만 분리)
  - 비교 기준: 항상 vector, 항상 local, 항상 global, 항상 mix, oracle(정답 유형으로 라우팅)
- 규칙은 골든셋을 보고 만들었으므로 문구를 바꾼 보류 18문항으로 다시 확인

TODO (q에서 비우는 함수 2개, 관계어 연쇄 찾기, LLM 라우터, 비교 기준, 저장은 제공)
- TODO(1) rule_router: 나열 키워드 → global, 관계어 연쇄 → multi_hop, 나머지 → single
- TODO(2) policy: 질문마다 고른 경로의 정답 여부와 질문당 시간으로 정책의 정답률, 시간 계산

- 기호
  라우터: 질문을 보고 검색 경로를 고르는 부품
  single, multi_hop, global: 단일 홉, 다중 홉, 전역 요약 질문
  vector, local, global, mix: 벡터 검색, 로컬 검색, 글로벌 검색, 혼합 검색 경로
  oracle: 정답 유형을 알고 보내는 가상의 라우터
  정책: 질문마다 경로를 고르는 방법(라우터 또는 항상 한 경로)
  보류 문항(held-out): 규칙을 만들 때 보지 않은 질문
  혼동: '정답 유형→예측 유형' 칸마다 개수
  sec_per_q: 질문당 걸린 시간(초, 라우터 시간 포함)
  ms: 밀리초(1/1000초)
실행: pyc ex10_router_q.py   (먼저 ex09 실행 → results/ex09_multihop.json, 1분 이내)
산출: results/ex10_router.json
"""

import os
import time

import axlab_common as ax
import rag_common as rag

ROUTE = {"single": "vector", "multi_hop": "local", "global": "global"}   # 유형 → 경로
GLOBAL_WORDS = ["모두", "나열", "꼽", "몇 개", "전부", "전체"]   # 나열, 집계를 묻는 말
RELATION_WORDS = ["책임자", "제품", "팀", "공급사"]             # 관계어
JOSA_AFTER = ["가", "의", "이"]                                 # 관계어 뒤의 조사
CHAIN_WORDS = ["소속된", "핵심", "팀장", "본사", "이끄는", "어느"]   # 연쇄를 잇는 말

HELDOUT = [
    {"q": "제어팀 팀장 이름은?", "type": "single"},
    {"q": "니덴정밀 본사 국가는?", "type": "single"},
    {"q": "코메트 프로젝트 예산이 얼마야?", "type": "single"},
    {"q": "HB-Cloud는 무슨 부품을 쓰지?", "type": "single"},
    {"q": "오로라를 맡은 사람은 어느 팀 소속이고 그 팀은 어디 있어?", "type": "multi_hop"},
    {"q": "그린물류가 쓰는 로봇의 배터리는 어느 나라 회사가 만들어?", "type": "multi_hop"},
    {"q": "펄서 리더의 상사는 누구?", "type": "multi_hop"},
    {"q": "대성자동차 장비의 감속기 공급처는?", "type": "multi_hop"},
    {"q": "판교 사무소 팀들이 맡은 분야를 정리해줘", "type": "global"},
    {"q": "카이스트와 하는 과제 목록은?", "type": "global"},
    {"q": "2026년에 시작한 프로젝트를 전부 알려줘", "type": "global"},
    {"q": "해외 공급사들은 각각 어느 나라에 있어?", "type": "global"},
    {"q": "음성팀 팀장 이름은?", "type": "single"},
    {"q": "타이탄 프로젝트 예산이 얼마야?", "type": "single"},
    {"q": "제미니를 맡은 사람은 어느 팀 소속이고 그 팀은 어디 있어?", "type": "multi_hop"},
    {"q": "새한항만이 쓰는 장비의 실린더는 어느 나라 회사가 만들어?", "type": "multi_hop"},
    {"q": "대전에 있는 팀들의 연구 분야를 요약해줘", "type": "global"},
    {"q": "2025년에 시작한 과제 목록은?", "type": "global"},
]

LLM_SYSTEM = ("질문을 세 유형 중 하나로 분류하라. single: 문서 한 건으로 답하는 사실 질문. "
              "multi_hop: 여러 엔티티를 차례로 이어야 답하는 질문(예: A의 책임자가 속한 팀의 위치). "
              "global: 코퍼스 전체를 모아 나열, 집계해야 하는 질문. "
              'JSON만: {"type": "single|multi_hop|global"}')


def korean_run(text, start):
    """start 자리부터 한글 음절이나 띄어쓰기가 이어지는 부분을 잘라 냄.

    입력: text: 글, start: 시작 자리
    반환: 문자열(한글, 띄어쓰기가 아닌 글자를 만나면 거기서 끝)
    """
    end = start
    while end < len(text):
        letter = text[end]
        is_korean = letter >= "가" and letter <= "힣"   # 한글 음절 범위
        if not is_korean and letter != " ":
            break
        end = end + 1
    return text[start:end]


def has_chain(question):
    """관계어 연쇄가 있는지 확인: '관계어 + 조사 + 띄어쓰기' 뒤 한글 구간에 연쇄를 잇는 말이 있음.

    입력: question: 질문
    반환: True, False
    - 예: '아틀라스 프로젝트 책임자가 소속된 팀은 …' → '책임자가 ' 뒤에 '소속된'
    - 관계어 뒤에 또 관계를 묻는 표현 = 엔티티를 2번 이상 건너야 함
    """
    for word in RELATION_WORDS:
        for josa in JOSA_AFTER:
            marker = word + josa + " "
            position = question.find(marker)
            while position != -1:                       # 같은 표지가 여러 번 나와도 모두 봄
                after = korean_run(question, position + len(marker))
                for chain in CHAIN_WORDS:
                    if chain in after:
                        return True
                position = question.find(marker, position + 1)
    return False


def rule_router(question):
    """규칙 라우터: 질문 유형을 키워드와 패턴으로 정함.

    입력: question: 질문
    반환: "global", "multi_hop", "single" 가운데 하나
    """
    # TODO(1): 나열 키워드 → global, 관계어 연쇄 → multi_hop, 나머지 → single
    #   힌트: GLOBAL_WORDS = 나열, 집계를 묻는 말 리스트 (예: "모두", "나열")
    #         has_chain(question) = 관계어 연쇄가 있으면 True
    #   힌트: ① 루프 틀: for word in GLOBAL_WORDS:
    #         ② 루프 안: word가 question 안에 있으면(in) "global"을 return
    #         ③ 루프가 끝난 뒤 has_chain(question)이 True이면 "multi_hop"을 return
    #         ④ 나머지는 "single"을 return
    #   힌트: 나열 키워드를 먼저 검사 → 두 조건에 모두 맞는 질문은 global
    #   힌트: 확인
    #         "아틀라스 프로젝트 책임자가 소속된 팀은 어느 도시에 있나?" → "multi_hop"
    #         "품질팀은 어디에 있나?" → "single"
    for word in GLOBAL_WORDS:   # 나열 키워드를 먼저 검사
        if word in question:
            return "global"
    if has_chain(question):
        return "multi_hop"
    return "single"


def policy(name, types, router_sec, rows, cost):
    """정책 하나의 정답률과 질문당 시간을 계산.

    입력
      name: 정책 이름
      types: 질문마다 고른 유형 리스트(rows와 같은 순서)
      router_sec: 질문당 라우터 시간(초)
      rows: ex09의 행 리스트(경로별 정답 여부 "vector_ok" 등이 있음)
      cost: ex09의 경로별 비용(경로 → {"sec_per_q"})
    반환: 표의 행 dict {"policy", "accuracy", "single", "multi_hop", "global", "sec_per_q"}
    """
    # TODO(2): 고른 경로의 정답 여부와 질문당 시간으로 정책의 정답률, 시간 계산
    #   힌트: types[i] = 질문 i에 고른 유형 (예: "multi_hop")
    #         ROUTE[유형] = 그 유형을 보낼 경로 (예: "multi_hop" → "local")
    #         rows[i]["local_ok"] = 질문 i를 local 경로로 풀었을 때 맞았는지 (vector_ok, global_ok도 같은 꼴)
    #         cost["local"]["sec_per_q"] = local 경로의 질문당 시간(초)
    #   힌트: ① ok를 빈 리스트로, seconds를 0.0으로 둠
    #         ② 루프 틀: for i in range(len(rows)):
    #         ③ 루프 안: route에 ROUTE[types[i]]를 넣음                  ← 유형 → 경로
    #                    ok에 rows[i][route + "_ok"]를 append           ← 고른 경로의 답이 맞았나
    #                    seconds에 cost[route]["sec_per_q"]를 더함
    #         ④ correct를 0으로 두고, ok의 값마다 True이면 1을 더함
    #         ⑤ row에 {"policy": name, "accuracy": round(correct / len(ok), 3)}을 넣음
    #         ⑥ by_type에 accuracy_by_type(ok, rows)의 결과를 넣음        ← 유형 → 정답률 dict
    #            루프 for question_type in by_type: 안에서
    #            row[question_type]에 by_type[question_type]을 넣음
    #         ⑦ row["sec_per_q"]에 round(seconds / len(rows) + router_sec, 2)를 넣음
    #            ← 경로 시간 평균 + 라우터 시간
    #         ⑧ row를 return
    #   힌트: 실행하면 oracle(정답 유형)의 정답률이 항상 vector보다 높거나 같음
    ok = []
    seconds = 0.0
    for i in range(len(rows)):
        route = ROUTE[types[i]]   # 유형 → 경로
        ok.append(rows[i][route + "_ok"])
        seconds = seconds + cost[route]["sec_per_q"]

    correct = 0
    for value in ok:
        if value:
            correct = correct + 1

    row = {"policy": name, "accuracy": round(correct / len(ok), 3)}
    by_type = accuracy_by_type(ok, rows)
    for question_type in by_type:
        row[question_type] = by_type[question_type]
    row["sec_per_q"] = round(seconds / len(rows) + router_sec, 2)   # 경로 평균 시간 + 라우터 시간
    return row


def accuracy_by_type(ok, rows):
    """유형별 정답률 = 그 유형에서 맞힌 수 ÷ 그 유형 문항 수.

    입력: ok: 질문마다 정답 여부 리스트, rows: 행 리스트(유형이 있음)
    반환: dict 유형 → 정답률
    """
    result = {}
    for question_type in ROUTE:
        total = 0
        correct = 0
        for i in range(len(rows)):
            if rows[i]["type"] == question_type:
                total = total + 1
                if ok[i]:
                    correct = correct + 1
        result[question_type] = round(correct / total, 3)
    return result


def llm_route(llm, questions, stage):
    """LLM 라우터: 질문마다 유형을 JSON으로 받음(읽지 못하거나 모르는 유형이면 single).

    입력: llm, questions: 질문 리스트, stage: 장부에 적을 단계 이름
    반환: 유형 리스트
    """
    batch = []
    for question in questions:
        batch.append([{"role": "system", "content": LLM_SYSTEM},
                      {"role": "user", "content": question}])
    outputs = rag.llm_chat(llm, batch, 20, stage)
    predicted = []
    for output in outputs:
        parsed = rag.parse_json(output)
        guess = "single"
        # parsed.get("type"): "type" 키가 있으면 그 값, 없으면 None
        if parsed is not None and parsed.get("type") in ROUTE:
            guess = parsed["type"]
        predicted.append(guess)
    return predicted


def hit_rate(predicted, gold):
    """예측 유형이 정답 유형과 같은 비율.

    입력: predicted, gold: 유형 리스트(같은 길이)
    반환: 0~1 실수
    """
    hit = 0
    for i in range(len(gold)):
        if predicted[i] == gold[i]:
            hit = hit + 1
    return hit / len(gold)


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
    """ex09 결과 읽기 → 라우터 2종 → 정책 표 → 출력 → 저장 → 검증.

    입력: 없음
    반환: 없음
    """
    ex09 = setup_ex09()
    rows = ex09["rows"]
    routed = run_routers(rows)                   # TODO(1)
    table = run_policies(routed, rows, ex09["cost"])   # TODO(2)
    report = run_report(routed, rows, table)
    log_report(report)
    ax.save_json(report, ax.result_path("ex10_router.json"))
    debug_check(report)


def setup_ex09():
    """results/ex09_multihop.json을 읽음(없으면 안내하고 멈춤).

    입력: 없음
    반환: ex09 결과 dict
    """
    path = ax.result_path("ex09_multihop.json")
    if not os.path.exists(path):
        print("results/ex09_multihop.json 없음 → 먼저 pyc ex09_multihop_compare_q.py 실행")
        raise SystemExit(1)   # 프로그램을 여기서 끝냄(종료 코드 1 = 실패)
    return ax.load_json(path)


def run_routers(rows):
    """골든셋과 보류 문항을 규칙 라우터, LLM 라우터로 분류.

    입력: rows: ex09의 행 리스트
    반환: dict {"rule", "llm", "rule_ms", "llm_sec", "heldout_rule", "heldout_llm", "ledger"}
    """
    questions = []
    for row in rows:
        questions.append(row["q"])
    start = time.perf_counter()
    rule = []
    for question in questions:
        rule.append(rule_router(question))   # TODO(1)
    rule_ms = (time.perf_counter() - start) * 1000 / len(rows)
    heldout_questions = []
    heldout_rule = []
    for item in HELDOUT:
        heldout_questions.append(item["q"])
        heldout_rule.append(rule_router(item["q"]))   # TODO(1)
    llm = rag.start_llm("ex10_llm.log")
    start = time.time()
    llm_pred = llm_route(llm, questions, "router")
    llm_sec = (time.time() - start) / len(rows)
    heldout_llm = llm_route(llm, heldout_questions, "router_heldout")
    rag.stop_llm(llm)
    return {"rule": rule, "llm": llm_pred, "rule_ms": rule_ms, "llm_sec": llm_sec,
            "heldout_rule": heldout_rule, "heldout_llm": heldout_llm, "ledger": llm["ledger"]}


def run_policies(routed, rows, cost):
    """라우터 정책 3개와 항상 한 경로 정책 4개의 표를 만듦.

    입력: routed: run_routers의 결과, rows, cost: ex09의 행과 비용
    반환: 행 dict의 리스트
    """
    oracle = []
    for row in rows:                       # oracle = 정답 유형으로 라우팅
        oracle.append(row["type"])
    table = [policy("rule 라우터", routed["rule"], routed["rule_ms"] / 1000, rows, cost),
             policy("LLM 라우터", routed["llm"], routed["llm_sec"], rows, cost),
             policy("oracle(정답 유형)", oracle, 0.0, rows, cost)]
    table[0]["calls_per_q"] = route_calls(routed["rule"], cost, 0)
    table[1]["calls_per_q"] = route_calls(routed["llm"], cost, 1)   # LLM 라우터는 분류 호출 1회 추가
    table[2]["calls_per_q"] = route_calls(oracle, cost, 0)
    for method in ["vector", "local", "global", "mix"]:
        ok = []
        for row in rows:
            ok.append(row[method + "_ok"])
        correct = 0
        for value in ok:
            if value:
                correct = correct + 1
        line = {"policy": "항상 " + method, "accuracy": round(correct / len(ok), 3)}
        by_type = accuracy_by_type(ok, rows)
        for question_type in by_type:
            line[question_type] = by_type[question_type]
        line["sec_per_q"] = round(cost[method]["sec_per_q"], 2)
        line["calls_per_q"] = round(cost[method]["calls_per_q"], 2)
        table.append(line)
    return table


def route_calls(types, cost, extra):
    """정책의 질문당 LLM 호출 수 = 고른 경로의 호출 수 평균 + 라우터 호출 수.

    입력: types: 질문마다 고른 유형 리스트, cost: ex09의 경로별 비용, extra: 질문당 라우터 호출 수
    반환: 질문당 호출 수(소수 둘째 자리)
    """
    total = 0.0
    for question_type in types:
        total = total + cost[ROUTE[question_type]]["calls_per_q"]
    return round(total / len(types) + extra, 2)


def confusion(predicted, rows):
    """혼동 표: '정답 유형→예측 유형' 칸마다 개수.

    입력: predicted: 예측 유형 리스트, rows: 행 리스트
    반환: dict 칸 이름 → 개수
    """
    cells = {}
    for i in range(len(rows)):
        cell = rows[i]["type"] + "→" + predicted[i]
        if cell not in cells:
            cells[cell] = 0
        cells[cell] = cells[cell] + 1
    return cells


def run_report(routed, rows, table):
    """라우팅 정확도, 보류 문항 정확도, 혼동, 정책 표를 한 dict로 모음.

    입력: routed, rows, table
    반환: 결과 dict
    """
    gold = []
    for row in rows:
        gold.append(row["type"])
    heldout_gold = []
    heldout_rows = []
    for i in range(len(HELDOUT)):
        heldout_gold.append(HELDOUT[i]["type"])
        heldout_rows.append({"q": HELDOUT[i]["q"], "gold": HELDOUT[i]["type"],
                             "rule": routed["heldout_rule"][i], "llm": routed["heldout_llm"][i]})
    return {"routing_accuracy": {"rule": hit_rate(routed["rule"], gold),
                                 "llm": hit_rate(routed["llm"], gold)},
            "heldout_accuracy": {"rule": hit_rate(routed["heldout_rule"], heldout_gold),
                                 "llm": hit_rate(routed["heldout_llm"], heldout_gold)},
            "heldout": heldout_rows,
            "confusion": {"rule": confusion(routed["rule"], rows),
                          "llm": confusion(routed["llm"], rows)},
            "policies": table, "rule_pred": routed["rule"], "llm_pred": routed["llm"],
            "router_ms_rule": routed["rule_ms"], "router_sec_llm": routed["llm_sec"],
            "ledger": routed["ledger"]}


def log_report(report):
    """라우팅 정확도, 혼동, 정책 표를 출력.

    입력: report: run_report의 결과
    반환: 없음
    """
    accuracy = report["routing_accuracy"]
    heldout = report["heldout_accuracy"]
    print(f"라우팅 정확도: rule {accuracy['rule']:.3f}, llm {accuracy['llm']:.3f}"   # 소수 셋째 자리
          f" (LLM 라우터 {report['router_sec_llm']:.3f} s/q)")
    print(f"보류 18문항 라우팅 정확도: rule {heldout['rule']:.3f}, llm {heldout['llm']:.3f}")
    print("혼동:", report["confusion"])
    print(ax.table_text(report["policies"],
                        ["policy", "accuracy", "single", "multi_hop", "global", "sec_per_q",
                         "calls_per_q"]))


def debug_check(report):
    """규칙 라우터와 정책 표를 확인 → [PASS].

    입력: report: run_report의 결과
    반환: 없음
    """
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert rule_router("해외 공급사를 모두 나열하라") == "global", "rule_router: 나열 → global"
    question = "아틀라스 프로젝트 책임자가 소속된 팀은 어느 도시에 있나?"
    assert rule_router(question) == "multi_hop", "rule_router: 관계어 연쇄 → multi_hop"
    assert rule_router("품질팀은 어디에 있나?") == "single", "rule_router: 나머지 → single"
    assert report["routing_accuracy"]["rule"] >= 0.9, "골든셋 규칙 라우팅 정확도 0.9 이상"
    policies = {}
    for row in report["policies"]:
        policies[row["policy"]] = row
    oracle = policies["oracle(정답 유형)"]
    assert oracle["accuracy"] >= policies["항상 vector"]["accuracy"], "oracle ≥ 항상 vector"
    assert oracle["sec_per_q"] < policies["항상 global"]["sec_per_q"], "oracle이 항상 global보다 빠름"
    print("[PASS] ex10")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
