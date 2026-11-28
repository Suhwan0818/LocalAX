"""ex08 에이전트 트레이싱: Langfuse Cloud로 궤적 기록, 지연 분해, 실패 패턴 집계 (M11 실습 1, 완성 코드)

학습 목표
- 에이전트 1회 실행을 Langfuse 트레이스(agent 아래 generation, tool observation)로 Langfuse Cloud에 보냄
- Langfuse 화면에서 과업마다 단계 순서, 단계별 걸린 시간, 토큰 수, 실패 패턴 점수를 봄
- 걸린 시간을 LLM 호출과 도구 실행으로 나눠 더하고 LLM 비중을 구함 (지연 분해)
- 과업마다 붙은 실패 패턴을 세어 '왜 실패했나'를 숫자로 답함
- 결과표의 한 행과 Langfuse 트레이스를 trace_id로 이어 봄

TODO 없음 (q와 sol이 같은 파일): Langfuse 화면을 읽는 데 시간을 씀
- 먼저 README_LINUX.md 5절 'Langfuse Cloud 준비'대로 week6/.env에 키 세 줄을 적음
  LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL
- Langfuse로 보내는 것
  - 과업 1회 = 트레이스 1개 (이름 'ex08 T01' 꼴), 한 번 돌린 과업 20건 = 세션 1개
  - 트레이스 안: run_agent(agent) 아래 chat(generation, LLM 호출 한 번)과 도구 이름(tool)
  - 트레이스마다 점수 pass(1/0), traj_ok(1/0), failure(실패 패턴 이름)
  - 메시지, 도구 결과, 답은 앞 200자만 보냄 (harness_common.LF_TEXT_MAX)

- 기호
  Langfuse Cloud: 트레이스를 받아 저장하고 웹 화면으로 보여 주는 관측 서비스
  trace: 실행 1회에 속한 기록 묶음 (과업 1회 = 트레이스 1개)
  trace_id: 트레이스를 가리키는 id (32자, 결과표의 한 행과 Langfuse 트레이스를 잇는 열쇠)
  observation: 트레이스 안의 단계 기록 하나 (OpenTelemetry의 span에 해당)
  agent, generation, tool: observation 종류 (에이전트 실행 전체, LLM 호출 한 번, 도구 실행 한 번)
  session: 트레이스 여러 개를 묶는 단위 (이 실습은 한 번 돌린 과업 20건)
  score: 트레이스에 붙이는 평가 값 (pass, traj_ok, failure)
  level: observation 상태 (DEFAULT, WARNING = 스텝 한도로 끝남, ERROR = 오류나 차단)
  span: 코드 안의 단계 기록 하나 (harness_common의 tracer, Langfuse observation과 1:1)
  dur_ms: span이 걸린 시간(밀리초)
  ms: 밀리초(1/1000초)
  LLM 비중: 걸린 시간 가운데 LLM 호출이 차지하는 몫 (0~1)
  과업(task): 평가 문항 하나 (data/tasks_m11.json, T01~T20)
  실패 패턴: OK, FORMAT_ERROR, SIDE_EFFECT_VIOLATION, LOOP_REPEAT, MAX_STEPS,
             TOOL_ERROR_UNRECOVERED, SKIPPED_TOOL, NO_TOOL_HALLUCINATION, WRONG_ANSWER,
             TRAJECTORY_ONLY (우선순위 순으로 처음 걸리는 것 하나)
  seed: 난수의 출발값 (기본 7, 과업마다 같은 seed로 1번씩)
  temperature: 답의 무작위 정도 (이 실습은 0.7)
실행: pyc ex08_tracing_q.py --check     (GPU 없이 Langfuse 키와 연결 확인, 시험 트레이스 1개)
      pyc ex08_tracing_q.py             (LLM 서버를 켬, 과업 20건을 seed 7로 1번씩, 약 1분)
      pyc ex08_tracing_q.py --seed 8    (같은 실행을 seed 8로)
산출: results/ex08_runs_seed7.csv(마지막 열 trace_id), results/ex08_failures_seed7.json
      (seed 8이면 _seed8), Langfuse Cloud의 트레이스 20개와 세션 1개
"""

import argparse
import os
import time

from dotenv import load_dotenv

import axlab_common as ax
import harness_common as harness
import serving_utils

SEED = 7                        # 기본 seed (--seed로 바꿈), 과업마다 같은 seed로 1번씩 실행
HERE = os.path.dirname(os.path.abspath(__file__))       # 이 파일이 있는 폴더(week6)
ENV_FILE = os.path.join(HERE, ".env")                   # Langfuse 키를 적는 파일
KEY_NAMES = ["LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL"]
SETUP_HINT = "README_LINUX.md 5절 'Langfuse Cloud 준비'대로 week6/.env 작성"


def latency_breakdown(spans):
    """span 목록에서 종류(llm, tool)별 걸린 시간의 합을 구함.

    입력: spans: span 행 dict의 리스트 (kind와 dur_ms가 있음, harness.trace_rows의 반환값)
    반환: dict 종류 → dur_ms 합 (예: {"llm": 2760.0, "tool": 3.0})
    - agent span은 뺌: agent span의 시간은 그 아래 llm, tool span의 시간과 겹치기 때문
    - Langfuse 화면의 observation별 latency를 종류별로 더한 값과 같은 뜻
    """
    total = {}                                  # 종류 → 시간 합
    for span in spans:
        kind = span["kind"]
        if kind != "llm" and kind != "tool":    # agent span은 자식과 겹치므로 건너뜀
            continue
        if kind not in total:                   # 처음 나온 종류는 0에서 시작
            total[kind] = 0.0
        total[kind] = total[kind] + span["dur_ms"]
    for kind in total:                          # 실수 덧셈의 자투리를 없애려고 소수 첫째 자리로
        total[kind] = round(total[kind], 1)
    return total


def llm_share(latency):
    """LLM 비중 = LLM 시간 합 ÷ (LLM 시간 합 + 도구 시간 합).

    입력: latency: latency_breakdown의 반환값 (종류 → 시간 합)
    반환: 0~1 실수(소수 넷째 자리까지), 시간 합이 0이면 None
    """
    llm_time = latency.get("llm", 0.0)          # LLM span이 없으면 0
    tool_time = latency.get("tool", 0.0)        # 도구를 부르지 않았으면 0
    total = llm_time + tool_time
    if total == 0:                              # 0으로 나눌 수 없음
        return None
    return round(llm_time / total, 4)


def count_failures(rows):
    """결과표에서 실패 패턴별 건수와 패턴별 과업 목록을 만듦.

    입력: rows: 결과표(행 dict의 리스트, 행마다 failure와 task_id가 있음)
    반환: dict {"counts": 패턴 → 건수, "tasks": 패턴 → 과업 id 리스트}
    """
    counts = {}
    tasks = {}
    for row in rows:
        pattern = row["failure"]
        if pattern not in counts:               # 처음 나온 패턴은 0건, 빈 목록에서 시작
            counts[pattern] = 0
            tasks[pattern] = []
        counts[pattern] = counts[pattern] + 1
        tasks[pattern].append(row["task_id"])
    return {"counts": counts, "tasks": tasks}


# ---------- wrapper 이름표 ----------
# 실제 동작
#   setup_: 준비
#   run_: 실행
#   save_: 저장
# 디버깅, 로그
#   debug_: 검증
#   log_: 화면 출력
def main():
    """Langfuse 연결 → 서버 켜기 → 과업 전체 실행(Langfuse로 전송) → 지연 분해, 실패 집계 → 저장 → 검증.

    입력: 없음
    반환: 없음
    """
    args = setup_args()
    langfuse = setup_langfuse()
    if args.check:
        run_check(langfuse)
        return
    tasks = harness.load_tasks()
    session_id = f"ex08-seed{args.seed}-{time.strftime('%m%d-%H%M%S')}"
    server = serving_utils.start_llm_server("ex08_llm.log")
    setup_warmup(server["base_url"])
    result = run_tasks(server["base_url"], tasks, langfuse, args.seed, session_id)
    serving_utils.stop_server(server)
    langfuse.flush()                            # 모아 둔 기록을 Langfuse Cloud로 모두 보냄
    rows = result["rows"]
    spans = result["spans"]
    latency = latency_breakdown(spans)
    share = llm_share(latency)
    failures = count_failures(rows)
    summary = run_summary(rows, latency, share, failures, session_id)
    summary["trace_urls"] = run_trace_urls(langfuse, rows)
    log_summary(summary)
    save_results(rows, summary, args.seed)
    debug_check(rows, spans, summary, len(tasks))


def setup_args():
    """실행 인자 읽기: --check (GPU 없이 Langfuse 연결만), --seed (기본 7).

    입력: 없음
    반환: 실행 인자 (args.check, args.seed)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def setup_langfuse():
    """week6/.env에서 키를 읽어 Langfuse 클라이언트를 만들고 키가 맞는지 확인.

    입력: 없음
    반환: Langfuse 클라이언트
    - 키가 없거나 틀리면 안내를 출력하고 끝냄(종료 코드 1, LLM 서버는 켜지 않음)
    """
    load_dotenv(ENV_FILE)                       # .env의 값을 환경 변수로 읽음(이미 있는 값은 그대로)
    missing = []
    for name in KEY_NAMES:
        if os.environ.get(name, "").strip() == "":
            missing.append(name)
    if len(missing) > 0:
        print("Langfuse 키 없음:", ", ".join(missing))
        raise SystemExit(f"→ {SETUP_HINT}")
    from langfuse import Langfuse               # 키를 확인한 뒤에 불러옴
    langfuse = Langfuse()                       # 환경 변수의 키와 주소를 씀
    reason = "키가 맞지 않음"
    try:
        connected = langfuse.auth_check()       # 키와 주소로 Langfuse에 접속해 봄
    except Exception as error:                  # 주소가 틀리거나 인터넷이 막히면 오류가 남
        connected = False
        reason = type(error).__name__
    if not connected:
        print(f"Langfuse 접속 실패({reason}):", os.environ["LANGFUSE_BASE_URL"])
        raise SystemExit("→ 키 두 개와 주소(가입한 지역)가 Langfuse 화면의 값과 같은지 확인, "
                         + SETUP_HINT)
    print("Langfuse 연결:", os.environ["LANGFUSE_BASE_URL"])
    return langfuse


def run_check(langfuse):
    """GPU 없이 시험 트레이스 1개(agent 아래 tool 하나)를 보내고 주소를 출력.

    입력: langfuse: Langfuse 클라이언트
    반환: 없음
    """
    from langfuse import propagate_attributes
    tracer = harness.make_tracer(langfuse)
    with propagate_attributes(trace_name="ex08 연결 확인", tags=["ex08", "check"]):
        root = harness.start_span(tracer, "agent", "run_agent", {"input": "연결 확인"})
        tool = harness.start_span(tracer, "tool", "calculate", {"args": {"expression": "1 + 1"}})
        harness.end_span(tracer, tool, "ok", {"result": "2"})
        harness.end_span(tracer, root, "answer", {"answer": "2"})
    langfuse.flush()
    print("시험 트레이스:", langfuse.get_trace_url(trace_id=tracer["trace_id"]))
    print("  화면에 보이기까지 조금 걸릴 수 있음")
    print("[PASS] ex08 (check)")


def setup_warmup(base_url):
    """첫 호출의 준비 시간이 첫 과업의 지연에 섞이지 않게 짧게 한 번 물어 봄.

    입력: base_url: LLM 서버 주소
    반환: 없음
    """
    serving_utils.chat(base_url, [{"role": "user", "content": "hi"}], 4)


def run_tasks(base_url, tasks, langfuse, seed, session_id):
    """과업마다 한 번 실행해 Langfuse 트레이스로 보내고, 채점 결과를 점수로 붙임.

    입력
      base_url: LLM 서버 주소
      tasks: 과업 dict의 리스트
      langfuse: Langfuse 클라이언트
      seed: 과업마다 쓸 seed
      session_id: 이번 실행의 세션 id (트레이스 20개를 묶음)
    반환: dict
      rows: 결과표(행 dict의 리스트, 행마다 trace_id가 붙음)
      spans: 모든 과업의 span 행 리스트(지연 분해용, harness.trace_rows)
    """
    from langfuse import propagate_attributes
    rows = []
    spans = []
    for task in tasks:
        # 이 블록 안에서 만든 observation은 모두 같은 트레이스 이름, 세션, 태그, 메타데이터를 가짐
        with propagate_attributes(trace_name=f"ex08 {task['id']}", session_id=session_id,
                                  tags=["ex08", f"seed{seed}"],
                                  metadata={"task_id": task["id"], "seed": str(seed)}):
            one = harness.run_one(base_url, task, seed, langfuse=langfuse)
        row = one["row"]
        tracer = one["tracer"]
        row["trace_id"] = tracer["trace_id"]       # 결과표 한 행 ↔ Langfuse의 같은 trace_id
        setup_scores(langfuse, row)
        rows.append(row)
        spans.extend(harness.trace_rows(tracer, {"task_id": task["id"], "seed": seed}))
        print(f"{row['task_id']} pass={row['pass']} traj_ok={row['traj_ok']} "
              f"failure={row['failure']} tools={row['tools']}", flush=True)
    return {"rows": rows, "spans": spans}


def setup_scores(langfuse, row):
    """채점 결과를 트레이스의 점수로 붙임: pass, traj_ok(1 또는 0), failure(패턴 이름).

    입력: langfuse: Langfuse 클라이언트, row: 결과표의 한 행
    반환: 없음
    """
    trace_id = row["trace_id"]
    langfuse.create_score(trace_id=trace_id, name="pass", value=int(bool(row["pass"])),
                          data_type="BOOLEAN")
    langfuse.create_score(trace_id=trace_id, name="traj_ok", value=int(bool(row["traj_ok"])),
                          data_type="BOOLEAN")
    langfuse.create_score(trace_id=trace_id, name="failure", value=row["failure"],
                          data_type="CATEGORICAL")


def run_summary(rows, latency, share, failures, session_id):
    """결과를 한 dict로 모음.

    입력: rows, latency, share, failures: 앞 단계의 결과, session_id: 세션 id
    반환: 요약 dict
    """
    n_pass = 0
    n_llm_calls = 0                             # LLM 호출 수 = 시행마다 스텝 수의 합
    for row in rows:
        if row["pass"]:
            n_pass = n_pass + 1
        n_llm_calls = n_llm_calls + row["steps"]
    return {"n_tasks": len(rows), "pass": n_pass,
            "failure_counts": failures["counts"], "failure_tasks": failures["tasks"],
            "latency_ms": latency, "llm_share": share, "n_llm_calls": n_llm_calls,
            "session_id": session_id}


def run_trace_urls(langfuse, rows):
    """실패한 과업(failure가 OK가 아닌 것)의 Langfuse 트레이스 주소를 모음.

    입력: langfuse: Langfuse 클라이언트, rows: 결과표
    반환: dict 과업 id → 트레이스 주소 (주소를 못 만들면 빈 dict)
    """
    urls = {}
    for row in rows:
        if row["failure"] == "OK":
            continue
        try:
            urls[row["task_id"]] = langfuse.get_trace_url(trace_id=row["trace_id"])
        except Exception as error:              # 주소는 보기 편의용이라 실패해도 계속
            print("트레이스 주소를 만들지 못함:", type(error).__name__)
            return {}
    return urls


def log_summary(summary):
    """요약을 화면에 출력.

    입력: summary: run_summary의 결과(trace_urls 포함)
    반환: 없음
    """
    print("\n[요약]")
    for key in summary:
        print(f"  {key}: {summary[key]}")
    print("Langfuse 화면: Sessions에서 session_id를 열거나, 트레이스 목록을 태그 ex08로 거름")
    print("  화면에 보이기까지 조금 걸릴 수 있음")


def save_results(rows, summary, seed):
    """결과표(CSV, 마지막 열 trace_id)와 요약(JSON)을 seed별 이름으로 저장.

    입력: rows: 결과표, summary: 요약 dict, seed: 파일 이름에 붙일 seed
    반환: 없음
    """
    columns = []
    for name in harness.ROW_COLUMNS:            # 결과표 기본 열 뒤에 trace_id 열을 더함
        if name != "rep":                       # 이 실습은 반복이 없어 rep 열이 없음
            columns.append(name)
    columns.append("trace_id")
    runs_path = ax.result_path(f"ex08_runs_seed{seed}.csv")
    summary_path = ax.result_path(f"ex08_failures_seed{seed}.json")
    ax.save_csv(rows, columns, runs_path)
    ax.save_json(summary, summary_path)
    print("저장:", runs_path, summary_path)


def debug_check(rows, spans, summary, n_tasks):
    """결과표와 span의 꼴, 지표가 식과 맞는지 확인 → [PASS].

    입력: rows, spans, summary, n_tasks: 과업 수
    반환: 없음
    - temperature 0.7이라 성공 수는 실행마다 달라질 수 있음 → 값이 아니라 꼴과 식을 확인
    """
    assert len(rows) == n_tasks, "결과표 행 수 = 과업 수"
    trace_ids = []
    for row in rows:
        assert len(row["trace_id"]) == 32, "trace_id는 Langfuse 트레이스 id(32자)"
        assert row["trace_id"] not in trace_ids, "과업마다 트레이스가 따로 있어야 함"
        trace_ids.append(row["trace_id"])
    for span in spans:
        assert span["trace_id"] in trace_ids, "모든 span이 결과표의 트레이스에 속해야 함"
    n_llm_spans = 0
    for span in spans:
        if span["kind"] == "llm":
            n_llm_spans = n_llm_spans + 1
    assert n_llm_spans == summary["n_llm_calls"], "llm span 수 = 스텝 수의 합"
    total = 0
    for pattern in summary["failure_counts"]:   # 패턴별 건수를 모두 더하면 과업 수
        total = total + summary["failure_counts"][pattern]
    assert total == len(rows), "패턴별 건수의 합 = 과업 수"
    share = summary["llm_share"]
    assert share is not None, "LLM 비중은 0~1 (값이 있어야 함, None은 시간 합이 0일 때만 나옴)"
    assert share >= 0, "LLM 비중은 0~1 (0 이상이어야 함)"
    assert share <= 1, "LLM 비중은 0~1 (1 이하여야 함)"
    latency = summary["latency_ms"]
    tool_time = latency.get("tool", 0.0)
    expected = latency["llm"] / (latency["llm"] + tool_time)
    assert abs(share - expected) < 0.0001, "LLM 비중 = LLM 합 ÷ (LLM 합 + 도구 합)"
    print("[PASS] ex08")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
