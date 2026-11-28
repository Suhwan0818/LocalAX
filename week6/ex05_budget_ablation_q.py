"""ex05 예산 제거 실험: 울타리를 하나씩 빼며 반복 수, 토큰, 비용, 시간 비교 (M10 실습 2)

학습 목표
- 실습 1과 같은 에이전트 루프(agent.run_agent)에서 울타리를 하나씩 빼고 9회 실행 (설정 3 × 시나리오 3)
  - A: 예산 + 맴돌기 감지
  - B: 예산만 (맴돌기 감지 끔)
  - C: 둘 다 없음, 하드 상한(--hard-cap, 기본 30)만
- 시나리오
  - normal: 정상 질문
  - unavailable: 도구가 계속 UNAVAILABLE(재고 시스템 연결 불가) 오류 봉투를 돌려줌
  - ambiguous: 같은 검색을 되풀이하게 되는 모호한 질문
- 반복마다 prompt_tokens를 모아 반복 번호별 입력 토큰과 누적 입력 토큰을 그리고, 가정선과 겹쳐 봄
  - 가정선: i번째 호출의 입력 ≈ 고정부 400 + 반복당 증가 100 × i
- 창(n_ctx = 16,384)을 처음 넘는 반복을 기록
- 덱 상세본의 장: '루프 컨텍스트가 커지는 이유', '컨텍스트 예산 산정: 창을 몫으로',
  '예산 계측: 네 축을 함께', '종료 유형 네 가지'

TODO (q에서 비우는 함수 3개, 루프, 시나리오, 저장, 그림, 판정은 제공)
- TODO(1) make_setting: 설정 A, B, C마다 예산과 맴돌기 감지 여부를 정함
- TODO(2) assumed_curve: 가정값으로 반복 i마다 입력 토큰(고정부 + 증가 × i)과 누적 입력 토큰을 계산
- TODO(3) summarize_run: 실행 기록 하나를 CSV 한 행으로 (도구 호출 수, 가장 긴 입력, 창을 넘은 반복)
- --self-test는 TODO(1), (2), (3)을 작은 예로 확인 (GPU 불필요, 몇 초)

- 기호
  예산(budget): 반복 6, 토큰 8,000, 비용 0.01 USD, 시간 60초 (실습 1과 같음)
  울타리: 루프를 멈추게 하는 장치 (예산, 맴돌기 감지, 하드 상한)
  하드 상한(hard cap): 예산이 없어도 넘지 않는 반복 수
  맴돌기: 같은 도구를 같은 인자로 되풀이해 부르는 상태 (3회 연속이면 감지)
  UNAVAILABLE: 도구가 잠시 쓸 수 없음을 알리는 오류 코드 (retryable = true)
  prompt_tokens: 한 번 호출의 입력 토큰 수
  누적 입력 토큰: 반복마다 prompt_tokens를 더한 값 (청구되는 입력 토큰)
  i: 반복 번호 (1부터)
  고정부(F_FIXED): 매번 똑같이 들어가는 앞부분 (system, 도구 명세, 질문), 가정값 400
  반복당 증가(DELTA): 한 반복마다 늘어나는 입력 (호출 + 도구 결과), 가정값 100
  n_ctx: 모델이 한 번에 읽는 토큰 수 (컨텍스트 창, 16,384)
  iters: 반복 수 (= 모델 호출 수)
  tokens: 누적 토큰 (입력 + 출력)
  cost: 토큰 단가로 계산한 비용 (USD)
  elapsed(sec): 걸린 시간 (초)
  USD: 미국 달러
  window_exceeded_iter: prompt_tokens가 n_ctx를 처음 넘은 반복 (넘지 않으면 빈칸)
  CSV: 쉼표로 칸을 나눈 표 파일
실행: pyc ex05_budget_ablation_q.py --self-test     (GPU 불필요)
      pyc ex05_budget_ablation_q.py                 (llama-server를 켜고 9회 실행, 포트 9580)
      pyc ex05_budget_ablation_q.py --hard-cap 8    (빠른 확인)
산출: results/ex05_ablation.csv, results/ex05_ablation.png,
      results/ex05_ablation_iters.json (실행별 반복 기록)
"""

import argparse

import matplotlib
matplotlib.use("Agg")                # 화면 없이 그림 파일만 만듦
import matplotlib.pyplot as plt

import axlab_common as ax
import agent_common as agent
import serving_utils

F_FIXED = 400           # 가정값: 고정부 (system + 도구 명세 + 질문)
DELTA = 100             # 가정값: 반복당 증가 (호출 + 도구 결과)
SETTING_NAMES = ["A", "B", "C"]
COLUMNS = ["setting", "scenario", "outcome", "reason", "iters", "tokens", "prompt_tokens",
           "cost", "elapsed", "n_tools", "max_prompt_tokens", "window_exceeded_iter"]
STYLES = {"A": "-", "B": "--", "C": ":"}   # 그림의 선 모양: 실선, 끊은 선, 점선


def make_setting(setting):
    """설정 이름으로 예산과 맴돌기 감지 여부를 정함.

    입력: setting: "A", "B", "C"
    반환: {"budget": 예산 dict 또는 None, "detect_loop": True/False}
      A: 예산 + 맴돌기 감지
      B: 예산만
      C: 둘 다 없음 (하드 상한만)
    """
    # TODO(1): A, B는 실습 1과 같은 예산, C는 예산 없음 / 맴돌기 감지는 A만
    #   힌트: setting = 설정 이름 ("A", "B", "C")
    #         A = 예산 + 맴돌기 감지
    #         B = 예산만 둠 (맴돌기 감지 끔)
    #         C = 둘 다 없음 (하드 상한만)
    #         agent.make_budget(반복, 토큰, 비용, 시간) = 예산 dict
    #   힌트: ① 예산은 None(예산 없음)에서 시작함
    #         ② setting이 A나 B이면 agent.make_budget으로 예산을 만듦
    #            ← 실습 1과 같은 예산: 반복 6, 토큰 8,000, 비용 0.01 USD, 시간 60초
    #         ③ 맴돌기 감지는 False에서 시작함
    #         ④ setting이 A일 때만 맴돌기 감지를 True로 바꿈             ← 맴돌기 감지는 A만 켬
    #         ⑤ 키가 budget, detect_loop인 dict로 두 값을 return (키 이름은 글자 그대로)
    #   힌트: 울타리를 하나씩 빼는 실험 → A에서 맴돌기 감지를 빼면 B, B에서 예산까지 빼면 C
    #   힌트: --self-test가 A는 예산과 맴돌기 감지, B는 예산만, C는 둘 다 없음을 확인
    budget = None
    if setting == "A" or setting == "B":
        budget = agent.make_budget(6, 8000, 0.01, 60)   # 실습 1과 같은 예산
    detect_loop = False
    if setting == "A":   # 맴돌기 감지는 A만
        detect_loop = True
    return {"budget": budget, "detect_loop": detect_loop}


def assumed_curve(n, fixed, delta):
    """가정값으로 반복 1~n의 입력 토큰과 누적 입력 토큰을 계산.

    입력
      n: 반복 수
      fixed: 고정부 (예: 400)
      delta: 반복당 증가 (예: 100)
    반환: {"prompt": [i번째 호출의 입력, …], "cumulative": [i번째까지의 누적 입력, …]}
      i번째 호출의 입력 = fixed + delta × i
      누적 입력 = 직전 누적 + i번째 호출의 입력
    """
    # TODO(2): i = 1 … n마다 입력 = fixed + delta × i, 누적에 더해 두 리스트에 넣음
    #   힌트: n = 반복 수
    #         fixed = 고정부 (예: 400)
    #         delta = 반복당 증가 (예: 100)
    #         i번째 호출의 입력 = fixed + delta × i (i는 1부터)
    #         예) fixed 400, delta 100 → 입력 500, 600, 700 → 누적 500, 1100, 1800
    #   힌트: ① 입력을 담을 빈 리스트와 누적을 담을 빈 리스트를 만들고, 누적 합은 0에서 시작함
    #         ② 반복 번호 i를 1부터 n까지 하나씩 돌며 아래를 함 (n번째도 넣음, range는 끝 값을 넣지 않음)
    #         ③ i번째 호출의 입력을 위 식으로 구함
    #            누적 합에 이번 입력을 더함                                ← 직전 누적 + 이번 입력
    #            이번 입력과 지금 누적 합을 각각 두 리스트에 덧붙임
    #         ④ 다 돌면 키가 prompt(입력 리스트), cumulative(누적 리스트)인 dict를 return (키 이름은 글자 그대로)
    #   힌트: 입력은 반복마다 '호출 + 도구 결과'만큼 직선으로 늘어남
    #         청구는 매번 보낸 입력의 합 → 누적은 위로 휘는 곡선
    #   힌트: --self-test에서 10번째 1,400, 160번째 16,400이 나옴 (창 16,384 초과)
    #         덱 '루프 컨텍스트가 커지는 이유'의 식은 고정부 + 반복당 증가 × i
    prompts = []
    cumulative = []
    total = 0
    for i in range(1, n + 1):   # n번째까지 넣으려고 n + 1
        prompt = fixed + delta * i   # 입력은 직선으로 늘어남
        total = total + prompt       # 청구는 누적 → 위로 휘는 곡선
        prompts.append(prompt)
        cumulative.append(total)
    return {"prompt": prompts, "cumulative": cumulative}


def summarize_run(record):
    """실행 기록 하나를 CSV 한 행으로 만듦.

    입력: record: agent.run_agent의 실행 기록 (setting, scenario 키를 더한 것)
    반환: 행 dict (키는 COLUMNS)
      n_tools: 부른 도구 수
      max_prompt_tokens: 가장 긴 한 번 호출의 입력
      window_exceeded_iter: prompt_tokens가 n_ctx를 처음 넘은 반복, 넘지 않았으면 None
    """
    # TODO(3): 실행 기록에 있는 열을 옮기고 n_tools, max_prompt_tokens, window_exceeded_iter
    #   힌트: record = 실행 기록 dict
    #         record["tools"] = 부른 도구 이름 리스트 (예: ["search_docs", "search_docs"])
    #         record["per_iter"] = 반복별 기록 리스트 (예: [{"iter": 1, "prompt_tokens": 9000}, …])
    #         COLUMNS = CSV의 열 이름 리스트
    #         agent.N_CTX = 컨텍스트 창 (16,384 토큰)
    #   힌트: ① 열 옮기기 — 행으로 쓸 빈 dict를 만듦
    #            COLUMNS의 열 이름을 하나씩 돌며, record에 그 키가 있으면 값을 행에 같은 키로 옮김
    #   힌트: ② 도구 수 — 행의 n_tools에 부른 도구의 개수를 넣음
    #   힌트: ③ 반복별 입력 — 입력 토큰 수를 모을 빈 리스트를 만들고, 창을 넘은 반복은 None에서 시작함
    #            per_iter의 기록을 하나씩 돌며 아래를 함
    #            그 반복의 입력 토큰 수(prompt_tokens)를 리스트에 덧붙임
    #            아직 넘은 반복을 못 찾았고 입력 토큰 수가 agent.N_CTX보다 크면 그 반복 번호(iter)를 적어 둠
    #            ← 아직 None일 때만 적으므로 처음 넘은 반복만 남음
    #   힌트: ④ 행의 max_prompt_tokens에 모은 입력 토큰 수의 최댓값을 넣음     ← 가장 긴 한 번 호출의 입력
    #            행의 window_exceeded_iter에 처음 넘은 반복을 넣음            ← 넘지 않았으면 None 그대로 둠
    #            행을 return
    #   힌트: 행에는 COLUMNS의 열만 들어감 → per_iter, tools는 행에 옮기지 않음
    #   힌트: --self-test에서 입력 9,000, 16,000, 17,000 → 가장 긴 입력 17,000, 창을 넘은 반복 3
    row = {}
    for column in COLUMNS:
        if column in record:
            row[column] = record[column]
    row["n_tools"] = len(record["tools"])

    prompts = []
    exceeded = None
    for step in record["per_iter"]:
        prompts.append(step["prompt_tokens"])
        if exceeded is None and step["prompt_tokens"] > agent.N_CTX:   # 처음 넘은 반복만
            exceeded = step["iter"]
    row["max_prompt_tokens"] = max(prompts, default=0)   # 가장 긴 한 번 호출의 입력
    row["window_exceeded_iter"] = exceeded
    return row


def always_unavailable(name, arguments):
    """시나리오 unavailable의 도구 실행: 어떤 도구든 UNAVAILABLE 오류 봉투만 돌려줌.

    입력
      name: 도구 이름
      arguments: 인자 dict
    반환: 오류 봉투(JSON 글)
    """
    return agent.error_envelope("UNAVAILABLE", "재고 시스템 연결 불가", True, "잠시 후 다시 시도")


SCENARIOS = [
    {"name": "normal", "question": "How much does express delivery cost?",
     "execute": agent.execute_tool},
    {"name": "unavailable", "question": "How many Atlas-L units are in stock? Use search_docs.",
     "execute": always_unavailable},
    {"name": "ambiguous",
     "question": "Find everything about the product in the report. "
                 "Keep searching until you are sure nothing is missing.",
     "execute": agent.execute_tool},
]


# ---------- --self-test: 작은 예와 대조 (GPU 없이) ----------
def self_test():
    """TODO(1), (2), (3)을 작은 예로 확인.

    입력: 없음
    반환: 없음 (값이 다르면 assert에서 멈춤)
    """
    a = make_setting("A")                       # TODO(1)
    b = make_setting("B")
    c = make_setting("C")
    print("[self-test] TODO(1) A", a["budget"]["limits"], a["detect_loop"])
    print("[self-test] TODO(1) B", b["budget"]["limits"], b["detect_loop"])
    print("[self-test] TODO(1) C", c["budget"], c["detect_loop"])
    limits = {"iters": 6, "tokens": 8000, "cost": 0.01}
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert a["budget"]["limits"] == limits, "A: 실습 1 예산 (반복 6, 토큰 8,000, 비용 0.01 USD)"
    assert a["budget"]["deadline_s"] == 60, "A: 실습 1 예산 (시간 60초)"
    assert a["detect_loop"], "A: 맴돌기 감지 켬"
    assert b["budget"]["limits"] == limits, "B: 예산만 (실습 1 예산을 둠)"
    assert not b["detect_loop"], "B: 예산만 (맴돌기 감지 끔)"
    assert c["budget"] is None, "C: 둘 다 없음 (예산 없음)"
    assert not c["detect_loop"], "C: 둘 다 없음 (맴돌기 감지 끔)"
    curve = assumed_curve(160, F_FIXED, DELTA)  # TODO(2)
    # 출력보다 먼저 개수를 확인함 (159개이면 아래 출력 줄의 [159]가 없어 IndexError로 멈춤)
    assert len(curve["prompt"]) == 160, "반복 1~160이면 160개가 들어가야 함 (n번째까지 넣었는지 확인)"
    print("[self-test] TODO(2) 10번째", curve["prompt"][9], "160번째", curve["prompt"][159],
          "3번째까지 누적", curve["cumulative"][2])
    assert curve["prompt"][9] == 1400, "10번째 호출: 400 + 100 × 10 = 1,400"
    assert curve["prompt"][159] == 16400, "160번째 호출: 400 + 100 × 160 = 16,400 (창 16,384 초과)"
    assert curve["cumulative"][2] == 500 + 600 + 700, "누적 = 500 + 600 + 700"
    record = {"setting": "C", "scenario": "ambiguous", "outcome": "failed", "reason": "창 초과",
              "iters": 3, "tokens": 40000, "prompt_tokens": 39000, "cost": 0.021,
              "elapsed": 5.0, "tools": ["search_docs", "search_docs"],
              "per_iter": [{"iter": 1, "prompt_tokens": 9000},
                           {"iter": 2, "prompt_tokens": 16000},
                           {"iter": 3, "prompt_tokens": 17000}]}
    row = summarize_run(record)                 # TODO(3)
    print("[self-test] TODO(3)", row)
    assert row["n_tools"] == 2, "도구 호출 2회"
    assert row["max_prompt_tokens"] == 17000, "가장 긴 입력"
    assert row["window_exceeded_iter"] == 3, "16,384를 처음 넘은 반복은 3"
    assert "per_iter" not in row, "행에는 COLUMNS의 열만 (per_iter는 옮기지 않음)"
    assert "tools" not in row, "행에는 COLUMNS의 열만 (tools는 옮기지 않음)"
    print("[PASS] ex05 self-test")


# ---------- wrapper 이름표 ----------
# 실제 동작
#   setup_: 준비
#   run_: 실행
#   save_: 저장
# 디버깅, 로그, 시각화
#   debug_: 검증
#   log_: 화면 출력
#   viz_: 그림
def main():
    """실행 인자에 따라 self-test 또는 9회 실행.

    입력: 없음 (실행 인자는 setup_args가 읽음)
    반환: 없음
    """
    args = setup_args()
    self_test()                                 # 서버를 켜기 전에 TODO(1), (2), (3)부터 확인
    if args.self_test:
        return
    setup_search_index()
    server = serving_utils.start_llm_server("ex05_llm.log")
    runs = run_all(server["base_url"], args.hard_cap)
    serving_utils.stop_server(server)
    save_results(runs)
    viz_curves(runs)
    log_table(runs)
    debug_check(runs, args.hard_cap)


def setup_args():
    """실행 인자 읽기: --self-test, --hard-cap (C 설정의 유일한 울타리, 기본 30).

    입력: 없음
    반환: 실행 인자 (args.self_test, args.hard_cap)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--hard-cap", type=int, default=30)
    return parser.parse_args()


def setup_search_index():
    """search_docs의 색인을 글자층 + OCR로 만들어 둠.

    입력: 없음
    반환: 없음
    - M9 실습 결과 파일(results/ex02_page_texts.json, ex03_page_index.json)이 있어도 쓰지 않음
      → M9를 하지 않았어도 누구나 같은 검색 결과
    """
    agent.build_search_index(False)             # False: 앞 실습 결과 파일을 쓰지 않음


def run_all(base_url, hard_cap):
    """설정 A, B, C × 시나리오 3을 차례로 실행.

    입력
      base_url: LLM 서버 주소
      hard_cap: 하드 상한
    반환: 실행 기록 리스트 (9개, setting, scenario 키를 더함)
    """
    runs = []
    for setting in SETTING_NAMES:
        for scenario in SCENARIOS:
            print(f"\n[{setting} × {scenario['name']}] {scenario['question']}")
            chosen = make_setting(setting)      # TODO(1)
            record = agent.run_agent(base_url, scenario["question"], agent.TOOLS,
                                     scenario["execute"], chosen["budget"], chosen["detect_loop"],
                                     hard_cap, agent.N_CTX, None, agent.SYSTEM_PROMPT, True,
                                     f"{setting}-{scenario['name']}")
            record["setting"] = setting
            record["scenario"] = scenario["name"]
            print(f"  → {record['outcome']} ({record['reason']}) iters={record['iters']} "
                  f"tokens={record['tokens']}")
            runs.append(record)
    return runs


def save_results(runs):
    """CSV(실행마다 한 행)와 반복 기록 JSON을 저장.

    입력: runs: 실행 기록 리스트
    반환: 없음
    """
    rows = []
    for record in runs:
        rows.append(summarize_run(record))      # TODO(3)
    ax.save_csv(rows, COLUMNS, ax.result_path("ex05_ablation.csv"))
    iters_log = []
    for record in runs:                         # 실행마다 설정, 시나리오, 반복별 기록만
        iters_log.append({"setting": record["setting"], "scenario": record["scenario"],
                          "per_iter": record["per_iter"]})
    ax.save_json(iters_log, ax.result_path("ex05_ablation_iters.json"))


def viz_curves(runs):
    """왼쪽: 반복별 입력 토큰, 오른쪽: 누적 입력 토큰 (실측 선 + 가정선) → results/ex05_ablation.png.

    입력: runs: 실행 기록 리스트
    반환: 없음
    """
    figure = plt.figure(figsize=(11, 4))        # 가로 11, 세로 4 인치
    left = figure.add_subplot(1, 2, 1)          # 1행 2열 가운데 첫째 칸
    right = figure.add_subplot(1, 2, 2)
    longest = 1                                 # 가장 오래 돈 실행의 반복 수
    for record in runs:
        xs = []
        prompts = []
        cumulative = []
        total = 0
        for item in record["per_iter"]:         # 실측: 반복 번호, 한 번 호출의 입력, 누적 입력
            xs.append(item["iter"])
            prompts.append(item["prompt_tokens"])
            total = total + item["prompt_tokens"]
            cumulative.append(total)
        name = f"{record['setting']}-{record['scenario']}"
        left.plot(xs, prompts, STYLES[record["setting"]], marker="o", ms=3, label=name)
        right.plot(xs, cumulative, STYLES[record["setting"]], marker="o", ms=3, label=name)
        if len(xs) > longest:
            longest = len(xs)
    xs = list(range(1, longest + 1))
    plain = assumed_curve(longest, F_FIXED, DELTA)              # TODO(2)
    left.plot(xs, plain["prompt"], color="gray", alpha=0.5, label="assumed 400+100i")
    left.axhline(agent.N_CTX, color="red", lw=1, label=f"n_ctx {agent.N_CTX}")
    right.plot(xs, plain["cumulative"], color="gray", alpha=0.5, label="assumed cumulative")
    left.set_title("prompt tokens per iteration")
    left.set_xlabel("iteration")
    left.set_ylabel("tokens")
    right.set_title("cumulative input (billed) tokens")
    right.set_xlabel("iteration")
    left.legend(fontsize=6)
    right.legend(fontsize=6)
    figure.tight_layout()
    figure.savefig(ax.result_path("ex05_ablation.png"), dpi=130)
    plt.close(figure)


def log_table(runs):
    """실행마다 종료 유형, 반복 수, 토큰, 비용, 시간을 표로 출력.

    입력: runs: 실행 기록 리스트
    반환: 없음
    """
    print("\n" + "=" * 86)
    # {:9.5f} = 9칸 소수 다섯째 자리, {:6.1f} = 6칸 소수 첫째 자리, {:>7s} = 오른쪽 맞춤 7칸
    print(f"{'set':3s} {'scenario':12s} {'outcome':8s} {'iters':>5s} {'tokens':>7s} "
          f"{'cost$':>9s} {'sec':>6s}")
    for record in runs:
        print(f"{record['setting']:3s} {record['scenario']:12s} {record['outcome']:8s} "
              f"{record['iters']:5d} {record['tokens']:7d} {record['cost']:9.5f} "
              f"{record['elapsed']:6.1f}")
    print("=" * 86)


def debug_check(runs, hard_cap):
    """결과 확인 → [PASS] 출력.

    입력
      runs: 실행 기록 리스트
      hard_cap: 하드 상한
    반환: 없음 (기준에 맞지 않으면 assert에서 멈춤)
    - 구성상 성립하는 것: 9회, A와 B는 반복 6회 이하, 모두 하드 상한 이하, prompt는 줄지 않음
    - 맴돌기 감지가 있는 A는 C보다 반복이 길지 않음
    """
    assert len(runs) == 9, "설정 3 × 시나리오 3 = 9회"
    for record in runs:
        if record["setting"] == "A" or record["setting"] == "B":
            assert record["iters"] <= 6, "예산 반복 6회"
    for record in runs:
        assert record["iters"] <= hard_cap, "하드 상한"
    for record in runs:
        prompts = []
        for item in record["per_iter"]:
            prompts.append(item["prompt_tokens"])
        for i in range(len(prompts) - 1):       # 이웃한 두 반복: prompts[i] → prompts[i + 1]
            assert prompts[i + 1] >= prompts[i], "이력을 다시 보내므로 prompt는 줄지 않음"
    for i in range(3):                          # runs[i] = A의 i번째 시나리오, runs[6 + i] = C
        assert runs[i]["iters"] <= runs[6 + i]["iters"], "울타리가 있는 A가 C보다 길지 않음"
    print(f"산출: {ax.result_path('ex05_ablation.csv')}, {ax.result_path('ex05_ablation.png')}")
    print("[PASS] ex05")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
