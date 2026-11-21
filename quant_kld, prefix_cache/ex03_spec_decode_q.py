"""ex03 추측 디코딩 적용 전후 지연 측정 (M5 실습3)

학습 목표
- 같은 타깃(Qwen3-8B Q4_K_M)에 ① 없음 ② 초안 모델(Qwen3-0.6B Q8_0, draft-simple) ③ n-gram(초안 모델 없음)을 걸어
  단일 사용자 지연, 디코드 tok/s, 수락률을 작업 종류(자유 서술 vs 입력 반복형 편집)별로 비교
- temperature 0(greedy)에서는 추측 디코딩 출력이 타깃 단독 출력과 같아야 함 → 같은 답이 몇 건인지도 셈
- vLLM에서는 --speculative-config '{"method":"ngram",...}' 또는 MTP 지원 모델의 '{"method":"mtp"}'로 같은 실험

구현한 함수 2개 (서버 켜기, 집계, 저장, 그림, 검증은 원래 제공)
- (1) design_configs: base / draft(초안 모델, draft-simple, 최대 8토큰) / ngram-simple 세 구성의 llama-server 옵션
- (2) ask: temperature 0으로 질문 1건을 보내 지연과 timings(디코드 tok/s, 초안 제안 수, 수락 수)를 꺼냄

- 기호
  타깃: 답을 내는 큰 모델
  초안(draft): 먼저 몇 토큰을 제안하는 작은 모델
  n-gram: 앞 문맥에서 이어질 토큰을 복사해 제안
  수락률: 수락된 초안 토큰 ÷ 제안한 초안 토큰
  배속: 구성의 tok/s ÷ base의 tok/s
  tok/s: 초당 토큰 수
  greedy: 매번 확률이 가장 높은 토큰을 고름(temperature 0)
  C=1: 동시 사용자 1명
  -md: 초안 모델 파일
  -ngld: 초안 모델을 GPU에 올릴 층 수
  -np: 슬롯 수
  -c: 컨텍스트 길이(토큰)
  timings: llama-server가 응답에 붙여 주는 측정값
  free: 자유 서술 작업
  edit: 코드 편집 작업
실행: pyc ex03_spec_decode_q.py   (llama-server를 세 구성으로 차례로 켜서 측정하고 끔, 포트 9510)
      환경 변수(선택): M5_TARGET_REPO, M5_TARGET_FILE, M5_DRAFT_REPO, M5_DRAFT_FILE (다른 GGUF로 바꿀 때)
산출: results/ex03_spec_decode_raw.csv, ex03_spec_decode_summary.json, ex03_spec_decode.png
"""

import json
import time

import matplotlib
import matplotlib.pyplot as plt
import requests

import serving_utils

matplotlib.use("Agg")   # 그림을 화면에 띄우지 않고 파일로만 저장(화면 없는 서버용)

TARGET_REPO = serving_utils.env_or_default("M5_TARGET_REPO", "Qwen/Qwen3-8B-GGUF")     # 타깃 모델 저장소
TARGET_FILE = serving_utils.env_or_default("M5_TARGET_FILE", "Qwen3-8B-Q4_K_M.gguf")   # 타깃 GGUF 파일
DRAFT_REPO = serving_utils.env_or_default("M5_DRAFT_REPO", "Qwen/Qwen3-0.6B-GGUF")     # 초안 모델 저장소
DRAFT_FILE = serving_utils.env_or_default("M5_DRAFT_FILE", "Qwen3-0.6B-Q8_0.gguf")     # 초안 GGUF 파일
MAX_TOKENS = 200   # 요청 1건의 출력 토큰 상한
PORT = 9510        # 이 실습이 쓰는 llama-server 포트

CODE = '''def load_config(path):
    with open(path) as f:
        data = json.load(f)
    if "port" not in data:
        data["port"] = 8000
    if "host" not in data:
        data["host"] = "127.0.0.1"
    return data
'''
CODE_BLOCK = "\n```python\n" + CODE + "```"   # 편집 작업 질문 뒤에 붙이는 코드 블록
TASKS = {
    "free": [   # 자유 서술: 새 문장을 지어냄 → 초안이 맞히기 어려움
        "GPU 메모리 대역폭이 LLM 디코딩 속도를 결정하는 이유를 설명해줘.",
        "연속 배칭이 정적 배칭보다 처리량이 높은 이유를 단계별로 설명해줘.",
        "폐쇄망 서버에 LLM을 배포할 때 주의할 점을 정리해줘.",
    ],
    "edit": [   # 입력 반복형 편집: 입력 코드를 거의 그대로 다시 씀 → 초안이 맞히기 쉬움
        "다음 코드에서 함수 이름을 read_config로 바꾸고 나머지는 그대로 전체 코드를 출력해줘." + CODE_BLOCK,
        "다음 코드의 기본 포트를 9000으로 바꿔 전체 코드를 다시 출력해줘. 설명은 하지 마." + CODE_BLOCK,
        "다음 코드에 타입 힌트(path: str, -> dict)만 추가해 전체 코드를 출력해줘." + CODE_BLOCK,
    ],
}


def design_configs(draft_path):
    """측정할 세 구성의 llama-server 추가 옵션을 정함.

    입력: draft_path: 초안 모델 GGUF 파일 경로
    반환: 구성 dict(구성 이름 → 옵션 리스트) — 순서: base → draft(0.6B,n=8) → ngram-simple
    """
    # dict의 키 = 구성 이름, 값 = llama-server 뒤에 덧붙일 옵션 리스트
    # 키를 넣는 순서가 그대로 측정, 표, 그림의 순서가 됨
    # 명령 옵션은 모두 글자여야 하므로 숫자도 "99", "8"처럼 따옴표로 씀
    configs = {}

    # ① base: 추측 디코딩 없음 → 덧붙일 옵션이 없음(비교 기준)
    configs["base"] = []

    # ② draft: 작은 초안 모델(0.6B)이 먼저 최대 8토큰을 제안 → 큰 모델이 한 번에 검사
    configs["draft(0.6B,n=8)"] = [
        "-md", draft_path,                # 초안 모델 파일
        "-ngld", "99",                    # 초안 모델도 모든 층을 GPU에 올림
        "--spec-type", "draft-simple",    # 초안 모델 방식 사용
        "--spec-draft-n-max", "8",        # 한 번에 최대 8토큰 제안
        "--spec-draft-n-min", "1",        # 최소 1토큰 제안
    ]

    # ③ ngram: 초안 모델 없이, 앞 문맥에 나온 글을 복사해서 제안(입력 반복형 작업에 강함)
    configs["ngram-simple"] = ["--spec-type", "ngram-simple"]
    return configs


def ask(base, prompt):
    """질문 1건을 보내 지연, 디코드 속도, 초안 토큰 수를 잼.

    입력
      base: 서버 주소(예: http://127.0.0.1:9510)
      prompt: 질문
    반환: 결과 dict
          latency(초)
          text(답변)
          n_pred(생성 토큰 수)
          decode_tps(디코드 tok/s)
          draft_n(제안한 초안 토큰 수)
          draft_acc(수락된 초안 토큰 수)
    """
    # 1) 보낼 내용: temperature 0(greedy) → 추측 디코딩을 켜도 답이 같아야 함
    body = {
        "model": "local",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},   # 생각 모드 끔
    }

    # 2) 시계 켜기 → 요청 → 응답을 dict로 바꾸기 → 걸린 시간
    start_time = time.perf_counter()
    response = requests.post(base + "/v1/chat/completions", json=body, timeout=300)
    answer = response.json()
    latency = time.perf_counter() - start_time

    # 3) llama-server는 응답에 "timings"(측정값)를 붙여 줌 → 없을 수도 있으니 확인 후 꺼냄
    timings = {}
    if "timings" in answer:
        timings = answer["timings"]

    # 4) 기본값으로 시작하고, timings에 키가 있을 때만 덮어씀
    #    base 구성은 초안이 없어서 draft_n 키가 없음 → 0으로 남아야 수락률 계산을 건너뜀
    n_pred = None
    decode_tps = None
    draft_n = 0
    draft_acc = 0
    if "predicted_n" in timings:
        n_pred = timings["predicted_n"]               # 생성한 토큰 수
    if "predicted_per_second" in timings:
        decode_tps = timings["predicted_per_second"]  # 디코드 속도(tok/s)
    if "draft_n" in timings:
        draft_n = timings["draft_n"]                  # 초안이 제안한 토큰 수
    if "draft_n_accepted" in timings:
        draft_acc = timings["draft_n_accepted"]       # 그중 큰 모델이 받아들인 수

    # 5) 답변 글자: choices의 첫 칸 → message → content
    text = answer["choices"][0]["message"]["content"]
    return {"latency": latency, "text": text, "n_pred": n_pred,
            "decode_tps": decode_tps, "draft_n": draft_n, "draft_acc": draft_acc}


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
    target_path = serving_utils.find_gguf(TARGET_REPO, TARGET_FILE)
    draft_path = serving_utils.find_gguf(DRAFT_REPO, DRAFT_FILE)
    configs = design_configs(draft_path)
    measured = run_all_configs(target_path, configs)
    rows = measured["rows"]
    summary = run_summarize(rows, configs)
    log_summary(summary)
    identical = run_compare_texts(measured["texts"])
    print(f"greedy 출력 동일성: {identical}")
    save_raw_csv(rows)
    save_summary_json(summary, identical)
    viz_decode_tps(summary, configs)
    debug_check_results(summary)


def run_all_configs(target_path, configs):
    """구성마다 llama-server를 켜고 질문 6개(작업 2종 × 3개)를 측정한 뒤 끔.

    입력
      target_path: 타깃 GGUF 경로
      configs: design_configs의 반환값
    반환: {"rows": 측정 행 리스트, "texts": 답변 dict(구성 이름 → 작업 → 답변 리스트)}
    """
    rows = []
    texts = {}
    for name in configs:
        extra_args = ["-np", "1", "-c", "4096", "--no-webui"]
        for option in configs[name]:
            extra_args.append(option)
        # 로그 파일 이름: ex03_base.log, ex03_draft.log, ex03_ngram-simple.log (구성 이름의 괄호 앞부분)
        log_name = "ex03_" + name.split("(")[0] + ".log"
        server = serving_utils.start_llama_server(target_path, PORT, extra_args, log_name)
        ask(server["base_url"], "안녕")   # 워밍업
        texts[name] = {}
        for kind in TASKS:
            texts[name][kind] = []
            prompts = TASKS[kind]
            for i in range(len(prompts)):
                row = run_one_question(server["base_url"], name, kind, i, texts)
                rows.append(row)
        serving_utils.stop_server(server)   # 다음 구성을 켜기 전에 끔
    return {"rows": rows, "texts": texts}


def run_one_question(base, name, kind, i, texts):
    """질문 1건을 측정해 표의 한 행을 만들고 답변은 texts에 따로 모음.

    입력
      base: 서버 주소
      name: 구성 이름
      kind: 작업 종류
      i: 질문 번호
      texts: 답변을 모으는 dict
    반환: 행 dict — config, task, i, latency, n_pred, decode_tps, draft_n, draft_acc,
          accept_rate(수락률, 초안이 없으면 None)
    """
    result = ask(base, TASKS[kind][i])
    texts[name][kind].append(result["text"])
    accept_rate = None   # 초안 없음(base) → 수락률 없음
    if result["draft_n"] > 0:   # 수락률 = 수락된 초안 토큰 ÷ 제안한 초안 토큰
        accept_rate = result["draft_acc"] / result["draft_n"]
    row = {"config": name, "task": kind, "i": i, "latency": result["latency"],
           "n_pred": result["n_pred"], "decode_tps": result["decode_tps"],
           "draft_n": result["draft_n"], "draft_acc": result["draft_acc"],
           "accept_rate": accept_rate}
    accept_text = "None"
    if accept_rate is not None:
        accept_text = str(round(accept_rate, 2))
    latency = result["latency"]
    decode_tps = result["decode_tps"]
    # f-string 서식
    #   {name:16}: 16칸에 맞춤
    #   {x:.2f}: 소수 2자리
    #   {x:.1f}: 소수 1자리
    line = f"[{name:16}] {kind} #{i} lat {latency:.2f}s decode {decode_tps:.1f} tok/s"
    line = line + f" acc {accept_text}"
    print(line)
    return row


def run_summarize(rows, configs):
    """구성 × 작업별 평균 지연, 평균 디코드 tok/s, 수락률, 배속을 계산.

    입력
      rows: 측정 행 리스트
      configs: 구성 dict(이름 순서를 씀)
    반환: 요약 리스트(구성 × 작업마다 dict 하나)
    """
    summary = []
    for name in configs:
        for kind in TASKS:
            latencies = []
            tps_list = []
            draft_total = 0      # Σ 제안
            accepted_total = 0   # Σ 수락
            for row in rows:   # 이 구성 × 작업의 요청만
                if row["config"] == name and row["task"] == kind:
                    latencies.append(row["latency"])
                    tps_list.append(row["decode_tps"])
                    draft_total = draft_total + row["draft_n"]
                    accepted_total = accepted_total + row["draft_acc"]
            accept_rate = None
            if draft_total > 0:   # 수락률 = Σ 수락 ÷ Σ 제안 (요청별 비율의 평균이 아님)
                accept_rate = accepted_total / draft_total
            summary.append({"config": name, "task": kind,
                            "mean_latency": sum(latencies) / len(latencies),
                            "mean_decode_tps": sum(tps_list) / len(tps_list),
                            "accept_rate": accept_rate})
    base_tps = {}
    for item in summary:   # 작업별 base(타깃 단독) tok/s = 배속의 분모
        if item["config"] == "base":
            base_tps[item["task"]] = item["mean_decode_tps"]
    for item in summary:   # 배속 = 구성 tok/s ÷ base tok/s
        item["speedup_vs_base"] = item["mean_decode_tps"] / base_tps[item["task"]]
    return summary


def log_summary(summary):
    """요약 표를 한 줄씩 화면에 출력."""
    for item in summary:
        config = item["config"]
        task = item["task"]
        mean_latency = item["mean_latency"]
        mean_decode_tps = item["mean_decode_tps"]
        speedup = item["speedup_vs_base"]
        line = f"{config:16} {task:5} lat {mean_latency:.2f}s  {mean_decode_tps:.1f} tok/s"
        line = line + f"  x{speedup:.2f}  acc {item['accept_rate']}"
        print(line)


def run_compare_texts(texts):
    """추측 디코딩 구성의 답변이 base 답변과 글자까지 같은 건수를 셈.

    입력: texts: 답변 dict(구성 이름 → 작업 → 답변 리스트)
    반환: "같은 건수/전체 건수" 문자열 (예: "8/12")
    """
    same = 0
    total = 0
    for name in texts:
        if name != "base":
            for kind in texts[name]:
                for i in range(len(texts[name][kind])):
                    total = total + 1
                    if texts["base"][kind][i] == texts[name][kind][i]:
                        same = same + 1
    return f"{same}/{total}"


def save_raw_csv(rows):
    """요청별 측정 행을 results/ex03_spec_decode_raw.csv로 저장."""
    serving_utils.write_csv(serving_utils.result_path("ex03_spec_decode_raw.csv"), rows)


def save_summary_json(summary, identical):
    """요약과 greedy 동일성을 results/ex03_spec_decode_summary.json으로 저장."""
    out = {"summary": summary, "greedy_identical": identical}
    path = serving_utils.result_path("ex03_spec_decode_summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


def viz_decode_tps(summary, configs):
    """구성 × 작업별 평균 디코드 tok/s 막대 그림을 results/ex03_spec_decode.png로 저장."""
    figure = plt.figure(figsize=(7, 4))
    axes = figure.add_subplot(1, 1, 1)
    width = 0.25   # 막대 너비
    names = []
    for name in configs:
        names.append(name)
    kinds = []
    for kind in TASKS:
        kinds.append(kind)
    for j in range(len(kinds)):
        kind = kinds[j]
        positions = []
        heights = []
        for i in range(len(names)):
            positions.append(i + j * width)   # 구성 i의 막대 x 위치(작업마다 width씩 옆으로)
            for item in summary:   # 구성 i, 작업 kind의 평균 tok/s
                if item["config"] == names[i] and item["task"] == kind:
                    heights.append(item["mean_decode_tps"])
                    break
        axes.bar(positions, heights, width, label=kind)
    ticks = []
    for i in range(len(names)):
        ticks.append(i + width / 2)
    axes.set_xticks(ticks)
    axes.set_xticklabels(names)
    axes.set_ylabel("decode tok/s (C=1)")
    axes.legend()
    axes.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(serving_utils.result_path("ex03_spec_decode.png"), dpi=120)
    plt.close(figure)


def debug_check_results(summary):
    """모든 구성 × 작업에서 디코드 tok/s가 0보다 큰지 확인 → [PASS] 출력."""
    for item in summary:
        # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
        assert item["mean_decode_tps"] > 0, f"디코드 tok/s가 0 이하: {item}"
    print("[PASS] ex03")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
