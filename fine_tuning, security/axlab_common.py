"""수업 7 실습 공용 도우미: 폴더, 화면 출력, 환경 변수, 결과 파일(JSON, JSONL, CSV), 명령 실행, GPU 메모리, 포트

- 실습 파일은 이 모듈을 ax라는 이름으로 불러 씀: import axlab_common as ax
- 폴더
  - 결과: 이 폴더의 results/ (json, jsonl, csv, png)
  - 로그: results/logs/ (서버 기동 로그)
  - 데이터: data/ (과업 파일, 공격 과업 파일, 티켓 학습 데이터)
  - 만든 모델: outputs/ (학습한 어댑터, 합친 모델, GGUF 파일 — 다시 만들 수 있는 것)
- 모델 캐시: 환경 변수 HF_HOME(RunPod: /root/hf) — 코드에 적어 두지 않음
- 약속
  - 경로는 모두 문자열
  - 값을 여러 개 돌려줄 때는 dict 하나
- LLM 서버(llama-server) 켜기와 끄기, 채팅 요청, 어댑터 서빙은 serving_utils.py
- 에이전트 실행과 평가 부품은 harness_common.py, 가드와 공격 측정 부품은 security_common.py
- 티켓 데이터와 채점은 ticket_common.py, 모델 올리기와 학습은 train_common.py

기호
  HF: Hugging Face(모델 저장소 사이트)
  HF 캐시: 받은 모델을 보관해 두고 다시 쓰는 폴더
  어댑터: 원래 모델에 덧붙이는 작은 학습 가중치(LoRA)
  GGUF: llama.cpp 모델 파일 형식
  VRAM: GPU 메모리
  MiB: 2^20바이트
  JSON: 중괄호와 대괄호로 값을 적는 글 파일 형식
  JSONL: 한 줄에 JSON 값 하나씩 적는 글 파일 형식
  CSV: 쉼표로 칸을 나눈 표 파일
  NaN: 값이 없다는 표시(Not a Number)
  rc: 종료 코드(0이면 성공)
  포트: 서버가 요청을 받는 번호
"""

import csv
import json
import math
import os
import socket
import subprocess
import sys
import warnings

from matplotlib import font_manager

# 모델 캐시는 컨테이너 디스크(/root/hf)에 둠: 받는 곳(tools_fetch)과 읽는 곳(실습)이 같은 폴더를 보게 함
# HF_HOME이 없거나 볼륨(/workspace) 아래면 /root/hf로 바꿈 (huggingface_hub를 불러오기 전에 정해야 함)
if os.name == "posix" and os.access("/root", os.W_OK):   # RunPod(root 계정)일 때만
    home_on_volume = os.environ.get("HF_HOME", "/workspace").startswith("/workspace")   # 없을 때도 바꿈
    hub_on_volume = os.environ.get("HF_HUB_CACHE", "").startswith("/workspace")
    if home_on_volume or hub_on_volume:
        os.environ["HF_HOME"] = os.environ.get("AXLAB_HF_HOME", "/root/hf")
        os.environ["HF_HUB_CACHE"] = os.path.join(os.environ["HF_HOME"], "hub")

HERE = os.path.dirname(os.path.realpath(__file__))   # 이 파일이 있는 폴더(week7)
ROOT = HERE                                          # 주차 폴더 — results/는 코드와 같은 폴더에 둠
RESULTS = os.path.join(ROOT, "results")              # 결과 폴더(json, jsonl, csv, png)
LOGS = os.path.join(RESULTS, "logs")                 # 로그 폴더(서버 기동 로그)
DATA = os.path.join(HERE, "data")                    # 실습 데이터(과업 파일, 티켓 학습 데이터)
OUTPUTS = os.path.join(HERE, "outputs")              # 만든 모델(어댑터, 합친 모델, GGUF 파일)
# 그래프에 쓸 한글 글꼴 후보(앞에서부터 있는 것을 씀)
KOREAN_FONTS = [
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",            # Linux: fonts-nanum
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",     # Linux: fonts-noto-cjk
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/malgun.ttf",                                # Windows: 맑은 고딕
]


# ---------- 화면, 환경 변수, 경로 ----------
def use_utf8_output():
    """화면 출력을 UTF-8로 맞추고 한 줄씩 바로 내보냄.

    입력: 없음
    반환: 없음
    - UTF-8: 로캘이 C/POSIX인 컨테이너에서도 한글이 깨지지 않게
    - 한 줄씩 바로: 출력을 파일이나 tee로 넘겨도 진행 상황이 끝날 때 몰아서 나오지 않게
    """
    for stream in [sys.stdout, sys.stderr]:
        try:
            stream.reconfigure(encoding="utf-8", line_buffering=True)
        except Exception:   # 출력이 다른 곳으로 바뀌어 있어 못 바꾸면 그대로 둠
            pass


def env_or_default(name, default):
    """환경 변수 값을 읽음, 없거나 비어 있으면 기본값을 씀.

    입력
      name: 환경 변수 이름
      default: 기본값(문자열)
    반환: 문자열
    예: env_or_default("AX_LLM_PORT", "9540") → 환경 변수 AX_LLM_PORT가 없으면 "9540"
    """
    if name in os.environ:
        if os.environ[name] != "":
            return os.environ[name]
    return default


def ensure_dirs():
    """결과(results), 로그(results/logs), 만든 모델(outputs) 폴더를 만듦(이미 있으면 그대로).

    입력: 없음
    반환: 없음
    """
    for folder in [RESULTS, LOGS, OUTPUTS]:
        os.makedirs(folder, exist_ok=True)


def result_path(file_name):
    """results 폴더 안의 파일 경로를 만듦(폴더가 없으면 먼저 만듦).

    입력: file_name: 파일 이름(예: "ex03_defense_table.csv")
    반환: 경로(문자열)
    """
    os.makedirs(RESULTS, exist_ok=True)
    return os.path.join(RESULTS, file_name)


def log_path(file_name):
    """results/logs 폴더 안의 파일 경로를 만듦(폴더가 없으면 먼저 만듦).

    입력: file_name: 로그 파일 이름(예: "ex01_llm.log")
    반환: 경로(문자열)
    """
    os.makedirs(LOGS, exist_ok=True)
    return os.path.join(LOGS, file_name)


def data_path(file_name):
    """data 폴더 안의 파일 경로를 만듦.

    입력: file_name: 파일 이름(예: "tickets_train.jsonl")
    반환: 경로(문자열)
    """
    return os.path.join(DATA, file_name)


def output_path(name):
    """outputs 폴더 안의 파일이나 폴더 경로를 만듦(outputs 폴더가 없으면 먼저 만듦).

    입력: name: 파일 또는 폴더 이름(예: "adapter_sft", "adapter_sft.gguf")
    반환: 경로(문자열)
    - 학습한 어댑터는 폴더 하나(adapter_config.json, adapter_model.safetensors)로 저장됨
    """
    os.makedirs(OUTPUTS, exist_ok=True)
    return os.path.join(OUTPUTS, name)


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
            plt.rcParams["font.family"] = properties.get_name()
            return path
    warnings.filterwarnings("ignore", message="Glyph .* missing from font")   # 글자마다 나오는 경고를 숨김
    print("[안내] 한글 글꼴 없음 → 그래프의 한글이 네모로 나옴: "
          "apt-get update && apt-get install -y fonts-nanum", flush=True)
    return ""


# ---------- JSON 파일 ----------
def load_json(path):
    """JSON 파일을 읽어 파이썬 값(dict 또는 list)으로 바꿈.

    입력: path: 파일 경로
    반환: dict 또는 list
    예: tasks = ax.load_json(ax.data_path("tasks_m11.json"))
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(value, path):
    """파이썬 값(dict 또는 list)을 JSON 파일로 저장.

    입력
      value: 저장할 값
      path: 파일 경로
    반환: 저장한 경로(문자열)
    - 한글은 그대로 적음(ensure_ascii=False)
    - 들여쓰기 한 칸(indent=1)
    예: ax.save_json(report, ax.result_path("ex06_before_after.json"))
    """
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=1)
    return path


# ---------- JSONL 파일 (한 줄 = 값 하나) ----------
def save_jsonl(rows, path):
    """값 리스트를 JSONL 파일로 저장(한 줄에 값 하나, 이미 있던 내용은 지움).

    입력
      rows: 저장할 값(dict)의 리스트
      path: 파일 경로
    반환: 저장한 경로(문자열)
    예: ax.save_jsonl(rows, ax.data_path("teacher_raw.jsonl"))
    """
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def append_jsonl(rows, path):
    """값 리스트를 JSONL 파일 끝에 덧붙임(파일이 없으면 새로 만듦).

    입력
      rows: 덧붙일 값(dict)의 리스트
      path: 파일 경로
    반환: 저장한 경로(문자열)
    """
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def load_jsonl(path):
    """JSONL 파일을 읽어 값 리스트로 바꿈(빈 줄은 건너뜀).

    입력: path: 파일 경로
    반환: 값(dict)의 리스트
    예: rows = ax.load_jsonl(ax.data_path("tickets_train.jsonl"))
    """
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line != "":
                rows.append(json.loads(line))
    return rows


def remove_file(path):
    """파일이 있으면 지움(없으면 아무 일도 하지 않음).

    입력: path: 파일 경로
    반환: 없음
    예: ax.remove_file(ax.result_path("ex02_traces.jsonl"))   # 덧붙이기 전에 옛 파일을 지움
    """
    if os.path.isfile(path):
        os.remove(path)


# ---------- 명령 실행 ----------
def run(command, log_file=None, timeout=None, env=None):
    """바깥 프로그램을 실행하고 그 프로그램이 화면에 낸 글을 문자열로 받음.

    입력
      command: 명령 리스트(프로그램 경로 + 옵션들)
      log_file: 출력을 저장할 파일 경로(없으면 None)
      timeout: 기다릴 최대 시간(초, None이면 끝날 때까지)
      env: 프로그램에 넘길 환경 변수 dict(None이면 지금 환경 그대로)
    반환
      출력 문자열(stdout + stderr)
      실패(rc ≠ 0)하면 출력 끝부분을 보여 주고 RuntimeError
    """
    argv = []
    for part in command:   # 숫자 등 인자를 모두 문자열로
        argv.append(str(part))
    print("$", " ".join(argv), flush=True)   # 실행하는 명령을 화면에 그대로 보여 줌
    result = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=timeout, env=env)
    output = result.stdout + result.stderr
    if log_file:
        folder = os.path.dirname(log_file)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(log_file, "w", encoding="utf-8") as f:
            f.write(output)
    if result.returncode != 0:
        print(output[-3000:], file=sys.stderr)   # 출력의 마지막 3,000자
        raise RuntimeError(f"명령 실패(rc={result.returncode}): {command[0]}")
    return output


def command_exists(name):
    """실행 파일이 PATH에 있는지 확인(예: docker가 설치돼 있는지).

    입력: name: 실행 파일 이름(예: "docker")
    반환: True(있음) / False(없음)
    """
    folders = os.environ.get("PATH", "").split(os.pathsep)   # PATH = 실행 파일을 찾는 폴더 목록
    names = [name]
    if os.name == "nt":   # Windows는 확장자가 붙음
        names = [name + ".exe", name + ".cmd", name + ".bat", name]
    for folder in folders:
        for candidate in names:
            if folder != "" and os.path.isfile(os.path.join(folder, candidate)):
                return True
    return False


# ---------- GPU와 포트 ----------
def gpu_memory():
    """지금 GPU 메모리(VRAM) 사용량과 전체 크기를 nvidia-smi로 읽음.

    입력: 없음
    반환: dict (GPU가 여러 개면 첫 번째 GPU)
      used_mib: 사용 중(MiB, 정수)
      total_mib: 전체(MiB, 정수)
    """
    command = ["nvidia-smi", "--query-gpu=memory.used,memory.total",
               "--format=csv,noheader,nounits"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    text = result.stdout.strip()
    lines = text.split("\n")
    parts = lines[0].split(",")   # 예: "1700, 16311"
    return {"used_mib": int(parts[0].strip()), "total_mib": int(parts[1].strip())}


def gpu_mem_used_mib():
    """지금 GPU 메모리(VRAM) 사용량.

    입력: 없음
    반환: 사용량(MiB, 정수, GPU가 여러 개면 첫 번째 GPU)
    """
    memory = gpu_memory()
    return memory["used_mib"]


def port_in_use(port):
    """포트를 이미 다른 프로그램이 쓰고 있는지 확인.

    입력: port: 포트 번호
    반환: True(127.0.0.1:port에 접속됨) / False(비어 있음)
    """
    connection = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    connection.settimeout(0.5)
    code = connection.connect_ex(("127.0.0.1", port))   # 0이면 접속 성공 = 누군가 쓰는 중
    connection.close()
    return code == 0


# ---------- 표: 행 dict의 리스트 ↔ CSV, 화면 출력 ----------
def is_missing(value):
    """값이 없는 칸인지 확인.

    입력: value: 칸의 값
    반환: True(None 또는 NaN) / False
    """
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return False


def save_csv(rows, columns, path):
    """표(행 dict의 리스트)를 CSV 파일로 저장.

    입력
      rows: 행 dict의 리스트
      columns: 열 이름 리스트(저장할 순서)
      path: 파일 경로
    반환: 없음
    - 첫 줄은 열 이름
    - 값이 없는 칸(None, NaN, 키 없음)은 빈칸
    - 인코딩 utf-8-sig: 엑셀에서 열어도 한글이 깨지지 않음
    """
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator=os.linesep)   # 줄 끝은 운영체제 기본값
        writer.writerow(columns)
        for row in rows:
            cells = []
            for name in columns:
                value = None
                if name in row:
                    value = row[name]
                if is_missing(value):
                    cells.append("")
                else:
                    cells.append(value)
            writer.writerow(cells)


def column_values(texts):
    """CSV 한 열의 글자 칸들을 값으로 바꿈(load_csv가 씀).

    입력: texts: 그 열의 칸 문자열 리스트
    반환: 값 리스트
      모두 정수면 int
      모두 숫자면 float(빈칸은 NaN)
      아니면 문자열(빈칸은 NaN)
    """
    try:   # ① 모든 칸이 정수인가
        values = []
        for text in texts:
            values.append(int(text))
        return values
    except ValueError:
        pass
    try:   # ② 모든 칸이 숫자(또는 빈칸)인가
        values = []
        for text in texts:
            if text == "":
                values.append(math.nan)
            else:
                values.append(float(text))
        return values
    except ValueError:
        pass
    values = []   # ③ 그 밖에는 문자열 그대로
    for text in texts:
        if text == "":
            values.append(math.nan)
        else:
            values.append(text)
    return values


def load_csv(path):
    """CSV 파일을 표(행 dict의 리스트)로 읽음.

    입력: path: 파일 경로(첫 줄은 열 이름)
    반환: 행 dict의 리스트
      숫자 열은 숫자로
      빈칸은 NaN
    """
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        records = []
        for record in csv.reader(f):
            records.append(record)
    header = records[0]
    body = records[1:]
    columns = {}
    for column_index in range(len(header)):   # 열마다 자료형을 정해 값으로 바꿈
        texts = []
        for record in body:
            texts.append(record[column_index])
        columns[header[column_index]] = column_values(texts)
    rows = []
    for row_index in range(len(body)):
        row = {}
        for name in header:
            row[name] = columns[name][row_index]
        rows.append(row)
    return rows


def column_texts(values):
    """표 한 열의 값들을 화면에 보일 글자로 바꿈(table_text가 씀).

    입력: values: 그 열의 값 리스트
    반환: 두 값을 담은 dict
      texts = 글자 리스트
      numeric = 숫자 열이면 True
    - 소수 열: 소수 여섯째 자리까지 만든 뒤 모든 칸에 공통인 끝자리 0을 지움 → 열 안의 자릿수가 같아짐
    - 값이 없는 칸은 NaN
    """
    numeric = True
    has_float = False
    for value in values:
        if is_missing(value):
            has_float = True   # 빈칸이 섞인 숫자 열은 소수 열로 봄
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            numeric = False
        elif isinstance(value, float):
            has_float = True
    texts = []
    if not numeric or not has_float:   # 문자열 열, 정수 열: 값 그대로
        for value in values:
            if is_missing(value):
                texts.append("NaN")
            else:
                texts.append(str(value))
        return {"texts": texts, "numeric": numeric}
    for value in values:
        if is_missing(value):
            texts.append("NaN")
        else:
            texts.append(f"{value:.6f}")
    while True:   # 숫자 칸이 모두 0으로 끝나는 동안 끝자리 0을 하나씩 지움
        all_zero = False
        for text in texts:
            if text != "NaN":
                all_zero = True
        for text in texts:
            if text != "NaN" and not text.endswith("0"):
                all_zero = False
        if not all_zero:
            break
        for i in range(len(texts)):
            if texts[i] != "NaN":
                texts[i] = texts[i][:-1]
    for i in range(len(texts)):   # "16."처럼 소수점으로 끝나면 0 하나를 되돌림
        if texts[i].endswith("."):
            texts[i] = texts[i] + "0"
    return {"texts": texts, "numeric": numeric}


def table_text(rows, columns):
    """표(행 dict의 리스트)를 열을 맞춘 글로 만듦(화면 출력용).

    입력
      rows: 행 dict의 리스트
      columns: 보여 줄 열 이름 리스트(순서대로)
    반환: 여러 줄 문자열
      첫 줄은 열 이름
      값은 오른쪽 맞춤
      값이 없는 칸은 NaN
    """
    text_columns = []
    for name in columns:
        values = []
        for row in rows:
            if name in row:
                values.append(row[name])
            else:
                values.append(None)
        info = column_texts(values)
        header = name
        if info["numeric"]:   # 숫자 열은 이름 앞에 한 칸을 둠
            header = " " + name
        width = len(header)
        for text in info["texts"]:
            if len(text) > width:
                width = len(text)
        cells = [header.rjust(width)]
        for text in info["texts"]:
            cells.append(text.rjust(width))
        text_columns.append(cells)
    lines = []
    for line_index in range(len(rows) + 1):   # 열 이름 줄 + 행마다 한 줄
        parts = []
        for cells in text_columns:
            parts.append(cells[line_index])
        lines.append(" ".join(parts))
    return "\n".join(lines)


use_utf8_output()   # 이 모듈을 불러오면 한글 출력부터 맞춤
ensure_dirs()       # results, results/logs, outputs 폴더 준비
